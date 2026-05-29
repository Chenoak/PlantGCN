import os
import pandas as pd
import numpy as np
import scanpy as sc
import torch
import networkx as nx
from plantgcn.MultyGraphModel_2 import scNET
from plantgcn.prior_fusion_naming import DISPLAY_NAME, code_from_attention_type
from plantgcn.torch_device import select_training_device
from plantgcn.Utils import save_model, save_obj
import torch
from torch_geometric.utils import  convert
from torch_geometric.data import Data
from torch_geometric.utils import train_test_split_edges
from plantgcn.KNNDataset import KNNDataset, CellDataset
from torch.utils.data import DataLoader
import warnings
import gc 
import plantgcn.Utils as ut
from tqdm import tqdm
import warnings
import random
from typing import Optional

INTER_DIM = 250
EMBEDDING_DIM = 75
NETWORK_CUTOFF = 0.5
MAX_CELLS_BATCH_SIZE = 4000
# Above this, training uses cell-split batches and row_dim = cells//batches (not full N cells).
MAX_CELLS_FOR_SPLITING = 10000
DE_GENES_NUM = 4000
EXPRESSION_CUTOFF = 0.0
NUM_LAYERS = 3

device = select_training_device()
warnings.filterwarnings('ignore')


def build_network(obj, net, biogrid_flag = False, human_flag = False,go_file_path = None, use_go_prior: bool = True):
    """
    Build a gene-gene network from the provided interaction information.
    Args:
      obj (anndata.AnnData): Single-cell data object (AnnData) containing gene expression data.
      net (pandas.DataFrame): DataFrame containing gene interactions (Source, Target, and Conn columns).
      biogrid_flag (bool, optional): If True, columns for net are set to ["Source", "Target"] only.
      human_flag (bool, optional): If True, keeps gene names unchanged; otherwise adjusts gene name casing.
    Returns:
      tuple:
        pandas.DataFrame: Filtered interaction DataFrame for valid genes.
        networkx.Graph: Graph representation of the gene network.
        pandas.DataFrame: Node-level gene expression features.
    """
    if not biogrid_flag:
        net.columns = ["Source","Target","Conn"]
        net = net.loc[net.Conn >= NETWORK_CUTOFF]
    
    else:
         net.columns = ["Source","Target"]
    
    if not human_flag:
        net["Source"] = net["Source"].apply(lambda x: x[0] + x[1:].lower()).astype(str)
        net["Target"] = net["Target"].apply(lambda x: x[0] + x[1:].lower()).astype(str)

    if "Conn" not in net.columns:
        net["Conn"] = 1.0
    else:
        net["Conn"] = 1.0  # 强制 PPI 为满分信任度

    ppi_net = net.copy()
    go_net = None
    # PPI 与 GO 分开保留；模型侧用动态权重融合，不再在此处 pd.concat 合并。
    if use_go_prior and go_file_path is not None and os.path.exists(go_file_path):
        print(f"\n[Info] 正在加载 GO 网络（与 PPI 分离）: {go_file_path}")
        go_net = pd.read_csv(go_file_path)

        if len(go_net.columns) == 3:
            go_net.columns = ["Source", "Target", "Conn"]
        else:
            go_net.columns = ["Source", "Target"]
            go_net["Conn"] = 1.0

        go_net["Source"] = go_net["Source"].astype(str).str.upper()
        go_net["Target"] = go_net["Target"].astype(str).str.upper()

        print("⚡ [Strategy] GO 网络权重 (Weight = 1.0)...")
        go_net["Conn"] = 1.0

        print(f"  - PPI 边数: {len(ppi_net)}")
        print(f"  - GO  边数: {len(go_net)}")
    elif go_file_path is not None and os.path.exists(go_file_path):
        print(f"\n[Info] 已提供 GO 文件但 use_go_prior=False，跳过 GO: {go_file_path}")

    if go_net is not None and len(go_net) > 0:
        genes = list(
            pd.concat([ppi_net.Source, ppi_net.Target, go_net.Source, go_net.Target]).drop_duplicates()
        )
    else:
        genes = list(pd.concat([ppi_net.Source, ppi_net.Target]).drop_duplicates())
    genes =  obj.var[obj.var.index.isin(genes)].index
    node_feature = sc.get.obs_df(obj.raw.to_adata(),list(genes)).T
    node_feature["non_zero"] = node_feature.apply(lambda x: x.astype(bool).sum(), axis=1)
    node_feature = node_feature.loc[node_feature.non_zero > node_feature.shape[1] * EXPRESSION_CUTOFF]
    node_feature.drop("non_zero",axis=1,inplace=True)

    ppi_net = ppi_net.loc[ppi_net.Source.isin(node_feature.index)]
    ppi_net = ppi_net.loc[ppi_net.Target.isin(node_feature.index)]
    if go_net is not None and len(go_net) > 0:
        go_net = go_net.loc[go_net.Source.isin(node_feature.index)]
        go_net = go_net.loc[go_net.Target.isin(node_feature.index)]

    gp_ppi = nx.from_pandas_edgelist(ppi_net, "Source", "Target", edge_attr=['Conn'])

    print(f"\n[Final Check] 实际训练使用的网络规模:")
    print(f"  - 基因节点数 (Nodes): {len(node_feature.index)}")
    print(f"  - PPI 边数: {gp_ppi.number_of_edges()}")
    if go_net is not None and len(go_net) > 0:
        gp_go = nx.from_pandas_edgelist(go_net, "Source", "Target", edge_attr=['Conn'])
        print(f"  - GO  边数: {gp_go.number_of_edges()}")
    else:
        gp_go = None

    if go_net is not None and len(go_net) == 0:
        go_net = None

    node_feature = node_feature.sort_index()
    return ppi_net, gp_ppi, node_feature, go_net

def test_recon(model,x, data, knn_edge_index):
    """
    Evaluate model reconstruction performance on test edges.
    Args:
      model (torch.nn.Module): Trained scNET model.
      x (torch.Tensor): Input features for the nodes.
      data (torch_geometric.data.Data): Graph data object containing positive and negative edges.
      knn_edge_index (torch.Tensor): k-NN graph edges for the rows.
    Returns:
      float: AUC score of edge reconstruction.
    """
    model.eval()
    go_ei = getattr(data, "go_edge_index", None)
    if go_ei is not None:
        go_ei = go_ei.to(device)
    with torch.no_grad():
        embbed_rows, _, _ = model(x, knn_edge_index, data.train_pos_edge_index, go_ei)
    return model.test(embbed_rows, data.test_pos_edge_index, data.test_neg_edge_index)

def pre_processing(adata,n_neighbors): 
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
   
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata.copy()
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=15)

    return adata

def crate_knn_batch(knn,idxs,k=15):
  """
  Create a mini-batch of the k-NN graph for the given subset of indices.
  Args:
    knn (scipy.sparse.csr_matrix): Sparse adjacency matrix representing the k-NN graph.
    idxs (list[int]): List of indices used to subset the k-NN graph.
    k (int, optional): Number of nearest neighbors (used for reference if needed).
  Returns:
    torch.Tensor: Edge index for the sub-batch of the k-NN graph.
  """
  idxs = idxs.cpu().numpy()
  adjacency_matrix = torch.tensor(knn[idxs][:,idxs].toarray())
  row_indices, col_indices = torch.nonzero(adjacency_matrix, as_tuple=True)
  knn_edge_index = torch.stack((row_indices, col_indices))
  knn_edge_index = torch.unique(knn_edge_index, dim=1)
  return knn_edge_index.to(device)

def _log_dual_prior_attention_epoch(model, epoch, cell_flag):
    """Log mean/std of α_PPI and α_GO across genes (global: std=0). Requires a prior forward with GO edges."""
    if cell_flag:
        return
    w = model.get_node_attention_weights()
    if w is None:
        return
    ap = w["alpha_ppi"].float()
    ag = w["alpha_go"].float()
    pf_code = code_from_attention_type(w["attention_type"])
    tqdm.write(
        f"[Epoch {epoch}] [{pf_code}] 基因先验 α_PPI: mean={ap.mean().item():.6f} std={ap.std().item():.6f}  "
        f"α_GO: mean={ag.mean().item():.6f} std={ag.std().item():.6f}  "
        f"({DISPLAY_NAME[pf_code]})"
    )


def train(data, loader, highly_variable_index,number_of_batches=5 ,
          max_epoch = 500, rduce_interavel = 30,model_name="", cell_flag=False,output_dir=".",
          attention_type="global", gate_hidden_dim=64, fusion_mode="attention",
          use_cell_attention=True):
    """
      Train the scNET model using mini-batches of the k-NN graph or cells.
      Args:
        data (torch_geometric.data.Data): Graph data including edge information.
        loader (torch.utils.data.DataLoader): DataLoader for batches of edges or cells.
        highly_variable_index (pandas.Series or np.ndarray): Boolean mask for highly variable genes.
        number_of_batches (int, optional): Number of mini-batches.
        max_epoch (int, optional): Maximum number of training epochs.
        rduce_interavel (int, optional): Interval at which the model attempts graph reduction.
        model_name (str, optional): Custom string identifier for saving the model and outputs.
        cell_flag (bool, optional): If True, performs mini-batch training by cells rather than by edges.
      Returns:
        scNET: Trained scNET model instance.
      Build a k-NN graph from precomputed distances in the AnnData object.
      Args:
        obj (anndata.AnnData): Single-cell data object with 'distances' stored in obsp.
      Returns:
        tuple:
          torch.Tensor: Edge index of the k-NN graph.
          pandas.Series: Boolean mask for highly variable genes.
      Create a mini-batch DataLoader for k-NN edges.
      Args:
        edge_index (torch.Tensor): All edges of the k-NN graph.
        batch_size (int): Number of edges per mini-batch.
      Returns:
        torch.utils.data.DataLoader: DataLoader object for batching edges.
    """
    x_full = data.x.clone()
    if cell_flag:
      model = scNET(x_full.shape[0], x_full.shape[1]//number_of_batches,
                                INTER_DIM, EMBEDDING_DIM, INTER_DIM, EMBEDDING_DIM, lambda_rows = 1, lambda_cols=1,num_layers=NUM_LAYERS,
                                attention_type=attention_type, gate_hidden_dim=gate_hidden_dim,
                                fusion_mode=fusion_mode, use_cell_attention=use_cell_attention).to(device)
    else:
      model = scNET(x_full.shape[0], x_full.shape[1], INTER_DIM, EMBEDDING_DIM, INTER_DIM, EMBEDDING_DIM, 
                                lambda_rows = 1, lambda_cols=1, num_layers=NUM_LAYERS,
                                attention_type=attention_type, gate_hidden_dim=gate_hidden_dim,
                                fusion_mode=fusion_mode, use_cell_attention=use_cell_attention).to(device)
      x = x_full.clone()
      x = ((x.T - (x.mean(axis=1)))/ (x.std(axis=1)+ 0.00001)).T

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)

    best_auc = 0.5 
    concat_flag = False

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Sanity] scNET 参数量: {n_params}")
    re = model.rows_encoder
    print(
        f"[Sanity] cell view: "
        f"{'TransformerConv + edge pruning' if use_cell_attention else 'GCNConv (uniform KNN, no pruning)'}"
    )
    if getattr(re, "dual_prior", False):
        _at = getattr(re, "attention_type", "global")
        fm = getattr(re, "fusion_mode", "attention")
        if fm == "concat":
            print(f"[Sanity] 双先验融合: concat Linear(2d→d), attention_type={_at} (gates disabled)")
        else:
            _pf = code_from_attention_type(_at)
            print(f"[Sanity] 双先验融合变体: {_pf} — {DISPLAY_NAME[_pf]} (attention_type={_at})")
        if fm != "concat" and getattr(re, "attention_type", "global") == "global" and getattr(re, "alpha_raw", None) is not None:
            print(f"[Sanity] rows_encoder.alpha_raw 初始值: {re.alpha_raw.detach().cpu().tolist()}")
            a0 = torch.softmax(re.alpha_raw.detach(), dim=0)
            print(f"[Sanity] 初始融合权重 softmax(alpha_raw): α_PPI={a0[0].item():.4f}  α_GO={a0[1].item():.4f}")
        elif fm != "concat" and getattr(re, "attention_type", "") == "node":
            print(f"[Sanity] per-node gate MLP (hidden={re.gate_hidden_dim}), 初始 logit 后 softmax 见首个 epoch 日志")

    pbar = tqdm(range(max_epoch), desc="Training", total=max_epoch)
    for epoch in pbar:

        total_row_loss = 0
        total_col_loss = 0
        col_emb_lst = []
        row_emb_lst = []
        imput_lst = []
        out_features_lst = []
        concat_flag = False 

        for _,batch in enumerate(loader):
            model.train()
           
            if cell_flag:
              x = batch[0].T
              x = ((x.T - (x.mean(axis=1)))/ (x.std(axis=1)+ 0.00001)).T
              knn_edge_index = crate_knn_batch(loader.dataset.knn, batch[1])
           
            else:
              knn_edge_index = batch.T.to(device)

            if cell_flag or knn_edge_index.shape[1] == loader.dataset.edge_index.shape[0] // number_of_batches :

                ppi_indices = data.train_pos_edge_index.long().to(device)
                knn_indices = knn_edge_index.long().to(device)
                go_indices = getattr(data, "go_edge_index", None)
                if go_indices is not None:
                    go_indices = go_indices.long().to(device)
                loss, row_loss, col_loss = model.calculate_loss(x.clone().to(device), knn_indices,
                                                                ppi_indices, go_indices, highly_variable_index)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_row_loss += row_loss
                total_col_loss += col_loss

                with torch.no_grad():
                  if cell_flag:
                    row_embed, col_embed, out_features = model(x.clone().to(device), knn_edge_index,
                                                                 data.train_pos_edge_index, go_indices)
                    imput = model.encoder(x.to(device), knn_edge_index, data.train_pos_edge_index, go_indices)
                    col_emb_lst.append(col_embed.cpu())
                    row_emb_lst.append(row_embed.cpu())
                    imput_lst.append(imput.T.cpu())
                    out_features_lst.append(out_features.cpu())
                  else:
                    row_embed, col_embed, out_features = model(x.to(device), knn_edge_index.to(device),
                                                               data.train_pos_edge_index, go_indices)

            else:
              concat_flag = True
            
            gc.collect()
            torch.cuda.empty_cache()

        if not cell_flag:
          if use_cell_attention:
            new_knn_edge_index, _ = model.cols_encoder.reduce_network()
            if concat_flag:
                new_knn_edge_index = torch.concat([new_knn_edge_index,knn_edge_index], axis=-1)
                knn_edge_index = new_knn_edge_index
            if (epoch+1) % rduce_interavel == 0:
                loader = mini_batch_knn(new_knn_edge_index, new_knn_edge_index.shape[1] // number_of_batches)
          else:
            new_knn_edge_index = loader.dataset.edge_index.to(device)

        go_ei_log = getattr(data, "go_edge_index", None)
        if (
            not cell_flag
            and go_ei_log is not None
            and go_ei_log.numel() > 0
            and go_ei_log.shape[1] > 0
        ):
            model.eval()
            with torch.no_grad():
                knn_e_log = list(loader)[0].T.to(device)
                go_ei_log = go_ei_log.long().to(device)
                _, _, _ = model(
                    x.to(device),
                    knn_e_log,
                    data.train_pos_edge_index.long().to(device),
                    go_ei_log,
                )
            _log_dual_prior_attention_epoch(model, epoch, cell_flag)

        if epoch % 10 == 0:
            if not cell_flag:
                knn_edge_index = list(loader)[0].T.to(device)

            auc, ap = test_recon(model, x.to(device), data, knn_edge_index)

            if auc > best_auc:
                best_auc = auc

            # 确保输出目录下的 Embedding 文件夹存在
            embedding_dir = os.path.join(output_dir, "Embedding")
            knns_dir = os.path.join(output_dir, "KNNs")
            os.makedirs(embedding_dir, exist_ok=True)
            os.makedirs(knns_dir, exist_ok=True)

            if cell_flag:
                st = torch.stack(row_emb_lst)
                row_embed = st.mean(dim=0)
                save_obj(torch.concat(col_emb_lst).cpu().detach().numpy(),
                         os.path.join(embedding_dir, "col_embedding_" + model_name))
                save_obj(row_embed.cpu().detach().numpy(),
                         os.path.join(embedding_dir, "row_embedding_" + model_name))
                save_obj(torch.concat(out_features_lst).cpu().detach().numpy(),
                         os.path.join(embedding_dir, "out_features_" + model_name))
            else:
                save_obj(new_knn_edge_index.cpu(),
                         os.path.join(knns_dir, "best_new_knn_graph_" + model_name))
                save_obj(col_embed.cpu().detach().numpy(),
                         os.path.join(embedding_dir, "col_embedding_" + model_name))
                save_obj(row_embed.cpu().detach().numpy(),
                         os.path.join(embedding_dir, "row_embedding_" + model_name))
                save_obj(out_features.cpu().detach().numpy(),
                         os.path.join(embedding_dir, "out_features_" + model_name))

    print(f"Best Network AUC: {best_auc}")
   # if cell_flag:
   #   save_obj(loader, "knn_loader"+model_name)
   # else:
   #   save_obj(new_knn_edge_index.cpu(), "new_knn_graph_"+model_name)

    go_ei_final = getattr(data, "go_edge_index", None)
    w = None
    if (
        not cell_flag
        and go_ei_final is not None
        and go_ei_final.numel() > 0
        and go_ei_final.shape[1] > 0
    ):
        model.eval()
        with torch.no_grad():
            knn_e_final = list(loader)[0].T.to(device)
            go_ei_d = go_ei_final.long().to(device)
            _, _, _ = model(
                x.to(device),
                knn_e_final,
                data.train_pos_edge_index.long().to(device),
                go_ei_d,
            )
        w = model.get_node_attention_weights()
    elif (
        cell_flag
        and attention_type == "node"
        and go_ei_final is not None
        and go_ei_final.numel() > 0
        and go_ei_final.shape[1] > 0
    ):
        # split_cells: same forward as one training step (first batch) so NPA α and npz exist
        model.eval()
        with torch.no_grad():
            batch0 = next(iter(loader))
            x_b = batch0[0].T
            x_b = ((x_b.T - (x_b.mean(axis=1))) / (x_b.std(axis=1) + 0.00001)).T
            knn_b = crate_knn_batch(loader.dataset.knn, batch0[1])
            go_ei_d = go_ei_final.long().to(device)
            _, _, _ = model(
                x_b.to(device),
                knn_b.long().to(device),
                data.train_pos_edge_index.long().to(device),
                go_ei_d,
            )
        w = model.get_node_attention_weights()

    if w is not None:
        ap = w["alpha_ppi"].float()
        ag = w["alpha_go"].float()
        pf_code = code_from_attention_type(w["attention_type"])
        print(
            f"\n[Final] [{pf_code}] 基因先验 α_PPI: mean={ap.mean().item():.6f} std={ap.std().item():.6f}  "
            f"α_GO: mean={ag.mean().item():.6f} std={ag.std().item():.6f}  "
            f"({DISPLAY_NAME[pf_code]})"
        )
        if cell_flag and attention_type == "node":
            print(
                "   [Note] split_cells=True: α / npz 来自第一个 mini-batch 的前向"
                "（与训练时单步一致，非全 10293 列一次前向）。"
            )
        if w.get("attention_type") == "node":
            models_dir = os.path.join(output_dir, "Models")
            os.makedirs(models_dir, exist_ok=True)
            ap_np = ap.detach().cpu().numpy().astype(np.float64).reshape(-1)
            ag_np = ag.detach().cpu().numpy().astype(np.float64).reshape(-1)
            npz_path = os.path.join(models_dir, "npa_attention_weights.npz")
            npz_named = os.path.join(
                models_dir, f"npa_attention_weights_{model_name}.npz"
            )
            try:
                np.savez(npz_path, alpha_PPI=ap_np, alpha_GO=ag_np)
                np.savez(npz_named, alpha_PPI=ap_np, alpha_GO=ag_np)
            except Exception as exc:
                print(f"\n⚠️ Failed to save npz: {exc}")

            def _summarize(name: str, arr: np.ndarray) -> None:
                print(
                    f"   [{name}] mean={arr.mean():.6f} std={arr.std():.6f} "
                    f"min={arr.min():.6f} max={arr.max():.6f} median={np.median(arr):.6f}"
                )

            print("\n[NPA] Per-node prior weights (full distribution):")
            _summarize("alpha_PPI", ap_np)
            _summarize("alpha_GO", ag_np)
            std_ppi, std_go = float(ap_np.std()), float(ag_np.std())
            div_ppi = std_ppi > 0.05
            div_go = std_go > 0.05
            print(
                f"   Per-gene differentiation (std > 0.05): "
                f"alpha_PPI → {div_ppi} (std={std_ppi:.6f}); "
                f"alpha_GO → {div_go} (std={std_go:.6f})"
            )
            if div_ppi or div_go:
                print("   → Interpretation: genes show heterogeneous trust in PPI vs GO priors.")
            else:
                print("   → Interpretation: weights are nearly uniform across genes; soften adaptive-trust claims.")
            if os.path.isfile(npz_path):
                print(f"   Saved: {npz_path}")
                if os.path.isfile(npz_named):
                    print(f"   Saved: {npz_named}")

    return model

def build_knn_graph(obj):
    graph = obj.obsp["distances"].toarray()
    graph = (graph > 0).astype(int)
    graph = nx.from_numpy_array(np.matrix(graph))
    ppi_geo = convert.from_networkx(graph)
    edge_index = ppi_geo.edge_index
    sc.pp.highly_variable_genes(obj, n_top_genes=DE_GENES_NUM)
    return edge_index, obj.var.highly_variable

def mini_batch_knn(edge_index, batch_size):
    """
    Create a mini-batch DataLoader for cells and their corresponding edges.
    Args:
      x (torch.Tensor): Matrix of gene expression features.
      edge_index (scipy.sparse.spmatrix): Distance or similarity matrix for cells.
      batch_size (int): Number of cells per mini-batch.
    Returns:
      torch.utils.data.DataLoader: DataLoader object for batching cells.
    Convert a NetworkX graph to a PyTorch Geometric edge index.
    Args:
      G (networkx.Graph): Input NetworkX graph.
      mapping (dict, optional): Dictionary mapping original node IDs to new indices.
    Returns:
      tuple:
        torch.Tensor: PyTorch Geometric edge index.
        dict: Mapping of graph nodes to tensor indices.
    """
    knn_dataset = KNNDataset(edge_index)
    knn_loader = DataLoader(knn_dataset,batch_size=batch_size, shuffle=True, drop_last=False)
    return knn_loader

def mini_batch_cells(x,edge_index, batch_size):
    cell_dataset = CellDataset(x, edge_index)
    cell_loader = DataLoader(cell_dataset,batch_size=batch_size, shuffle=False, drop_last=True)
    return cell_loader


def nx_to_pyg_edge_index(G, mapping=None):
    G = G.to_directed() if not nx.is_directed(G) else G
    if mapping is None:
        mapping = dict(zip(G.nodes(), range(G.number_of_nodes())))

    # 关键修改：dtype=torch.long
    edge_index = torch.empty((2, G.number_of_edges()), dtype=torch.long)
    for i, (src, dst) in enumerate(G.edges()):
        edge_index[0, i] = mapping[src]
        edge_index[1, i] = mapping[dst]

    return edge_index.to(device), mapping


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_scNET(obj,pre_processing_flag = True ,biogrid_flag = False,
          human_flag=False,number_of_batches=5,split_cells = False, n_neighbors=25,
          max_epoch=150, model_name="", save_model_flag = False, bbknn_flag = False, ppi_path=None, ppi_df=None,go_path=None, use_go_prior: bool = True, output_dir=".",
          attention_type: str = "global", gate_hidden_dim: int = 64, random_seed: Optional[int] = None,
          prior_mode: str = "dual", fusion_mode: str = "attention", use_cell_attention: bool = True):
  
    """
    Main function to load data, build networks, and run the scNET training pipeline.
    Args:
      obj (AnnData, optional): AnnData obj.
      pre_processing_flag (bool, optional): If True, perform pre-processing steps.
      biogrid_flag (bool, optional): If True, use BioGRID-formatted data for network building.
      human_flag (bool, optional): Controls gene name casing in the network.
      number_of_batches (int, optional): Number of mini-batches for the training.
      split_cells (bool, optional): If True, split by cells instead of edges during training.
      n_neighbors (int, optional): Number of neighbors for building the adjacency graph.
      max_epoch (int, optional): Max number of epochs for model training.
      model_name (str, optional): Identifier for saving the model outputs.
      save_model_flag (bool, optional): If True, save the trained model.
      bbknn_flag (bool, optional): If True, use BBKNN for building the adjacency graph.
      attention_type (str): "global" | "node" | "fixed" for PPI/GO fusion (ignored when fusion_mode="concat").
      gate_hidden_dim (int): Hidden size for per-node gate MLPs when attention_type="node".
      random_seed (int, optional): RNG seed; overridden by env SCNET_RANDOM_SEED if set.
      prior_mode (str): "dual" (PPI+GO), "ppi_only" (gene graph = PPI), "go_only" (gene graph = GO).
      fusion_mode (str): "attention" (weighted / gated) or "concat" (Linear on concat embeddings).
      use_cell_attention (bool): If False, cell-view encoder uses GCN on KNN without Transformer attention or pruning.
      Env SCNET_NUMBER_OF_BATCHES: if set, overrides number_of_batches (smaller per-step batches help MPS memory).
    Returns:
      scNET: A trained scNET model.
    """
    env_seed = os.environ.get("SCNET_RANDOM_SEED")
    seed = int(env_seed) if env_seed is not None and env_seed != "" else (
        int(random_seed) if random_seed is not None else 42
    )
    _set_random_seed(seed)
    _nb_env = os.environ.get("SCNET_NUMBER_OF_BATCHES", "").strip()
    if _nb_env:
        number_of_batches = max(2, int(_nb_env))
        print(f"[Config] SCNET_NUMBER_OF_BATCHES={number_of_batches} (env)")
    print(f"[run_scNET main_2] random_seed={seed}")
    print(
        f"[run_scNET main_2] device={device} "
        f"(cuda={torch.cuda.is_available()}, "
        f"mps={bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())})"
    )

    if pre_processing_flag:
       obj = pre_processing(obj,n_neighbors)

    else:
      if obj.raw is None:
        obj.raw = obj.copy()
      #sc.pp.log1p(obj)  # <- 你现在输入是 z-score，不要在这里再 log1p
      #obj.X = obj.raw.X  # <- 也不建议强行覆盖 X
      if not bbknn_flag:
        sc.pp.neighbors(obj, n_neighbors=n_neighbors, n_pcs=15)
    
    if obj.obs.shape[0] > MAX_CELLS_FOR_SPLITING:
       split_cells = True

    print(
        f"[Config] cells={obj.obs.shape[0]}, split_cells={split_cells} "
        f"(auto when cells>{MAX_CELLS_FOR_SPLITING})"
    )

    if split_cells:
       batch_size = obj.obs.shape[0] // number_of_batches
       if batch_size > MAX_CELLS_BATCH_SIZE:
          number_of_batches = obj.obs.shape[0] // MAX_CELLS_BATCH_SIZE

    # 修改ppi文件来源，目的是导入自己的ppi文件
    if (ppi_df is not None) or (ppi_path is not None):
        if ppi_df is None:
            net = pd.read_csv(ppi_path).drop_duplicates()
        else:
            net = ppi_df.drop_duplicates()

        # 你的拟南芥 PPI 建议列名就是 Source/Target/Conn（和 build_network 对齐）
        _, gp_ppi, node_feature, go_net_df = build_network(
            obj,
            net,
            biogrid_flag=False,
            human_flag=True,
            go_file_path=go_path,
            use_go_prior=use_go_prior,
        )
        print(f"Custom PPI loaded. N genes: {node_feature.shape}")

        # ================= 保存基因名列表 =================
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

            # 把基因列表也存到 output_dir 里
        gene_save_path = os.path.join(output_dir, f"genes_used_{model_name}.csv")

        # 确保文件夹存在
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        gene_save_path = os.path.join(output_dir, f"genes_used_{model_name}.csv")

        print(f"[Info] 正在保存模型使用的基因列表到: {gene_save_path}")
        pd.DataFrame(node_feature.index, columns=['Gene']).to_csv(gene_save_path, index=False)
        # ==========================================================
    else:
        raise ValueError(
            "PlantGCN slim package requires custom priors. "
            "Please provide ppi_path or ppi_df (and optional go_path)."
        )

    nodes_ordered = list(node_feature.index)
    mapping = dict(zip(nodes_ordered, range(len(nodes_ordered))))
    ppi_edge_index, _ = nx_to_pyg_edge_index(gp_ppi, mapping=mapping)
    ppi_edge_index = ppi_edge_index.long().to(device)
    if go_net_df is not None and len(go_net_df) > 0:
        gp_go = nx.from_pandas_edgelist(go_net_df, "Source", "Target", edge_attr=["Conn"])
        go_edge_index, _ = nx_to_pyg_edge_index(gp_go, mapping=mapping)
        go_edge_index = go_edge_index.long().to(device)
    else:
        go_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

    pm = (prior_mode or "dual").strip().lower()
    empty_go = torch.empty((2, 0), dtype=torch.long, device=device)
    if pm == "go_only":
        if go_edge_index.numel() == 0:
            raise ValueError("prior_mode=go_only requires a non-empty GO network.")
        primary_edge_index = go_edge_index
        secondary_edge_index = empty_go
        print(f"[Config] prior_mode=go_only: gene-level graph uses GO edges only ({primary_edge_index.shape[1]} edges).")
    elif pm == "ppi_only":
        primary_edge_index = ppi_edge_index
        secondary_edge_index = empty_go
        print(f"[Config] prior_mode=ppi_only: gene-level graph uses PPI only (GO branch disabled).")
    elif pm == "dual":
        primary_edge_index = ppi_edge_index
        secondary_edge_index = go_edge_index
    else:
        raise ValueError('prior_mode must be "dual", "go_only", or "ppi_only", got %r' % (prior_mode,))

    if split_cells:
      obj = obj[:,node_feature.index]
      sc.pp.highly_variable_genes(obj,n_top_genes=DE_GENES_NUM)
      highly_variable_index =  obj.var.highly_variable 
      if highly_variable_index.sum() < 1000 or highly_variable_index.sum() > 5000:
        obj.var["std"] = sc.get.obs_df(obj.raw.to_adata(),list(obj.var.index)).std()
        highly_variable_index = obj.var["std"]  >= obj.var["std"].sort_values(ascending=False)[3500]
      
      print(f"Highly variable genes: {highly_variable_index.sum()}")

  
    else:
      obj = obj[:,node_feature.index]
      knn_edge_index, highly_variable_index = build_knn_graph(obj)    
      loader = mini_batch_knn(knn_edge_index, knn_edge_index.shape[1] // number_of_batches)
  
    highly_variable_index = highly_variable_index[node_feature.index]
    embedding_dir = os.path.join(output_dir, "Embedding")
    os.makedirs(embedding_dir, exist_ok=True)
    node_feature.to_pickle(os.path.join(embedding_dir, "node_features_" + model_name + ".pkl"))

    x = node_feature.values

    x = torch.tensor(x, dtype=torch.float32).cpu()
    if split_cells: 
      loader = mini_batch_cells(x, obj.obsp["distances"], x.shape[1] // number_of_batches)

    data = Data(x, primary_edge_index)
    data.go_edge_index = secondary_edge_index
    data = train_test_split_edges(data,test_ratio=0.2, val_ratio=0)

    if hasattr(data, 'train_pos_edge_index'):
        data.train_pos_edge_index = data.train_pos_edge_index.long().to(device)
    if hasattr(data, 'test_pos_edge_index'):
        data.test_pos_edge_index = data.test_pos_edge_index.long().to(device)
    if hasattr(data, 'test_neg_edge_index'):
        data.test_neg_edge_index = data.test_neg_edge_index.long().to(device)
    if hasattr(data, 'val_pos_edge_index'):
        data.val_pos_edge_index = data.val_pos_edge_index.long().to(device)
    if hasattr(data, 'val_neg_edge_index'):
        data.val_neg_edge_index = data.val_neg_edge_index.long().to(device)

    model = train(data, loader, highly_variable_index, number_of_batches=number_of_batches, max_epoch=max_epoch, 
                    rduce_interavel=30,model_name=model_name, cell_flag=split_cells,output_dir=output_dir,
                    attention_type=attention_type, gate_hidden_dim=gate_hidden_dim,
                    fusion_mode=fusion_mode, use_cell_attention=use_cell_attention)
    
    if save_model_flag:
      models_dir = os.path.join(output_dir, "Models")
      os.makedirs(models_dir, exist_ok=True)
      save_model(os.path.join(models_dir, "PlantGCN_" + model_name + ".pt"), model)

    return model