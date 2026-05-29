#!/usr/bin/env python3
"""
Train PlantGCN (PPI + GO dual prior) via plantgcn.main_2.run_scNET.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import scanpy as sc

from plantgcn.main_2 import run_scNET
from plantgcn.prior_fusion_naming import DISPLAY_NAME, NPA_CODE, attention_type_from_code

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _default_work_dir() -> str:
    return os.environ.get("SCNET_WORK_DIR", str(PROJECT_ROOT / "data"))


def _default_output_dir() -> str:
    return os.environ.get("SCNET_OUTPUT_DIR", str(PROJECT_ROOT / "outputs"))


def _parse_bool(s: str) -> bool:
    sl = str(s).strip().lower()
    if sl in ("0", "false", "no", "off"):
        return False
    return sl in ("1", "true", "yes", "y", "on")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train PlantGCN. CLI options override env.")
    p.add_argument("--expr", default=None, help="Expression CSV. Rows=genes, Cols=cells (or transpose).")
    p.add_argument("--ppi", default=None, help="PPI CSV with columns: Source,Target[,Conn].")
    p.add_argument("--go", default=None, help="GO prior CSV with columns: Source,Target[,Conn].")
    p.add_argument("--work-dir", default=None, help="Default data directory if --expr/--ppi/--go are omitted.")
    p.add_argument("--output-dir", default=None, help="Model output directory.")
    p.add_argument("--prior-mode", default=None, choices=("dual", "ppi_only", "go_only"))
    p.add_argument("--attention-type", default=None, choices=("global", "node", "fixed"))
    p.add_argument("--fusion-mode", default=None, choices=("attention", "concat"))
    p.add_argument("--use-cell-attention", default=None, type=str, metavar="BOOL")
    p.add_argument("--model-name", default=None)
    p.add_argument("--max-epoch", default=None, type=int)
    return p


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    args = _build_parser().parse_args()

    work_dir = args.work_dir or _default_work_dir()
    output_dir = args.output_dir or _default_output_dir()
    os.makedirs(output_dir, exist_ok=True)

    expr_path = args.expr or os.environ.get("SCNET_EXPR_PATH", "").strip() or os.path.join(work_dir, "expression_counts_4k.csv")
    ppi_path = args.ppi or os.environ.get("SCNET_PPI_PATH", "").strip() or os.path.join(work_dir, "arabidopsis_ppi.csv")
    go_path = args.go or os.environ.get("SCNET_GO_PATH", "").strip() or os.path.join(work_dir, "arabidopsis_go_knn10.csv")

    print(f"Expression: {expr_path}")
    print(f"PPI: {ppi_path}")
    print(f"GO: {go_path}")
    print("1) Load expression matrix...")
    adata = sc.read_csv(expr_path)
    if adata.shape[0] < adata.shape[1]:
        adata = adata.T
    print(f"   Shape: {adata.shape}")

    if _parse_bool(os.environ.get("SCNET_UPPERCASE_GENES", "0")):
        print("   [normalize] SCNET_UPPERCASE_GENES=1: uppercase gene IDs + network tables.")
        adata.var_names = [str(x).upper() for x in adata.var_names]
        _tmpdir = tempfile.mkdtemp(prefix="scnet_net_")
        ppi_df = pd.read_csv(ppi_path)
        if "Source" in ppi_df.columns:
            ppi_df["Source"] = ppi_df["Source"].astype(str).str.upper()
        if "Target" in ppi_df.columns:
            ppi_df["Target"] = ppi_df["Target"].astype(str).str.upper()
        ppi_path = os.path.join(_tmpdir, "ppi_upper.csv")
        ppi_df.to_csv(ppi_path, index=False)

        go_df = pd.read_csv(go_path)
        if "Source" in go_df.columns:
            go_df["Source"] = go_df["Source"].astype(str).str.upper()
        if "Target" in go_df.columns:
            go_df["Target"] = go_df["Target"].astype(str).str.upper()
        go_path = os.path.join(_tmpdir, "go_upper.csv")
        go_df.to_csv(go_path, index=False)

    print("2) Preprocess (PCA / neighbors)...")
    adata.raw = adata
    sc.pp.pca(adata, n_comps=50)
    sc.pp.neighbors(adata, n_neighbors=25, n_pcs=15)

    max_epoch = args.max_epoch if args.max_epoch is not None else int(os.environ.get("TRAIN_MAX_EPOCH", "250"))
    prior_code = os.environ.get("PRIOR_FUSION", NPA_CODE).strip().upper()
    if args.attention_type is not None:
        attention_type = args.attention_type
    else:
        attention_type = attention_type_from_code(prior_code)

    prior_mode = args.prior_mode or os.environ.get("PRIOR_MODE", "dual").strip().lower()
    fusion_mode = args.fusion_mode or os.environ.get("FUSION_MODE", "attention").strip().lower()
    if args.use_cell_attention is not None:
        use_cell_attention = _parse_bool(args.use_cell_attention)
    else:
        use_cell_attention = _parse_bool(os.environ.get("USE_CELL_ATTENTION", "1"))

    if args.model_name:
        model_name = args.model_name
    else:
        default_name = (
            "PlantGCN_NPA_cells10293"
            if prior_code == NPA_CODE and prior_mode == "dual" and fusion_mode == "attention" and use_cell_attention
            else f"PlantGCN_{prior_code}_pm{prior_mode}_fm{fusion_mode}_cells10293"
        )
        model_name = os.environ.get("MODEL_NAME", default_name)
    gate_hd = int(os.environ.get("GATE_HIDDEN_DIM", "64"))

    disp = DISPLAY_NAME.get(prior_code, prior_code)
    print(
        f"3) Train PlantGCN [{prior_code}] - {disp}, "
        f"prior_mode={prior_mode}, fusion_mode={fusion_mode}, use_cell_attention={use_cell_attention}, "
        f"attention_type={attention_type}, max_epoch={max_epoch}, model_name={model_name}"
    )
    run_scNET(
        adata,
        pre_processing_flag=False,
        human_flag=True,
        biogrid_flag=False,
        ppi_path=ppi_path,
        go_path=go_path,
        use_go_prior=True,
        max_epoch=max_epoch,
        model_name=model_name,
        output_dir=output_dir,
        save_model_flag=True,
        attention_type=attention_type,
        gate_hidden_dim=gate_hd,
        random_seed=int(os.environ.get("SCNET_RANDOM_SEED", "42")),
        prior_mode=prior_mode,
        fusion_mode=fusion_mode,
        use_cell_attention=use_cell_attention,
    )

    genes_out = os.path.join(output_dir, f"genes_used_{model_name}.csv")
    genes_in = os.path.join(work_dir, f"genes_used_{model_name}.csv")
    if os.environ.get("SKIP_GENE_SYNC") != "1" and os.path.isfile(genes_out):
        import shutil

        shutil.copy2(genes_out, genes_in)
        print(f"Synced gene list: {genes_out} -> {genes_in}")

    print("Done. Embeddings:", os.path.join(output_dir, "Embedding"))
