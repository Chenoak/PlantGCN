# PlantGCN

This repository contains a **training/evaluation-only** release for PlantGCN.
All figure/table generation scripts were removed for supplementary-code packaging.

## 1) Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Main framework version: **PyTorch 2.3.1**.

## 2) Data

Use GEO datasets:

- GSE152766 (Arabidopsis)
- GSE232863 (Rice)

Download raw matrix files from GEO, then prepare:

- expression matrix CSV
- PPI prior CSV (`Source,Target[,Conn]`)
- GO prior CSV (`Source,Target[,Conn]`)

By default, `train.py` reads from `data/`:

- `data/expression_counts_4k.csv`
- `data/arabidopsis_ppi.csv`
- `data/arabidopsis_go_knn10.csv`

You can override all paths via CLI args (`--expr --ppi --go`) or environment variables.

## 3) Train

```bash
python train.py \
  --expr data/expression_counts_4k.csv \
  --ppi data/arabidopsis_ppi.csv \
  --go data/arabidopsis_go_knn10.csv \
  --model-name PlantGCN_main
```

Outputs are written to `outputs/` by default:

- `outputs/Embedding/row_embedding_<MODEL_NAME>.pkl`
- `outputs/Embedding/col_embedding_<MODEL_NAME>.pkl`
- `outputs/genes_used_<MODEL_NAME>.csv`
- `outputs/Models/PlantGCN_<MODEL_NAME>.pt`

## 4) Evaluate

```bash
python evaluate.py \
  --emb outputs/Embedding/row_embedding_PlantGCN_main.pkl \
  --genes outputs/genes_used_PlantGCN_main.csv \
  --out-json outputs/eval_PlantGCN_main.json
```

Current evaluation script reports intrinsic/pathway metrics (e.g. Q99, KEGG AUC) without plotting.

## 5) Innovation-to-Code Map

Core method innovations and their implementation locations:

- **Dual-prior gene encoder (PPI + GO):**
  `plantgcn/MultyGraphModel_2.py` (`DimEncoder`, dual `gcn_ppi` + `gcn_go` branches)
- **Prior fusion variants (GFP / NPA / FIXED):**
  `plantgcn/MultyGraphModel_2.py` (`attention_type="global"|"node"|"fixed"`)
- **Node-wise Prior Attention (NPA, per-gene adaptive weights):**
  `plantgcn/MultyGraphModel_2.py` (`mlp_gate_ppi`, `mlp_gate_go`, `alpha_ppi`, `alpha_go`)
- **Prior-mode ablation support (`dual` / `ppi_only` / `go_only`):**
  `plantgcn/main_2.py` (`prior_mode` routing and `data.go_edge_index` assignment)
- **Paper naming alignment (GFP/NPA/FIXED ↔ implementation):**
  `plantgcn/prior_fusion_naming.py`
- **Reproducible CLI exposure of innovation-related switches:**
  `train.py` (`--prior-mode`, `--attention-type`, `--fusion-mode`, `--use-cell-attention`)


