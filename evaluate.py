#!/usr/bin/env python3
"""
Evaluate PlantGCN embedding with intrinsic/pathway metrics used in the paper workflow.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
from typing import Any, Dict, List

import numpy as np

from evaluation_metrics import align_emb_to_universe, build_kegg_pathways, modularity_q99, tune_kegg_one

SPURIOUS_NOTE = (
    "ATRM/directed metrics and some KEGG labels are Arabidopsis-oriented. "
    "Use species-specific benchmarks for publication-level claims."
)


def _read_genes_list(path: str) -> List[str]:
    genes: List[str] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "Gene" not in reader.fieldnames:
            raise ValueError(f"{path} must have a 'Gene' column")
        for row in reader:
            g = (row.get("Gene") or "").strip().upper()
            if g:
                genes.append(g)
    seen = set()
    out: List[str] = []
    for g in genes:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", required=True, help="row_embedding_*.pkl")
    parser.add_argument("--genes", required=True, help="genes_used_*.csv with Gene column")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--label", default="plantgcn_eval")
    args = parser.parse_args()

    with open(args.emb, "rb") as f:
        emb = pickle.load(f)
    emb = np.asarray(emb, dtype=np.float32)
    genes_emb = _read_genes_list(args.genes)
    if emb.shape[0] != len(genes_emb):
        print(
            f"Warning: embedding rows {emb.shape[0]} != genes CSV rows {len(genes_emb)} "
            "(metrics assume row i <-> gene i)."
        )

    universe = genes_emb
    x_aligned, hit = align_emb_to_universe(emb, genes_emb, universe)
    q99 = modularity_q99(x_aligned)

    pathways = build_kegg_pathways(universe)
    if len(pathways) == 0:
        kegg = float("nan")
        kegg_note = "No KEGG pathways passed filters for this gene universe."
    else:
        kegg = tune_kegg_one(x_aligned, pathways)
        kegg_note = ""

    out: Dict[str, Any] = {
        "label": args.label,
        "emb_path": os.path.abspath(args.emb),
        "genes_csv": os.path.abspath(args.genes),
        "gene_alignment_note": f"{hit}/{len(universe)} (universe = trained genes)",
        "Q99": q99,
        "KEGG_AUC": kegg,
        "KEGG_note": kegg_note or None,
        "TF_AUROC": float("nan"),
        "TF_AUPRC": float("nan"),
        "TF_note": "Not computed in this slim evaluation script.",
        "Direct_P@10": float("nan"),
        "Direct_P@20": float("nan"),
        "Direct_P@50": float("nan"),
        "Direct_AUPRC_median": float("nan"),
        "directed_note": "Not computed in this slim evaluation script.",
        "species_note": SPURIOUS_NOTE,
    }

    def _json_safe(x: Any) -> Any:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return x

    out_print = {k: _json_safe(v) for k, v in out.items()}

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("Saved", args.out_json)

    print(json.dumps(out_print, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
