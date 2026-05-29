#!/usr/bin/env python3
"""Minimal intrinsic/pathway metrics for PlantGCN evaluation (no plotting)."""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
KEGG_GMT_PATH = (
    os.environ.get("KEGG_GMT_PATH", "").strip()
    or os.path.join(PROJECT_ROOT, "data", "KEGG_Arabidopsis.gmt")
)

MIN_GENES, MAX_GENES, N_FOLDS = 10, 300, 3
C_VALUES = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]


def build_kegg_pathways(universe: List[str]) -> Dict[str, np.ndarray]:
    if not os.path.isfile(KEGG_GMT_PATH):
        return {}
    g2i = {g: i for i, g in enumerate(universe)}
    pathways: Dict[str, np.ndarray] = {}
    with open(KEGG_GMT_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) < 3:
                continue
            genes = [g.upper() for g in p[2:] if g.upper() in g2i]
            if MIN_GENES <= len(genes) <= MAX_GENES:
                y = np.zeros(len(universe), dtype=int)
                y[[g2i[g] for g in genes]] = 1
                pathways[p[0]] = y
    return pathways


def tune_kegg_one(X: np.ndarray, pathways: Dict[str, np.ndarray]) -> float:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    best_auc = 0.0
    for c_val in C_VALUES:
        aucs: List[float] = []
        for _pn, y in pathways.items():
            if np.sum(y) < 2:
                continue
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
            fold_aucs: List[float] = []
            try:
                for train_idx, test_idx in skf.split(X_scaled, y):
                    clf = LogisticRegression(
                        solver="liblinear",
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                    )
                    clf.fit(X_scaled[train_idx], y[train_idx])
                    score = clf.decision_function(X_scaled[test_idx])
                    fold_aucs.append(roc_auc_score(y[test_idx], score))
                aucs.append(float(np.mean(fold_aucs)))
            except Exception:
                continue
        mean_auc = float(np.mean(aucs)) if aucs else 0.0
        if mean_auc > best_auc:
            best_auc = mean_auc
    return best_auc


def modularity_q99(X: np.ndarray) -> float:
    import community.community_louvain as community_louvain
    import networkx as nx

    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1e-10
    X_norm = X / norm
    sim_matrix = np.dot(X_norm, X_norm.T)
    np.fill_diagonal(sim_matrix, 0)
    cutoff = np.percentile(sim_matrix, 99)
    adj_binary = (sim_matrix > cutoff).astype(int)
    if np.sum(adj_binary) == 0:
        return 0.0
    graph = nx.from_numpy_array(adj_binary)
    partition = community_louvain.best_partition(graph, random_state=42)
    return float(community_louvain.modularity(partition, graph))


def align_emb_to_universe(
    emb: np.ndarray, source_genes: List[str], universe: List[str]
) -> Tuple[np.ndarray, int]:
    m = {g: i for i, g in enumerate(source_genes)}
    out = np.zeros((len(universe), emb.shape[1]), dtype=np.float32)
    hit = 0
    for i, g in enumerate(universe):
        j = m.get(g)
        if j is not None:
            out[i] = emb[j]
            hit += 1
    return out, hit
