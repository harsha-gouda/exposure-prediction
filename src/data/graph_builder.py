"""
Build PyTorch Geometric HeteroData graphs for a given redu_table variable.

Usage:
    python src/data/graph_builder.py --variable SampleType --parquet-dir data/cache --out-dir data/cache
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import HeteroData

from src.data.db_loader import load_variable_edges
from src.data.fingerprint_utils import build_fp_matrix, compute_tanimoto_knn_edges


def _canonical(smi: str) -> str:
    """Return RDKit canonical SMILES, or the original string on parse failure."""
    try:
        mol = Chem.MolFromSmiles(str(smi))
        return Chem.MolToSmiles(mol) if mol is not None else str(smi)
    except Exception:
        return str(smi)


def _canonicalize_and_merge(
    edges_df: pd.DataFrame,
    compounds_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Canonicalize SMILES with RDKit, then merge edges for compound_ids that
    resolve to the same canonical SMILES (e.g. aromatic C vs c, stereo variants
    that RDKit treats identically).

    Returns updated (edges_df, compounds_df) with no duplicate canonical SMILES.
    """
    compounds_df = compounds_df.copy()
    compounds_df["canonical_smiles"] = compounds_df["Smiles"].map(_canonical)

    # For each canonical SMILES pick the representative compound_id with the most
    # total observations (most data-rich entry wins).
    total_obs = edges_df.groupby("compound_id")["obs_count"].sum().rename("total_obs")
    compounds_df = compounds_df.join(total_obs, on="compound_id")
    compounds_df["total_obs"] = compounds_df["total_obs"].fillna(0)

    # representative = compound_id with highest obs within each canonical group
    rep_map = (
        compounds_df.sort_values("total_obs", ascending=False)
        .drop_duplicates(subset=["canonical_smiles"])
        .set_index("canonical_smiles")["compound_id"]
    )
    compounds_df["rep_id"] = compounds_df["canonical_smiles"].map(rep_map)

    n_before = compounds_df["compound_id"].nunique()
    n_after  = compounds_df["canonical_smiles"].nunique()
    if n_before != n_after:
        print(f"      SMILES dedup: {n_before:,} compound_ids → {n_after:,} unique canonical SMILES "
              f"({n_before - n_after:,} duplicates merged)")

    # Remap edges: all compound_ids → their canonical representative
    cid_to_rep = dict(zip(compounds_df["compound_id"], compounds_df["rep_id"]))
    edges_df = edges_df.copy()
    edges_df["compound_id"] = edges_df["compound_id"].map(cid_to_rep)
    # Re-aggregate: sum obs_count for merged compounds within same (compound, label)
    edges_df = (
        edges_df.groupby(["compound_id", "label"], as_index=False)
        .agg(obs_count=("obs_count", "sum"))
    )

    # Keep only representative rows in compounds_df, use canonical SMILES
    compounds_df = (
        compounds_df[compounds_df["compound_id"] == compounds_df["rep_id"]]
        .drop(columns=["rep_id", "total_obs"])
        .copy()
    )
    compounds_df["Smiles"] = compounds_df["canonical_smiles"]
    compounds_df = compounds_df.drop(columns=["canonical_smiles"]).reset_index(drop=True)

    return edges_df, compounds_df


def _step(label: str, step: int, total: int) -> float:
    """Print a step header and return the start time."""
    print(f"\n[{step}/{total}] {label}...")
    return time.perf_counter()


def _done(t0: float) -> None:
    print(f"      done  ({time.perf_counter() - t0:.1f}s)")

TANIMOTO_THRESHOLD = 0.7
TANIMOTO_K = 10


def build_hetero_graph(
    variable: str,
    parquet_dir: str = "data/cache",
    out_dir: str = "data/cache",
    tanimoto_threshold: float = TANIMOTO_THRESHOLD,
    tanimoto_k: int = TANIMOTO_K,
    min_obs: int = 10,
    min_or: float = 0.0,  # no longer used as a hard cutoff; kept for CLI back-compat
) -> HeteroData:
    """
    Build and save a HeteroData graph for the given redu_table variable.

    Node types:
        'compound'       → x: float32 [N, 2048] (Morgan fingerprints)
        'metadata_value' → num_nodes only (learnable embeddings in encoder)

    Edge types:
        ('compound', 'observed_in', 'metadata_value')  — weighted by log1p(obs_count)
        ('metadata_value', 'rev_observed_in', 'compound') — reverse
        ('compound', 'specific_to', 'metadata_value')  — ALL observed edges, supervised
                                                          with continuous soft_label=sigmoid(log_OR)
        ('compound', 'similar_to', 'compound')  — Tanimoto KNN
    """
    TOTAL_STEPS = 7
    wall = time.perf_counter()
    print(f"\n{'='*60}")
    print(f"  graph_builder  |  variable: {variable}")
    print(f"{'='*60}")

    # Step 1 — Load edges
    t0 = _step("Loading edges from parquet", 1, TOTAL_STEPS)
    edges_df, compounds_df = load_variable_edges(variable, parquet_dir, min_obs)
    _done(t0)

    # Step 2 — Canonicalize SMILES and merge duplicate compounds
    t0 = _step("Canonicalizing SMILES (RDKit) and merging duplicates", 2, TOTAL_STEPS)
    edges_df, compounds_df = _canonicalize_and_merge(edges_df, compounds_df)
    _done(t0)

    # Step 3 — Build index mappings
    t0 = _step("Building index mappings", 3, TOTAL_STEPS)
    compound_ids = compounds_df["compound_id"].tolist()
    compound_to_idx = {cid: i for i, cid in enumerate(compound_ids)}
    label_values = sorted(edges_df["label"].unique().tolist())
    label_to_idx = {lv: i for i, lv in enumerate(label_values)}
    N_compounds = len(compound_ids)
    N_labels = len(label_values)
    print(f"      compound nodes : {N_compounds:,}")
    print(f"      label nodes    : {N_labels}  {label_values}")
    print(f"      edges          : {len(edges_df):,}")
    _done(t0)

    # Step 4 — Compute edge attributes + split into observed_in / specific_to
    t0 = _step("Computing edge attributes (log-count + prevalence OR)", 4, TOTAL_STEPS)
    src_nodes = edges_df["compound_id"].map(compound_to_idx).values
    dst_nodes = edges_df["label"].map(label_to_idx).values
    obs_counts = edges_df["obs_count"].values.astype(np.float64)

    log_obs = np.log1p(obs_counts)
    std_log = log_obs.std()
    norm_obs = (log_obs - log_obs.mean()) / std_log if std_log > 0 else log_obs - log_obs.mean()

    label_counts_path = Path(parquet_dir) / "label_sample_counts.parquet"
    label_counts = pd.read_parquet(label_counts_path)
    label_counts = label_counts[label_counts["variable"] == variable]
    n_samples_map = dict(zip(label_counts["label_value"], label_counts["n_samples"]))
    total_samples = float(sum(n_samples_map.values()))

    n_samples_l     = edges_df["label"].map(n_samples_map).values.astype(np.float64)
    compound_totals = edges_df.groupby("compound_id")["obs_count"].transform("sum").values.astype(np.float64)

    a  = obs_counts
    b  = np.maximum(compound_totals - a, 0.0)
    c_ = np.maximum(n_samples_l - a,    0.0)
    d  = np.maximum((total_samples - n_samples_l) - b, 0.0)

    pc = 0.5
    log_or = np.log((a + pc) * (d + pc) / ((b + pc) * (c_ + pc)))
    # Replace any residual NaN/Inf (can occur when summed obs_count > n_samples after SMILES merge)
    log_or = np.nan_to_num(log_or, nan=0.0, posinf=0.0, neginf=0.0)
    std_or = log_or.std()
    norm_or = (log_or - log_or.mean()) / std_or if std_or > 0 else np.zeros_like(log_or)

    edge_attr_all = np.stack([norm_obs, norm_or], axis=1)  # [E, 2]

    # ── observed_in: ALL edges (used for message passing — model sees full connectivity) ──
    edge_index_all = torch.tensor(np.stack([src_nodes, dst_nodes], axis=0), dtype=torch.long)
    edge_attr_all_t = torch.tensor(edge_attr_all, dtype=torch.float32)

    # ── specific_to: ALL observed edges with continuous soft labels ──
    # soft_label = sigmoid(log_OR): enriched compounds (OR>1) → label>0.5,
    # neutral (OR=1) → 0.5, depleted (OR<1) → label<0.5.
    # No hard cutoff: every observed (compound, label) pair is a training target.
    print(f"      log_OR  mean={log_or.mean():.2f}  min={log_or.min():.2f}  max={log_or.max():.2f}")
    print(f"      Using all {len(edges_df):,} edges as supervised targets with soft OR labels (no hard cutoff)")

    edge_index_specific = edge_index_all.clone()
    edge_attr_specific  = edge_attr_all_t.clone()
    # sigmoid(log_OR) maps directly to (0,1): high-OR → near 1, low-OR → near 0
    soft_label_all = torch.tensor(1.0 / (1.0 + np.exp(-log_or)), dtype=torch.float32)
    _done(t0)

    # Step 5 — Decode Morgan fingerprints
    t0 = _step("Decoding Morgan fingerprints", 5, TOTAL_STEPS)
    fp_matrix   = build_fp_matrix(compounds_df, n_bits=2048)
    compound_x  = torch.tensor(fp_matrix, dtype=torch.float32)
    print(f"      fp matrix shape: {compound_x.shape}")
    _done(t0)

    # Step 6 — Tanimoto KNN edges
    t0 = _step(f"Computing Tanimoto KNN  (k={tanimoto_k}, threshold={tanimoto_threshold})", 6, TOTAL_STEPS)
    tanimoto_edge_index, tanimoto_edge_attr = compute_tanimoto_knn_edges(
        fp_matrix, k=tanimoto_k, threshold=tanimoto_threshold
    )
    print(f"      Tanimoto edges: {tanimoto_edge_index.shape[1]:,}")
    _done(t0)

    # Step 7 — Assemble and save
    t0 = _step("Assembling HeteroData and saving", 7, TOTAL_STEPS)
    data = HeteroData()
    data["compound"].x           = compound_x
    data["compound"].num_nodes   = N_compounds
    data["metadata_value"].num_nodes = N_labels

    # Raw OR and raw obs_count — stored separately, not used by model, used for output
    raw_or_all    = torch.tensor(np.exp(log_or), dtype=torch.float32)
    raw_count_all = torch.tensor(obs_counts,     dtype=torch.float32)

    # All compound↔label edges — used for message passing (GAT sees full connectivity)
    data["compound", "observed_in", "metadata_value"].edge_index  = edge_index_all
    data["compound", "observed_in", "metadata_value"].edge_attr   = edge_attr_all_t
    data["compound", "observed_in", "metadata_value"].edge_or     = raw_or_all
    data["compound", "observed_in", "metadata_value"].edge_count  = raw_count_all
    data["metadata_value", "rev_observed_in", "compound"].edge_index = edge_index_all.flip(0)
    data["metadata_value", "rev_observed_in", "compound"].edge_attr  = edge_attr_all_t.clone()

    # All observed edges — supervised targets with continuous soft_label = sigmoid(log_OR)
    data["compound", "specific_to", "metadata_value"].edge_index  = edge_index_specific
    data["compound", "specific_to", "metadata_value"].edge_attr   = edge_attr_specific
    data["compound", "specific_to", "metadata_value"].edge_or     = raw_or_all
    data["compound", "specific_to", "metadata_value"].edge_count  = raw_count_all
    data["compound", "specific_to", "metadata_value"].soft_label  = soft_label_all
    data["metadata_value", "rev_specific_to", "compound"].edge_index = edge_index_specific.flip(0)
    data["metadata_value", "rev_specific_to", "compound"].edge_attr  = edge_attr_specific.clone()

    data["compound", "similar_to", "compound"].edge_index = tanimoto_edge_index
    data["compound", "similar_to", "compound"].edge_attr  = tanimoto_edge_attr

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    graph_path = out / f"{variable}_graph.pt"
    torch.save(data, graph_path)

    mappings = {
        "variable": variable,
        "num_compounds": N_compounds,
        "num_labels": N_labels,
        "compound_id_to_idx": {str(k): v for k, v in compound_to_idx.items()},
        "idx_to_compound_id": {str(v): str(k) for k, v in compound_to_idx.items()},
        "label_to_idx": label_to_idx,
        "idx_to_label": {str(v): k for k, v in label_to_idx.items()},
        "smiles_by_idx": {str(i): compounds_df.iloc[i]["Smiles"] for i in range(N_compounds)},
        "name_by_idx": {str(i): str(compounds_df.iloc[i].get("Compound_Name", "")) for i in range(N_compounds)},
    }
    mappings_path = out / f"{variable}_mappings.json"
    with open(mappings_path, "w") as f:
        json.dump(mappings, f, indent=2)
    _done(t0)

    print(f"\n{data}")
    print(f"\n{'='*60}")
    print(f"  DONE  |  {variable}  |  total: {time.perf_counter() - wall:.1f}s")
    print(f"  graph  → {graph_path}")
    print(f"  mappings → {mappings_path}")
    print(f"{'='*60}\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build HeteroData graph for a redu_table variable")
    parser.add_argument("--variable", type=str, required=True, help="redu_table column name, e.g. SampleType")
    parser.add_argument("--parquet-dir", type=str, default="data/cache")
    parser.add_argument("--out-dir", type=str, default="data/cache")
    parser.add_argument("--tanimoto-threshold", type=float, default=TANIMOTO_THRESHOLD)
    parser.add_argument("--tanimoto-k", type=int, default=TANIMOTO_K)
    parser.add_argument("--min-obs", type=int, default=10)
    parser.add_argument("--min-or", type=float, default=1.5,
                        help="Min odds ratio for supervised (specific_to) edges. "
                             "Compounds below this threshold in all categories get no training positives.")
    args = parser.parse_args()

    build_hetero_graph(
        variable=args.variable,
        parquet_dir=args.parquet_dir,
        out_dir=args.out_dir,
        tanimoto_threshold=args.tanimoto_threshold,
        tanimoto_k=args.tanimoto_k,
        min_obs=args.min_obs,
        min_or=args.min_or,
    )
