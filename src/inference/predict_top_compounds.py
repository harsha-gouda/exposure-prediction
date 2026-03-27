"""
Score all (compound, label) pairs using a trained model and output
top-N SMILES per metadata category.

Usage:
    python -m src.inference.predict_top_compounds --variable SampleType
    python -m src.inference.predict_top_compounds --variable SampleType --top-n 20 --out-dir data/predictions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src.models.configs import ModelConfig
from src.models.hetero_gat import HeteroLinkPredModel

SUPERVISED_EDGE_TYPE = ("compound", "specific_to", "metadata_value")


@torch.no_grad()
def predict_top_compounds(
    variable: str,
    graph_dir: str = "data/cache",
    models_dir: str = "data/models",
    out_dir: str = "data/predictions",
    top_n: int = 20,
    device: str = "cpu",
    min_count: int = 10,
    score_unobserved: bool = False,
) -> pd.DataFrame:
    device_t = torch.device(device)

    # ── Load graph ──────────────────────────────────────────────────
    graph_path = Path(graph_dir) / f"{variable}_graph.pt"
    mappings_path = Path(graph_dir) / f"{variable}_mappings.json"
    model_path = Path(models_dir) / f"{variable}_linkpred_kfold.pt"

    for p in [graph_path, mappings_path, model_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    print(f"Loading graph from {graph_path}...")
    data = torch.load(graph_path, map_location="cpu", weights_only=False)

    with open(mappings_path) as f:
        mappings = json.load(f)

    idx_to_smiles      = mappings["smiles_by_idx"]       # str(i) → smiles
    idx_to_label       = mappings["idx_to_label"]        # str(i) → label string
    idx_to_compound_id = mappings["idx_to_compound_id"]  # str(i) → compound_id
    idx_to_name        = mappings.get("name_by_idx", {}) # str(i) → compound name (may be absent in old mappings)

    # Fallback: load Compound_Name from compounds.parquet if mappings lack it
    if not idx_to_name:
        compounds_path = Path(graph_dir) / "compounds.parquet"
        if compounds_path.exists():
            cmp_df = pd.read_parquet(compounds_path, columns=["compound_id", "Compound_Name"])
            cid_to_name = dict(zip(cmp_df["compound_id"].astype(str), cmp_df["Compound_Name"].fillna("")))
            idx_to_name = {i: cid_to_name.get(idx_to_compound_id[i], "") for i in idx_to_compound_id}

    N_compounds = data["compound"].num_nodes
    N_labels    = data["metadata_value"].num_nodes

    # ── Load model ───────────────────────────────────────────────────
    print(f"Loading model from {model_path}...")
    ckpt = torch.load(model_path, map_location=device_t, weights_only=False)
    cfg_dict = ckpt["config"]
    cfg = ModelConfig(**cfg_dict)

    model = HeteroLinkPredModel(
        data.metadata(),
        cfg,
        supervised_edge_types=[SUPERVISED_EDGE_TYPE],
        data=data,
    ).to(device_t)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── Forward pass ─────────────────────────────────────────────────
    print(f"Running forward pass ({N_compounds:,} compounds × {N_labels} labels)...")
    edge_attr_dict = {
        et: data[et].edge_attr.to(device_t)
        for et in data.edge_types
        if hasattr(data[et], "edge_attr") and data[et].edge_attr is not None
    }
    x_dict = model.init_node_features(data, device_t)
    z_dict = model(
        x_dict,
        {et: data[et].edge_index.to(device_t) for et in data.edge_types},
        edge_attr_dict,
    )

    # ── Build OR / count lookup from observed_in edges ───────────────
    or_lookup: dict[tuple[int, int], float] = {}
    count_lookup: dict[tuple[int, int], int] = {}
    ei = data["compound", "observed_in", "metadata_value"].edge_index
    obs_et = data["compound", "observed_in", "metadata_value"]
    if hasattr(obs_et, "edge_or"):
        edge_or_vals = obs_et.edge_or.numpy()
        for k in range(ei.shape[1]):
            or_lookup[(int(ei[0, k]), int(ei[1, k]))] = float(edge_or_vals[k])
    if hasattr(obs_et, "edge_count"):
        edge_count_vals = obs_et.edge_count.numpy()
        for k in range(ei.shape[1]):
            count_lookup[(int(ei[0, k]), int(ei[1, k]))] = int(edge_count_vals[k])

    # ── Build candidate pairs ─────────────────────────────────────────
    # Default: score only observed (compound, label) pairs from observed_in edges.
    # This prevents Tanimoto-smoothed hallucinations (compounds with 0 raw counts)
    # from flooding the top-N rankings.
    # Pass score_unobserved=True to score all N_compounds × N_labels pairs instead.
    if score_unobserved:
        print(f"Scoring all {N_compounds:,} compounds × {N_labels} labels (unobserved included)...")
        comp_idx  = torch.arange(N_compounds, device=device_t).repeat_interleave(N_labels)
        label_idx = torch.arange(N_labels,    device=device_t).repeat(N_compounds)
        all_pairs = torch.stack([comp_idx, label_idx], dim=0)
    else:
        obs_ei = data["compound", "observed_in", "metadata_value"].edge_index
        # Apply min_count filter to candidate pairs
        if min_count > 0 and count_lookup:
            keep = torch.tensor([
                count_lookup.get((int(obs_ei[0, k]), int(obs_ei[1, k])), 0) >= min_count
                for k in range(obs_ei.shape[1])
            ])
            obs_ei = obs_ei[:, keep]
        all_pairs = obs_ei.to(device_t)
        print(f"Scoring {all_pairs.shape[1]:,} observed pairs (min_count≥{min_count}, unobserved excluded)...")

    CHUNK = 500_000
    all_scores = []
    for start in range(0, all_pairs.shape[1], CHUNK):
        chunk_pairs = all_pairs[:, start:start + CHUNK]
        scores = model.predict_edge_scores(z_dict, SUPERVISED_EDGE_TYPE, chunk_pairs)
        all_scores.append(torch.sigmoid(scores).cpu())

    scores_flat = torch.cat(all_scores).numpy()          # [N_pairs]
    pairs_np    = all_pairs.cpu().numpy()                 # [2, N_pairs]

    # ── Specificity normalization ─────────────────────────────────────
    # Rank by (score - compound_mean_score) instead of raw score.
    # This penalises ubiquitous compounds that score equally high across every
    # label, and surfaces compounds that are genuinely specific to one label.
    import numpy as np
    comp_indices = pairs_np[0]
    compound_mean = {}
    for idx, s in zip(comp_indices, scores_flat):
        compound_mean[idx] = compound_mean.get(idx, 0.0) + s
    comp_count = {}
    for idx in comp_indices:
        comp_count[idx] = comp_count.get(idx, 0) + 1
    for idx in compound_mean:
        compound_mean[idx] /= comp_count[idx]
    specificity = scores_flat - np.array([compound_mean[c] for c in comp_indices])

    # ── Build per-label lookup ────────────────────────────────────────
    from collections import defaultdict
    label_to_entries: dict[int, list] = defaultdict(list)
    for k in range(len(scores_flat)):
        c_i, l_i = int(pairs_np[0, k]), int(pairs_np[1, k])
        label_to_entries[l_i].append((specificity[k], scores_flat[k], c_i))

    # ── Build results DataFrame ───────────────────────────────────────
    print("Building results table...")
    rows = []
    for label_i in range(N_labels):
        label_str = idx_to_label[str(label_i)]
        entries = label_to_entries.get(label_i, [])
        # sort by specificity score descending
        entries.sort(key=lambda x: x[0], reverse=True)

        seen_smiles: set[str] = set()
        rank = 0
        for spec_score, raw_score, comp_i in entries[:top_n * 3]:
            smi = idx_to_smiles[str(comp_i)]
            if smi in seen_smiles:
                continue
            seen_smiles.add(smi)
            rank += 1
            key = (comp_i, label_i)
            rows.append({
                "label": label_str,
                "rank": rank,
                "score": round(float(raw_score), 6),
                "specificity_score": round(float(spec_score), 6),
                "odds_ratio": round(or_lookup.get(key, float("nan")), 4),
                "sample_count": count_lookup.get(key, 0),
                "compound_name": idx_to_name.get(str(comp_i), ""),
                "smiles": smi,
                "compound_id": idx_to_compound_id[str(comp_i)],
            })
            if rank >= top_n:
                break

    df = pd.DataFrame(rows)

    # ── Save ──────────────────────────────────────────────────────────
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{variable}_top{top_n}_compounds.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved → {csv_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Top-{top_n} compounds per {variable} category")
    print(f"{'='*60}")
    for label_str, grp in df.groupby("label"):
        top1 = grp.iloc[0]
        name = top1["compound_name"] or top1["smiles"][:40]
        print(f"  {label_str:<30}  score: {top1['score']:.4f}  {name}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable",    type=str, required=True)
    parser.add_argument("--graph-dir",   type=str, default="data/cache")
    parser.add_argument("--models-dir",  type=str, default="data/models")
    parser.add_argument("--out-dir",     type=str, default="data/predictions")
    parser.add_argument("--top-n",             type=int,  default=20)
    parser.add_argument("--device",            type=str,  default="cpu")
    parser.add_argument("--min-count",         type=int,  default=10,
                        help="Min observed sample count for a (compound, label) pair to be ranked. "
                             "Filters out Tanimoto-smoothed hallucinations. Default: 10")
    parser.add_argument("--score-unobserved",  action="store_true",
                        help="Score all N_compounds × N_labels pairs instead of observed pairs only. "
                             "Not recommended: produces many zero-count results.")
    args = parser.parse_args()

    predict_top_compounds(
        variable=args.variable,
        graph_dir=args.graph_dir,
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        top_n=args.top_n,
        device=args.device,
        min_count=args.min_count,
        score_unobserved=args.score_unobserved,
    )
