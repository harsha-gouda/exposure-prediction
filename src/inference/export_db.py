"""
Export model predictions for ALL observed (compound, label) pairs across all variables
into a single SQLite database for use as a web lookup table.

Schema
------
predictions  — one row per (variable, label, smiles) triple
compounds    — deduplicated compound metadata

Usage
-----
    PYTHONPATH=. python src/inference/export_db.py \
        --db-path data/predictions/exposure_predictions.db \
        --graph-dir data/cache \
        --models-dir data/models \
        --min-count 10
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

from src.models.configs import ModelConfig
from src.models.hetero_gat import HeteroLinkPredModel

SUPERVISED_EDGE_TYPE = ("compound", "specific_to", "metadata_value")

VARIABLES = [
    "SampleType",
    "DOIDCommonName",
    "UBERONBodyPartName",
    "HealthStatus",
    "Country",
    "BiologicalSex",
]


# ─────────────────────────────────────────────────────────────────────────────
# DB setup
# ─────────────────────────────────────────────────────────────────────────────

def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (
            variable        TEXT    NOT NULL,
            label           TEXT    NOT NULL,
            smiles          TEXT    NOT NULL,
            compound_id     TEXT,
            compound_name   TEXT,
            score           REAL,
            specificity_score REAL,
            odds_ratio      REAL,
            sample_count    INTEGER,
            PRIMARY KEY (variable, label, smiles)
        );

        CREATE TABLE IF NOT EXISTS compounds (
            smiles          TEXT    PRIMARY KEY,
            compound_id     TEXT,
            compound_name   TEXT
        );

        CREATE TABLE IF NOT EXISTS variables (
            variable        TEXT    PRIMARY KEY,
            n_labels        INTEGER,
            n_compounds     INTEGER,
            n_predictions   INTEGER,
            exported_at     TEXT
        );
    """)
    conn.commit()


def _create_indexes(conn: sqlite3.Connection) -> None:
    """Create indexes after bulk insert for speed."""
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_pred_smiles    ON predictions (smiles);
        CREATE INDEX IF NOT EXISTS idx_pred_variable  ON predictions (variable);
        CREATE INDEX IF NOT EXISTS idx_pred_label     ON predictions (variable, label);
        CREATE INDEX IF NOT EXISTS idx_pred_spec      ON predictions (variable, label, specificity_score DESC);
        CREATE INDEX IF NOT EXISTS idx_pred_score     ON predictions (variable, label, score DESC);
        CREATE INDEX IF NOT EXISTS idx_pred_or        ON predictions (variable, label, odds_ratio DESC);
    """)
    conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Per-variable export
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _export_variable(
    variable: str,
    graph_dir: Path,
    models_dir: Path,
    conn: sqlite3.Connection,
    min_count: int,
    device_t: torch.device,
) -> int:
    """Score all observed pairs for one variable and insert into DB. Returns row count."""
    graph_path   = graph_dir  / f"{variable}_graph.pt"
    mappings_path = graph_dir / f"{variable}_mappings.json"
    model_path   = models_dir / f"{variable}_linkpred_kfold.pt"

    for p in [graph_path, mappings_path, model_path]:
        if not p.exists():
            print(f"  [SKIP] {variable} — missing file: {p}")
            return 0

    wall = time.perf_counter()
    print(f"\n{'='*60}")
    print(f"  Exporting: {variable}")
    print(f"{'='*60}")

    # ── Load graph ────────────────────────────────────────────────────
    print("  Loading graph...", flush=True)
    data = torch.load(graph_path, map_location="cpu", weights_only=False)

    with open(mappings_path) as f:
        mappings = json.load(f)

    idx_to_smiles      = mappings["smiles_by_idx"]
    idx_to_label       = mappings["idx_to_label"]
    idx_to_compound_id = mappings["idx_to_compound_id"]
    idx_to_name        = mappings.get("name_by_idx", {})

    N_compounds = data["compound"].num_nodes
    N_labels    = data["metadata_value"].num_nodes

    # ── Load model ────────────────────────────────────────────────────
    print("  Loading model...", flush=True)
    ckpt = torch.load(model_path, map_location=device_t, weights_only=False)
    cfg  = ModelConfig(**ckpt["config"])

    model = HeteroLinkPredModel(
        data.metadata(), cfg,
        supervised_edge_types=[SUPERVISED_EDGE_TYPE],
        data=data,
    ).to(device_t)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── Forward pass ──────────────────────────────────────────────────
    print(f"  Forward pass ({N_compounds:,} compounds, {N_labels} labels)...", flush=True)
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

    # ── OR / count lookup ─────────────────────────────────────────────
    or_lookup:    dict[tuple[int, int], float] = {}
    count_lookup: dict[tuple[int, int], int]   = {}
    obs_et = data["compound", "observed_in", "metadata_value"]
    ei = obs_et.edge_index
    if hasattr(obs_et, "edge_or"):
        for k in range(ei.shape[1]):
            or_lookup[(int(ei[0, k]), int(ei[1, k]))] = float(obs_et.edge_or[k])
    if hasattr(obs_et, "edge_count"):
        for k in range(ei.shape[1]):
            count_lookup[(int(ei[0, k]), int(ei[1, k]))] = int(obs_et.edge_count[k])

    # ── Candidate pairs (observed only, min_count filter) ─────────────
    obs_ei = data["compound", "observed_in", "metadata_value"].edge_index
    if min_count > 0 and count_lookup:
        keep_mask = torch.tensor([
            count_lookup.get((int(obs_ei[0, k]), int(obs_ei[1, k])), 0) >= min_count
            for k in range(obs_ei.shape[1])
        ])
        obs_ei = obs_ei[:, keep_mask]

    all_pairs = obs_ei.to(device_t)
    print(f"  Scoring {all_pairs.shape[1]:,} pairs (min_count≥{min_count})...", flush=True)

    CHUNK = 500_000
    all_scores: list[torch.Tensor] = []
    for start in range(0, all_pairs.shape[1], CHUNK):
        chunk = all_pairs[:, start:start + CHUNK]
        s = model.predict_edge_scores(z_dict, SUPERVISED_EDGE_TYPE, chunk)
        all_scores.append(torch.sigmoid(s).cpu())

    scores_flat = torch.cat(all_scores).numpy()
    pairs_np    = all_pairs.cpu().numpy()

    # ── Specificity normalization ──────────────────────────────────────
    comp_sum   = np.zeros(N_compounds)
    comp_count = np.zeros(N_compounds, dtype=int)
    for idx, s in zip(pairs_np[0], scores_flat):
        comp_sum[idx]   += s
        comp_count[idx] += 1
    with np.errstate(invalid="ignore"):
        comp_mean = np.where(comp_count > 0, comp_sum / comp_count, 0.0)
    specificity = scores_flat - comp_mean[pairs_np[0]]

    # ── Insert into DB ────────────────────────────────────────────────
    print("  Inserting into database...", flush=True)
    rows = []
    compound_rows = {}
    for k in range(len(scores_flat)):
        c_i, l_i = int(pairs_np[0, k]), int(pairs_np[1, k])
        smi  = idx_to_smiles[str(c_i)]
        cid  = idx_to_compound_id[str(c_i)]
        name = idx_to_name.get(str(c_i), "")
        key  = (c_i, l_i)
        rows.append((
            variable,
            idx_to_label[str(l_i)],
            smi,
            cid,
            name,
            round(float(scores_flat[k]), 6),
            round(float(specificity[k]),  6),
            round(or_lookup.get(key,    float("nan")), 4),
            count_lookup.get(key, 0),
        ))
        if smi not in compound_rows:
            compound_rows[smi] = (smi, cid, name)

    conn.executemany(
        "INSERT OR REPLACE INTO predictions "
        "(variable, label, smiles, compound_id, compound_name, "
        " score, specificity_score, odds_ratio, sample_count) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.executemany(
        "INSERT OR IGNORE INTO compounds (smiles, compound_id, compound_name) VALUES (?,?,?)",
        list(compound_rows.values()),
    )
    from datetime import datetime
    conn.execute(
        "INSERT OR REPLACE INTO variables "
        "(variable, n_labels, n_compounds, n_predictions, exported_at) VALUES (?,?,?,?,?)",
        (variable, N_labels, N_compounds, len(rows), datetime.utcnow().isoformat()),
    )
    conn.commit()

    elapsed = time.perf_counter() - wall
    print(f"  Done: {len(rows):,} predictions inserted  ({elapsed:.1f}s)", flush=True)
    return len(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def export_all(
    db_path: str,
    graph_dir: str = "data/cache",
    models_dir: str = "data/models",
    variables: list[str] = None,
    min_count: int = 10,
    device: str = "cpu",
) -> None:
    if variables is None:
        variables = VARIABLES

    db_path_p  = Path(db_path)
    db_path_p.parent.mkdir(parents=True, exist_ok=True)
    graph_dir_p  = Path(graph_dir)
    models_dir_p = Path(models_dir)
    device_t     = torch.device(device)

    print(f"\nOpening database: {db_path_p}")
    conn = sqlite3.connect(str(db_path_p))
    _create_schema(conn)

    total_rows = 0
    wall = time.perf_counter()
    for var in variables:
        total_rows += _export_variable(var, graph_dir_p, models_dir_p, conn, min_count, device_t)

    print("\nBuilding indexes...", flush=True)
    _create_indexes(conn)
    conn.close()

    elapsed = time.perf_counter() - wall
    print(f"\n{'='*60}")
    print(f"  Export complete")
    print(f"  Total predictions : {total_rows:,}")
    print(f"  Database          : {db_path_p}  ({db_path_p.stat().st_size / 1e6:.1f} MB)")
    print(f"  Total time        : {elapsed:.1f}s")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export all predictions to SQLite lookup DB")
    parser.add_argument("--db-path",    type=str, default="data/predictions/exposure_predictions.db")
    parser.add_argument("--graph-dir",  type=str, default="data/cache")
    parser.add_argument("--models-dir", type=str, default="data/models")
    parser.add_argument("--variables",  type=str, nargs="+", default=None,
                        help="Subset of variables to export (default: all)")
    parser.add_argument("--min-count",  type=int, default=10,
                        help="Min sample count to include a (compound, label) pair")
    parser.add_argument("--device",     type=str, default="cpu")
    args = parser.parse_args()

    export_all(
        db_path=args.db_path,
        graph_dir=args.graph_dir,
        models_dir=args.models_dir,
        variables=args.variables,
        min_count=args.min_count,
        device=args.device,
    )
