"""
Full pipeline: build graphs → train models → export all predictions to SQLite.

The SQLite database is a lookup table for a web resource where users can query:
  - By molecule (SMILES / compound name) → see associated diseases / sample types
  - By disease/label → ranked list of biomarker compounds with specificity scores

Usage
-----
    # Full run (all steps, all variables)
    PYTHONPATH=. python run_pipeline.py

    # Skip graph building if graphs already exist
    PYTHONPATH=. python run_pipeline.py --skip-graphs

    # Skip training if models already exist
    PYTHONPATH=. python run_pipeline.py --skip-train

    # Export only (graphs + models already done)
    PYTHONPATH=. python run_pipeline.py --skip-graphs --skip-train

    # Specific variables only
    PYTHONPATH=. python run_pipeline.py --variables DOIDCommonName BiologicalSex

    # Use GPU, parallel folds, custom output
    PYTHONPATH=. python run_pipeline.py --device cuda --parallel-folds 5 --db-path data/predictions/exposure.db
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

ALL_VARIABLES = [
    "SampleType",
    "DOIDCommonName",
    "UBERONBodyPartName",
    "HealthStatus",
    "Country",
    "BiologicalSex",
]

GRAPH_DIR   = "data/cache"
MODELS_DIR  = "data/models"
PARQUET_DIR = "data/cache"
DB_PATH     = "data/predictions/exposure_predictions.db"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run(cmd: list[str], step_label: str) -> None:
    """Run a subprocess command, stream output, and raise on failure."""
    print(f"\n{'─'*60}")
    print(f"  {step_label}")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'─'*60}", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run(cmd, env={**__import__("os").environ, "PYTHONPATH": "."})
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        print(f"\n  [ERROR] {step_label} failed (exit {result.returncode})", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"  [OK] {step_label} done in {elapsed:.1f}s", flush=True)


def _graph_exists(variable: str) -> bool:
    return (Path(GRAPH_DIR) / f"{variable}_graph.pt").exists()


def _model_exists(variable: str) -> bool:
    return (Path(MODELS_DIR) / f"{variable}_linkpred_kfold.pt").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline steps
# ─────────────────────────────────────────────────────────────────────────────

def step_build_graphs(variables: list[str], args: argparse.Namespace) -> None:
    print(f"\n{'='*60}")
    print(f"  STEP 1 — Build graphs  ({len(variables)} variables)")
    print(f"{'='*60}")

    for var in variables:
        if _graph_exists(var) and not args.force_graphs:
            print(f"  [SKIP] {var} — graph already exists (use --force-graphs to rebuild)")
            continue
        _run(
            [
                sys.executable, "src/data/graph_builder.py",
                "--variable",      var,
                "--parquet-dir",   PARQUET_DIR,
                "--out-dir",       GRAPH_DIR,
                "--min-obs",       str(args.min_obs),
                "--tanimoto-k",    str(args.tanimoto_k),
                "--tanimoto-threshold", str(args.tanimoto_threshold),
            ],
            f"Build graph: {var}",
        )


def step_train(variables: list[str], args: argparse.Namespace) -> None:
    print(f"\n{'='*60}")
    print(f"  STEP 2 — Train models  ({len(variables)} variables)")
    print(f"{'='*60}")

    for var in variables:
        if _model_exists(var) and not args.force_train:
            print(f"  [SKIP] {var} — model already exists (use --force-train to retrain)")
            continue
        if not _graph_exists(var):
            print(f"  [SKIP] {var} — graph missing, run step 1 first", file=sys.stderr)
            continue
        _run(
            [
                sys.executable, "src/train/link_prediction_kfold.py",
                "--variable",               var,
                "--graph-dir",              GRAPH_DIR,
                "--save-dir",               MODELS_DIR,
                "--n-folds",                str(args.n_folds),
                "--epochs-per-fold",        str(args.epochs_per_fold),
                "--lr",                     str(args.lr),
                "--weight-decay",           str(args.weight_decay),
                "--neg-ratio",              str(args.neg_ratio),
                "--early-stopping-patience", str(args.early_stopping_patience),
                "--num-threads",            str(args.num_threads),
                "--parallel-folds",         str(args.parallel_folds),
                "--device",                 args.device,
            ],
            f"Train: {var}",
        )


def step_export_db(variables: list[str], args: argparse.Namespace) -> None:
    print(f"\n{'='*60}")
    print(f"  STEP 3 — Export predictions to SQLite")
    print(f"  DB: {args.db_path}")
    print(f"{'='*60}")

    missing = [v for v in variables if not _model_exists(v)]
    if missing:
        print(f"  [WARN] Models missing for: {missing} — they will be skipped in export")

    _run(
        [
            sys.executable, "src/inference/export_db.py",
            "--db-path",    args.db_path,
            "--graph-dir",  GRAPH_DIR,
            "--models-dir", MODELS_DIR,
            "--min-count",  str(args.min_count),
            "--device",     args.device,
        ] + (["--variables"] + variables if variables != ALL_VARIABLES else []),
        "Export all predictions to SQLite",
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build graphs → train models → export predictions to SQLite",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Step control
    parser.add_argument("--skip-graphs",  action="store_true", help="Skip graph building step")
    parser.add_argument("--skip-train",   action="store_true", help="Skip model training step")
    parser.add_argument("--skip-export",  action="store_true", help="Skip SQLite export step")
    parser.add_argument("--force-graphs", action="store_true", help="Rebuild graphs even if they exist")
    parser.add_argument("--force-train",  action="store_true", help="Retrain even if model exists")

    # Variable selection
    parser.add_argument("--variables", type=str, nargs="+", default=None,
                        help=f"Variables to run (default: all {len(ALL_VARIABLES)})")

    # Graph params
    parser.add_argument("--min-obs",              type=int,   default=10)
    parser.add_argument("--tanimoto-k",           type=int,   default=5,
                        help="Tanimoto KNN neighbours per compound (lower = less smoothing)")
    parser.add_argument("--tanimoto-threshold",   type=float, default=0.7)

    # Training params
    parser.add_argument("--n-folds",                  type=int,   default=5)
    parser.add_argument("--epochs-per-fold",          type=int,   default=50)
    parser.add_argument("--lr",                       type=float, default=1e-3)
    parser.add_argument("--weight-decay",             type=float, default=1e-4)
    parser.add_argument("--neg-ratio",                type=float, default=3.0,
                        help="Negative samples per positive (higher = more discriminative)")
    parser.add_argument("--early-stopping-patience",  type=int,   default=10)
    parser.add_argument("--num-threads",              type=int,   default=48)
    parser.add_argument("--parallel-folds",           type=int,   default=1)
    parser.add_argument("--device",                   type=str,   default="cpu")

    # Export params
    parser.add_argument("--db-path",    type=str, default=DB_PATH)
    parser.add_argument("--min-count",  type=int, default=10,
                        help="Min sample count to include a prediction in the DB")

    args = parser.parse_args()
    variables = args.variables or ALL_VARIABLES

    wall = time.perf_counter()
    print(f"\n{'='*60}")
    print(f"  Exposure Prediction Pipeline")
    print(f"  Variables : {variables}")
    print(f"  Device    : {args.device}")
    print(f"  DB output : {args.db_path}")
    print(f"{'='*60}")

    if not args.skip_graphs:
        step_build_graphs(variables, args)

    if not args.skip_train:
        step_train(variables, args)

    if not args.skip_export:
        step_export_db(variables, args)

    total = time.perf_counter() - wall
    print(f"\n{'='*60}")
    print(f"  Pipeline complete  |  total time: {total:.1f}s")
    print(f"  Lookup DB → {args.db_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
