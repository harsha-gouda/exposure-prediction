"""
Load per-variable edges from locally cached parquet files (produced by export_edges.py).

These functions do NOT touch the SQLite database — they read the pre-exported parquet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

MISSING_VALUE = "missing value"


def load_variable_edges(
    variable: str,
    parquet_dir: str = "data/cache",
    min_obs: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load compound–metadata edges for a single redu_table variable.

    Returns
    -------
    edges_df : DataFrame
        Columns: compound_id, label, obs_count
        One row per (compound, label_value) pair with aggregated observation count.
    compounds_df : DataFrame
        Columns: compound_id, Smiles, fp_morgan (bytes), fp_morgan_popcnt, Compound_Name
        One row per unique compound (filtered to those present in edges_df).
    """
    cache = Path(parquet_dir)
    edges_path = cache / "edges_all_variables.parquet"
    compounds_path = cache / "compounds.parquet"

    if not edges_path.exists():
        raise FileNotFoundError(
            f"Edges parquet not found at {edges_path}. "
            "Run src/data/export_edges.py first."
        )
    if not compounds_path.exists():
        raise FileNotFoundError(
            f"Compounds parquet not found at {compounds_path}. "
            "Run src/data/export_edges.py first."
        )

    # Parquet is long format: (compound_id, variable, label_value, obs_count)
    edges_raw = pd.read_parquet(edges_path)
    edges_raw = edges_raw[edges_raw["variable"] == variable].copy()
    edges_raw = edges_raw.rename(columns={"label_value": "label"})
    edges_df = edges_raw[["compound_id", "label", "obs_count"]].copy()

    # Filter compounds with total observations >= min_obs for this variable
    totals = edges_df.groupby("compound_id")["obs_count"].sum()
    valid_compounds = totals[totals >= min_obs].index
    edges_df = edges_df[edges_df["compound_id"].isin(valid_compounds)].copy()
    edges_df = edges_df.reset_index(drop=True)

    # Load compound metadata, filter to relevant compounds
    compounds_df = pd.read_parquet(compounds_path)
    compounds_df = compounds_df[compounds_df["compound_id"].isin(valid_compounds)].copy()
    compounds_df = compounds_df.drop_duplicates(subset=["compound_id"]).reset_index(drop=True)

    print(f"[{variable}] Compounds: {len(compounds_df):,} | Edges: {len(edges_df):,} | Labels: {edges_df['label'].nunique()}")
    return edges_df, compounds_df
