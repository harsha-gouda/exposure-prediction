"""
ONE-TIME export: stream masst_table sequentially, merge with pre-loaded redu/library
lookups in pandas, and write aggregated edges to local parquet files.

Strategy: one sequential pass over masst_table (avoids random B-tree lookups).
With 234 GB RAM available, lookup tables fit entirely in memory.

Usage:
    python src/data/export_edges.py
    python src/data/export_edges.py --dry-run    # process first 2 chunks, print ETA, exit
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = (
    "/home/yasin/projects/masst_records/workflows/"
    "masst_records_make_database/database/masst_records.sqlite"
)

REDU_COLS = [
    "SampleType",
    "NCBITaxonomy",
    "DOIDCommonName",
    "UBERONBodyPartName",
    "HealthStatus",
    "Country",
    "BiologicalSex",
    "AgeInYears",
]

COSINE_THRESHOLD = 0.7
MIN_TOTAL_OBS = 10
CHUNK_SIZE = 5_000_000   # rows per masst_table chunk — tunable


def _fmt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def export_edges(
    db_path: str,
    out_dir: str,
    cosine_threshold: float = COSINE_THRESHOLD,
    min_obs: int = MIN_TOTAL_OBS,
    chunk_size: int = CHUNK_SIZE,
    dry_run: bool = False,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    uri = f"file:///{Path(db_path).resolve()}?mode=ro"
    print(f"Connecting to SQLite (readonly): {uri}")
    conn = sqlite3.connect(uri, uri=True)

    # ------------------------------------------------------------------
    # Step 1: Load small lookup tables entirely into RAM
    # ------------------------------------------------------------------
    print("\n[1/4] Loading redu_table into RAM...")
    t0 = time.perf_counter()
    redu_df = pd.read_sql(
        f"SELECT mri_id_int, {', '.join(REDU_COLS)} FROM redu_table",
        conn,
    )
    # Replace 'missing value' with NaN so we can drop them cleanly later
    redu_df.replace("missing value", np.nan, inplace=True)

    # Compute n_samples per (variable, label_value) — used later for prevalence-based OR
    # This is the ground truth sample count per category, independent of MASST hits
    label_sample_counts = []
    for col in REDU_COLS:
        counts = redu_df[col].value_counts().reset_index()
        counts.columns = ["label_value", "n_samples"]
        counts["variable"] = col
        label_sample_counts.append(counts)
    label_counts_df = pd.concat(label_sample_counts, ignore_index=True)

    redu_df.set_index("mri_id_int", inplace=True)
    print(f"  {len(redu_df):,} rows  ({_fmt(time.perf_counter() - t0)})")

    print("\n[2/4] Loading valid compound IDs from library_table...")
    t0 = time.perf_counter()
    lib_df = pd.read_sql(
        """
        SELECT representative_spectrum_int AS compound_id
        FROM library_table
        WHERE Smiles IS NOT NULL AND Smiles <> ''
          AND fp_morgan IS NOT NULL
        GROUP BY representative_spectrum_int
        """,
        conn,
    )
    valid_compound_ids = set(lib_df["compound_id"].tolist())
    print(f"  {len(valid_compound_ids):,} valid compounds  ({_fmt(time.perf_counter() - t0)})")

    # ------------------------------------------------------------------
    # Step 2: Stream masst_table in chunks — sequential scan, no B-tree
    # ------------------------------------------------------------------
    print(f"\n[3/4] Streaming masst_table (cosine >= {cosine_threshold}, chunk={chunk_size:,})...")
    print("      One sequential pass — no random lookups.\n")

    masst_query = """
    SELECT spectrum_id_int, mri_id_int, cosine
    FROM masst_table
    WHERE cosine >= ?
    """

    agg_chunks: list[pd.DataFrame] = []
    total_rows_read = 0
    total_rows_kept = 0
    chunk_times: list[float] = []
    stream_start = time.perf_counter()

    for chunk_idx, chunk in enumerate(
        pd.read_sql(masst_query, conn, params=(cosine_threshold,), chunksize=chunk_size)
    ):
        t0 = time.perf_counter()
        total_rows_read += len(chunk)

        # Filter to compounds that have SMILES + fp_morgan
        chunk = chunk[chunk["spectrum_id_int"].isin(valid_compound_ids)]

        # Merge with redu_table on mri_id_int (inner join — drops unmatched)
        merged = chunk.merge(
            redu_df,
            left_on="mri_id_int",
            right_index=True,
            how="inner",
        )
        total_rows_kept += len(merged)

        # Collect distinct (compound, mri_id_int, variable, label_value) tuples.
        # Counting distinct mri_id_int later gives true sample prevalence,
        # correcting for unequal category sizes (e.g. animal >> food).
        for col in REDU_COLS:
            sub = merged[["spectrum_id_int", "mri_id_int", col]].dropna(subset=[col])
            if sub.empty:
                continue
            # Drop duplicate (compound, sample) hits within this chunk
            sub = sub.drop_duplicates(subset=["spectrum_id_int", "mri_id_int"])
            sub = sub.rename(columns={"spectrum_id_int": "compound_id", col: "label_value"})
            sub["variable"] = col
            agg_chunks.append(sub[["compound_id", "mri_id_int", "variable", "label_value"]])

        elapsed = time.perf_counter() - t0
        chunk_times.append(elapsed)
        avg = sum(chunk_times) / len(chunk_times)

        # Print progress every chunk
        rows_per_sec = chunk_size / avg
        print(
            f"  Chunk {chunk_idx+1:>4}  |  "
            f"read so far: {total_rows_read/1e6:>7.1f}M rows  |  "
            f"kept: {total_rows_kept/1e6:>6.1f}M  |  "
            f"chunk: {_fmt(elapsed)}  |  "
            f"speed: {rows_per_sec/1e6:.1f}M rows/s"
        )

        # After first chunk: estimate ETA from known total row count (no extra COUNT query)
        if chunk_idx == 0:
            # Total masst_table rows: ~1.2B (from prior inspection)
            # Use sqlite page_count × page_size to get approximate DB size instead of COUNT(*)
            masst_total_approx = 1_204_350_873  # known from earlier inspection
            n_chunks_total = -(-masst_total_approx // chunk_size)
            eta = avg * n_chunks_total
            print(f"\n  *** masst_table ~{masst_total_approx/1e9:.1f}B rows total "
                  f"→ ~{n_chunks_total} chunks at current speed "
                  f"→ ETA {_fmt(eta)} ***\n")

        if dry_run and chunk_idx >= 1:
            print("\n[dry-run] Stopping after 2 chunks. Check the ETA above.")
            break

    stream_elapsed = time.perf_counter() - stream_start
    print(f"\n  Streaming done in {_fmt(stream_elapsed)}")
    print(f"  Total masst rows read: {total_rows_read:,}  |  kept after filters: {total_rows_kept:,}")

    # ------------------------------------------------------------------
    # Step 3: Consolidate aggregated chunks
    # ------------------------------------------------------------------
    print("\n[4/4] Consolidating and saving...")
    t0 = time.perf_counter()
    df_all = pd.concat(agg_chunks, ignore_index=True)

    # Global deduplication: a (compound, sample) pair may span multiple chunks
    df_all = df_all.drop_duplicates(subset=["compound_id", "mri_id_int", "variable", "label_value"])

    # Count distinct samples per (compound, variable, label_value)
    # obs_count = number of unique samples in which this compound is detected for this label
    df_all = (
        df_all.groupby(["compound_id", "variable", "label_value"], as_index=False)
        .agg(obs_count=("mri_id_int", "count"))
    )
    print(f"  Raw edges: {len(df_all):,} rows  ({_fmt(time.perf_counter() - t0)})")

    # Filter compounds with total distinct-sample obs >= min_obs
    totals = df_all.groupby("compound_id")["obs_count"].sum()
    valid = totals[totals >= min_obs].index
    df_all = df_all[df_all["compound_id"].isin(valid)].copy()
    print(f"  After min_obs={min_obs}: {len(df_all):,} rows, {df_all['compound_id'].nunique():,} compounds")

    # Pivot to wide format: one column per REDU_COL (makes db_loader simpler)
    # Shape: (compound_id × label_value per variable) with obs_count
    # Save as-is (long format) — db_loader filters by variable name
    edges_path = out / "edges_all_variables.parquet"
    df_all.to_parquet(edges_path, index=False)
    print(f"  Saved edges → {edges_path}  ({edges_path.stat().st_size / 1e9:.2f} GB)")

    # Save label sample counts (n_samples per variable × label_value)
    # Used by graph_builder.py for prevalence-normalised odds ratio
    label_counts_path = out / "label_sample_counts.parquet"
    label_counts_df.to_parquet(label_counts_path, index=False)
    print(f"  Saved label counts → {label_counts_path}")

    # Export compound metadata
    print("  Exporting compound fingerprints...")
    t0 = time.perf_counter()
    valid_set = set(df_all["compound_id"].unique())
    compounds_df = pd.read_sql(
        """
        SELECT representative_spectrum_int AS compound_id,
               Smiles, fp_morgan, fp_morgan_popcnt, Compound_Name, InChIKey_smiles
        FROM library_table
        WHERE Smiles IS NOT NULL AND Smiles <> ''
          AND fp_morgan IS NOT NULL
        GROUP BY representative_spectrum_int
        """,
        conn,
    )
    compounds_df = compounds_df[compounds_df["compound_id"].isin(valid_set)].reset_index(drop=True)
    compounds_path = out / "compounds.parquet"
    compounds_df.to_parquet(compounds_path, index=False)
    print(f"  Saved compounds → {compounds_path}  ({compounds_path.stat().st_size / 1e6:.1f} MB)  ({_fmt(time.perf_counter() - t0)})")

    conn.close()

    # Summary
    print(f"\n{'='*60}")
    print(f"Export complete in {_fmt(time.perf_counter() - stream_start + (time.perf_counter() - t0))}")
    print(f"  Compounds:  {len(compounds_df):,}")
    print(f"  Edge rows:  {len(df_all):,}")
    for var in REDU_COLS:
        n = df_all[df_all["variable"] == var]["label_value"].nunique()
        print(f"    {var}: {n} unique label values")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default=DB_PATH)
    parser.add_argument("--out-dir", type=str, default="data/cache")
    parser.add_argument("--cosine-threshold", type=float, default=COSINE_THRESHOLD)
    parser.add_argument("--min-obs", type=int, default=MIN_TOTAL_OBS)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="Rows per masst_table chunk (default 5M)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process first 2 chunks only, print ETA, then exit")
    args = parser.parse_args()
    export_edges(args.db, args.out_dir, args.cosine_threshold, args.min_obs, args.chunk_size, args.dry_run)
