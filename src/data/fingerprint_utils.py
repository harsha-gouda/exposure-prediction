"""
Utilities for decoding RDKit Morgan fingerprint BLOBs and computing Tanimoto KNN edges.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import Tensor


def blob_to_fp_array(blob: bytes, n_bits: int = 2048) -> np.ndarray:
    """
    Decode an RDKit binary Morgan fingerprint BLOB to a float32 numpy array.

    RDKit stores ExplicitBitVect objects via DataStructs.BitVectToBinaryText(),
    which produces a compact byte string. We decode it here without requiring
    RDKit at graph-building time by reading the raw bit representation.

    Parameters
    ----------
    blob : bytes
        Raw bytes from the fp_morgan column in library_table.
    n_bits : int
        Length of the fingerprint bit vector (default 2048).

    Returns
    -------
    np.ndarray of shape (n_bits,), dtype float32
    """
    # The fp_morgan BLOB is exactly n_bits/8 bytes of packed bits (no header).
    # Length confirmed: 256 bytes = 2048 bits for the default Morgan fingerprint.
    raw = bytes(blob)
    packed = np.frombuffer(raw, dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little")
    arr = bits[:n_bits].astype(np.float32)
    return arr


def build_fp_matrix(compounds_df, n_bits: int = 2048) -> np.ndarray:
    """
    Convert all fp_morgan BLOBs in compounds_df to a float32 matrix.

    Returns
    -------
    np.ndarray of shape (N_compounds, n_bits), dtype float32
    """
    fps = []
    for blob in compounds_df["fp_morgan"]:
        fps.append(blob_to_fp_array(blob, n_bits))
    return np.stack(fps, axis=0)


def tanimoto_similarity_chunk(fp_a: np.ndarray, fp_b: np.ndarray) -> np.ndarray:
    """
    Compute Tanimoto similarity between rows of fp_a and fp_b.

    Tanimoto(A, B) = |A & B| / |A | B| = dot(A,B) / (|A| + |B| - dot(A,B))

    For binary fingerprints stored as float32 {0,1}:
      dot(A,B) = intersection popcount
      |A| + |B| - dot(A,B) = union popcount

    Parameters
    ----------
    fp_a : (M, D) float32
    fp_b : (N, D) float32

    Returns
    -------
    (M, N) float32 Tanimoto matrix
    """
    intersection = fp_a @ fp_b.T                             # (M, N)
    pop_a = fp_a.sum(axis=1, keepdims=True)                  # (M, 1)
    pop_b = fp_b.sum(axis=1, keepdims=True).T                # (1, N)
    union = pop_a + pop_b - intersection
    tanimoto = np.where(union > 0, intersection / union, 0.0)
    return tanimoto.astype(np.float32)


def compute_tanimoto_knn_edges(
    fp_matrix: np.ndarray,
    k: int = 10,
    threshold: float = 0.7,
    chunk_size: int = 512,
) -> Tuple[Tensor, Tensor]:
    """
    Compute approximate K-nearest-neighbor Tanimoto edges for compound-compound graph.

    Processes in chunks to avoid OOM with large compound sets.

    Parameters
    ----------
    fp_matrix : (N, D) float32 Morgan fingerprint matrix
    k : int
        Maximum neighbours per compound
    threshold : float
        Minimum Tanimoto similarity to include as an edge
    chunk_size : int
        Number of rows to process per chunk

    Returns
    -------
    edge_index : LongTensor [2, E]   (src, dst) compound indices
    edge_attr  : FloatTensor [E, 1]  Tanimoto scores
    """
    N = fp_matrix.shape[0]
    src_list = []
    dst_list = []
    score_list = []

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk = fp_matrix[start:end]                     # (chunk, D)
        sim = tanimoto_similarity_chunk(chunk, fp_matrix) # (chunk, N)

        # Zero out self-similarity
        for i in range(end - start):
            sim[i, start + i] = 0.0

        # For each row keep top-k above threshold
        top_k_idx = np.argpartition(sim, -k, axis=1)[:, -k:]
        for i in range(end - start):
            global_i = start + i
            for j in top_k_idx[i]:
                score = sim[i, j]
                if score >= threshold:
                    src_list.append(global_i)
                    dst_list.append(int(j))
                    score_list.append(float(score))

        if (start // chunk_size) % 10 == 0:
            print(f"  Tanimoto KNN: processed {end}/{N} compounds...")

    if not src_list:
        # Return empty tensors if no edges
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 1), dtype=torch.float32)
        return edge_index, edge_attr

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(score_list, dtype=torch.float32).unsqueeze(1)
    return edge_index, edge_attr
