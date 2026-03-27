"""
K-Fold Cross Validation training for compound–metadata link prediction.

One model is trained per redu_table variable (e.g. SampleType, NCBITaxonomy).

Usage:
    python src/train/link_prediction_kfold.py --variable SampleType
    python src/train/link_prediction_kfold.py --variable NCBITaxonomy --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from sklearn.model_selection import KFold
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.transforms import RandomLinkSplit

from src.models.configs import ModelConfig
from src.models.hetero_gat import HeteroLinkPredModel

SUPERVISED_EDGE_TYPE = ("compound", "specific_to", "metadata_value")


# -------------------------
# Progress tracker
# -------------------------

def _step(label: str, step: int, total: int) -> float:
    print(f"\n[{step}/{total}] {label}...")
    return time.perf_counter()


def _done(t0: float) -> None:
    print(f"      done  ({time.perf_counter() - t0:.1f}s)")


# -------------------------
# Helpers
# -------------------------

def to_device(data: HeteroData, device: torch.device) -> HeteroData:
    return data.to(device)


def attach_split_labels(
    split_data: Tuple[HeteroData, HeteroData, HeteroData],
    edge_types: List[Tuple[str, str, str]],
) -> Tuple[HeteroData, HeteroData, HeteroData]:
    train_data, val_data, test_data = split_data

    def _extract(data: HeteroData, split_name: str):
        for et in edge_types:
            edge_label: Tensor = data[et].edge_label
            edge_label_index: Tensor = data[et].edge_label_index
            pos_mask = edge_label == 1
            neg_mask = edge_label == 0
            data[et][f"{split_name}_edge_label_index_pos"] = edge_label_index[:, pos_mask]
            data[et][f"{split_name}_edge_label_index_neg"] = edge_label_index[:, neg_mask]
            # Carry through soft labels for positive edges when available.
            # RandomLinkSplit places positives first in edge_label_index in the
            # same order as the original edge_index, so soft_label aligns directly.
            if hasattr(data[et], "soft_label"):
                data[et][f"{split_name}_soft_labels_pos"] = data[et].soft_label

    _extract(train_data, "train")
    _extract(val_data, "val")
    _extract(test_data, "test")
    return train_data, val_data, test_data


@torch.no_grad()
def evaluate(
    model: HeteroLinkPredModel,
    data: HeteroData,
    split: str,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    edge_attr_dict = {}
    for edge_type in data.edge_types:
        if hasattr(data[edge_type], "edge_attr") and data[edge_type].edge_attr is not None:
            edge_attr_dict[edge_type] = data[edge_type].edge_attr.to(device)

    x_dict = model.init_node_features(data, device)
    z_dict = model(x_dict, {et: data[et].edge_index.to(device) for et in data.edge_types}, edge_attr_dict)

    losses, aucs = [], []
    for edge_type in model.supervised_edge_types:
        pos_idx = data[edge_type][f"{split}_edge_label_index_pos"].to(device)
        neg_idx = data[edge_type][f"{split}_edge_label_index_neg"].to(device)

        pos_scores = model.predict_edge_scores(z_dict, edge_type, pos_idx)
        neg_scores = model.predict_edge_scores(z_dict, edge_type, neg_idx)

        y_pred = torch.cat([pos_scores, neg_scores])

        # Loss uses soft OR-based labels when available; falls back to binary
        pos_soft_key = f"{split}_soft_labels_pos"
        if hasattr(data[edge_type], pos_soft_key):
            y_pos_soft = getattr(data[edge_type], pos_soft_key).to(device)
        else:
            y_pos_soft = torch.ones_like(pos_scores)
        y_true_loss = torch.cat([y_pos_soft, torch.zeros_like(neg_scores)])

        # AUC uses binary labels: real edge=1, synthetic negative=0
        y_true_binary = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])

        loss = F.binary_cross_entropy_with_logits(y_pred, y_true_loss)
        losses.append(loss.item())

        try:
            auc = float(roc_auc_score(y_true_binary.cpu().numpy(), y_pred.detach().cpu().numpy()))
            aucs.append(auc)
        except Exception:
            pass

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "auc": float(np.mean(aucs)) if aucs else float("nan"),
    }


# -------------------------
# Single-fold worker (module-level so it is picklable for multiprocessing)
# -------------------------

def _train_one_fold(args: dict) -> dict:
    """Train one fold. Runs in its own process when parallel_folds > 1."""
    import torch
    import torch.nn.functional as F
    from torch_geometric.transforms import RandomLinkSplit

    torch.set_num_threads(args["num_threads"])

    fold_idx              = args["fold_idx"]
    train_idx             = args["train_idx"]
    val_idx               = args["val_idx"]
    full_data             = args["full_data"]
    target_edge_type      = args["target_edge_type"]
    neg_ratio             = args["neg_ratio"]
    cfg                   = args["cfg"]
    device_str            = args["device"]
    epochs_per_fold       = args["epochs_per_fold"]
    lr                    = args["lr"]
    weight_decay          = args["weight_decay"]
    pretrained_path       = args["pretrained_encoder_path"]
    n_folds               = args["n_folds"]
    early_stopping_patience = args["early_stopping_patience"]

    device_t = torch.device(device_str)
    fold_wall = time.perf_counter()
    print(f"\n  [Fold {fold_idx+1}/{n_folds}] start  |  train: {len(train_idx):,}  val: {len(val_idx):,}", flush=True)

    target_edges = full_data[target_edge_type].edge_index.t()

    # Extract per-fold soft labels before cloning (same row order as target_edges)
    # Falls back to binary 1.0 when graph was built without soft_label (old graphs)
    if hasattr(full_data[target_edge_type], "soft_label"):
        soft_label_train = full_data[target_edge_type].soft_label[train_idx].clone()
        soft_label_val   = full_data[target_edge_type].soft_label[val_idx].clone()
    else:
        soft_label_train = torch.ones(len(train_idx), dtype=torch.float32)
        soft_label_val   = torch.ones(len(val_idx),   dtype=torch.float32)

    fold_data = full_data.clone()
    fold_data[target_edge_type].edge_index = target_edges[train_idx].t()
    if hasattr(full_data[target_edge_type], "edge_attr") and full_data[target_edge_type].edge_attr is not None:
        fold_data[target_edge_type].edge_attr = full_data[target_edge_type].edge_attr[train_idx]

    val_only = full_data.clone()
    val_only[target_edge_type].edge_index = target_edges[val_idx].t()
    if hasattr(full_data[target_edge_type], "edge_attr") and full_data[target_edge_type].edge_attr is not None:
        val_only[target_edge_type].edge_attr = full_data[target_edge_type].edge_attr[val_idx]

    rev_et = (target_edge_type[2], f"rev_{target_edge_type[1]}", target_edge_type[0])
    transform = RandomLinkSplit(
        num_val=0.0, num_test=0.0, is_undirected=False,
        add_negative_train_samples=True,
        edge_types=[target_edge_type], rev_edge_types=[rev_et],
        neg_sampling_ratio=neg_ratio,
    )
    fold_data_neg, _, _ = transform(fold_data)
    val_data_neg,  _, _ = transform(val_only)

    # Attach soft labels after transform so attach_split_labels can thread them through.
    # RandomLinkSplit places positives first in edge_label_index in original order,
    # so soft_label_train/val align with the positive slice directly.
    fold_data_neg[target_edge_type].soft_label = soft_label_train
    val_data_neg[target_edge_type].soft_label  = soft_label_val

    fold_data_neg, _, _ = attach_split_labels((fold_data_neg, fold_data_neg, fold_data_neg), [target_edge_type])
    val_data_neg,  _, _ = attach_split_labels((val_data_neg,  val_data_neg,  val_data_neg),  [target_edge_type])

    model = HeteroLinkPredModel(
        fold_data_neg.metadata(), cfg,
        supervised_edge_types=[target_edge_type],
        data=fold_data_neg,
    ).to(device_t)

    if pretrained_path and os.path.exists(pretrained_path):
        ckpt = torch.load(pretrained_path, map_location=device_t, weights_only=False)
        encoder_state = {k[8:]: v for k, v in ckpt["encoder_state"].items() if k.startswith("encoder.")}
        model.encoder.load_state_dict(encoder_state, strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_auc = -math.inf
    best_state = None
    patience_counter = 0
    epoch_metrics: list[dict] = []

    for epoch in range(1, epochs_per_fold + 1):
        model.train()
        optimizer.zero_grad()
        edge_attr_dict = {
            et: fold_data_neg[et].edge_attr.to(device_t)
            for et in fold_data_neg.edge_types
            if hasattr(fold_data_neg[et], "edge_attr") and fold_data_neg[et].edge_attr is not None
        }
        x_dict = model.init_node_features(fold_data_neg, device_t)
        z_dict = model(x_dict, {et: fold_data_neg[et].edge_index.to(device_t) for et in fold_data_neg.edge_types}, edge_attr_dict)
        pos_idx = fold_data_neg[target_edge_type]["train_edge_label_index_pos"].to(device_t)
        neg_idx = fold_data_neg[target_edge_type]["train_edge_label_index_neg"].to(device_t)
        pos_scores = model.predict_edge_scores(z_dict, target_edge_type, pos_idx)
        neg_scores = model.predict_edge_scores(z_dict, target_edge_type, neg_idx)
        y_pred = torch.cat([pos_scores, neg_scores])
        # Use soft OR labels for positive edges; hard 0 for synthetic negatives
        pos_soft = fold_data_neg[target_edge_type]["train_soft_labels_pos"].to(device_t)
        y_true = torch.cat([pos_soft, torch.zeros_like(neg_scores)])
        loss = F.binary_cross_entropy_with_logits(y_pred, y_true)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate(model, val_data_neg, "val", device_t)
        epoch_metrics.append({
            "epoch": epoch,
            "train_loss": round(loss.item(), 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_auc": round(val_metrics["auc"], 6),
        })

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.perf_counter() - fold_wall
            eta = elapsed / epoch * (epochs_per_fold - epoch)
            print(
                f"  [Fold {fold_idx+1}] Epoch {epoch:03d}/{epochs_per_fold} | "
                f"train_loss {loss.item():.4f} | val_auc {val_metrics['auc']:.4f} | "
                f"elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                flush=True,
            )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                print(
                    f"  [Fold {fold_idx+1}] Early stopping at epoch {epoch}/{epochs_per_fold} "
                    f"(val AUC did not improve for {early_stopping_patience} consecutive epochs)",
                    flush=True,
                )
                break

    fold_elapsed = time.perf_counter() - fold_wall
    print(f"  [Fold {fold_idx+1}] done in {fold_elapsed:.1f}s  |  best val AUC: {best_val_auc:.4f}", flush=True)
    return {"fold_idx": fold_idx, "best_val_auc": best_val_auc, "best_state": best_state, "epoch_metrics": epoch_metrics}


# -------------------------
# K-Fold Training
# -------------------------

def train_kfold(
    variable: str,
    graph_path: str,
    n_folds: int = 5,
    epochs_per_fold: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    negative_sampling_ratio: float = 1.0,
    device: str = "cpu",
    embedding_dim: int = 256,
    hidden_dim: int = 256,
    num_layers: int = 3,
    num_heads: int = 8,
    dropout: float = 0.1,
    save_dir: str = "data/models",
    pretrained_encoder_path: str = None,
    num_threads: int = 0,
    parallel_folds: int = 1,
    early_stopping_patience: int = 10,
) -> None:
    # Set intra-op thread count (0 = use PyTorch default = all logical cores)
    _threads = num_threads if num_threads > 0 else os.cpu_count() or 1
    torch.set_num_threads(_threads)

    wall = time.perf_counter()
    TOTAL_STEPS = n_folds + 2  # load + n_folds + save
    print(f"\n{'='*60}")
    print(f"  link_prediction_kfold  |  variable: {variable}")
    print(f"  folds: {n_folds}  |  epochs/fold: {epochs_per_fold}  |  device: {device}")
    print(f"  threads/process: {_threads}  |  parallel folds: {parallel_folds}")
    print(f"  early stopping patience: {early_stopping_patience} epochs (0 = disabled)")
    print(f"{'='*60}")

    device_t = torch.device(device)

    t0 = _step("Loading graph", 1, TOTAL_STEPS)
    full_data: HeteroData = torch.load(graph_path, map_location="cpu", weights_only=False)
    N_compounds = full_data["compound"].num_nodes
    N_labels = full_data["metadata_value"].num_nodes
    N_edges = full_data[SUPERVISED_EDGE_TYPE].edge_index.shape[1]
    print(f"      compound nodes   : {N_compounds:,}")
    print(f"      metadata nodes   : {N_labels}")
    print(f"      supervised edges : {N_edges:,}")
    _done(t0)

    target_edge_type = SUPERVISED_EDGE_TYPE
    target_edges = full_data[target_edge_type].edge_index.t()  # [E, 2]

    cfg = ModelConfig(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    )

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_args = [
        {
            "fold_idx": fold_idx,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "full_data": full_data,
            "target_edge_type": target_edge_type,
            "neg_ratio": negative_sampling_ratio,
            "cfg": cfg,
            "device": device,
            "epochs_per_fold": epochs_per_fold,
            "lr": lr,
            "weight_decay": weight_decay,
            "pretrained_encoder_path": pretrained_encoder_path,
            "n_folds": n_folds,
            "num_threads": max(1, _threads // max(1, parallel_folds)),
            "early_stopping_patience": early_stopping_patience,
        }
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(target_edges))
    ]

    all_fold_metrics = []
    best_fold_auc = -math.inf
    best_fold_state = None
    best_fold_idx = -1

    fold_epoch_metrics: list[dict] = []  # epoch curves per fold

    if parallel_folds > 1:
        print(f"\n  Running {n_folds} folds in parallel (max {parallel_folds} at a time)...")
        with ProcessPoolExecutor(max_workers=parallel_folds) as pool:
            futures = {pool.submit(_train_one_fold, fa): fa["fold_idx"] for fa in fold_args}
            for fut in as_completed(futures):
                result = fut.result()
                all_fold_metrics.append({"fold_idx": result["fold_idx"], "best_val_auc": result["best_val_auc"]})
                fold_epoch_metrics.append({"fold_idx": result["fold_idx"], "epochs": result["epoch_metrics"]})
                if result["best_val_auc"] > best_fold_auc:
                    best_fold_auc = result["best_val_auc"]
                    best_fold_state = result["best_state"]
                    best_fold_idx = result["fold_idx"]
    else:
        for fa in fold_args:
            result = _train_one_fold(fa)
            all_fold_metrics.append({"fold_idx": result["fold_idx"], "best_val_auc": result["best_val_auc"]})
            fold_epoch_metrics.append({"fold_idx": result["fold_idx"], "epochs": result["epoch_metrics"]})
            if result["best_val_auc"] > best_fold_auc:
                best_fold_auc = result["best_val_auc"]
                best_fold_state = result["best_state"]
                best_fold_idx = result["fold_idx"]

    # Save best model
    t0 = _step("Saving best model", TOTAL_STEPS, TOTAL_STEPS)
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / f"{variable}_linkpred_kfold.pt"

    if best_fold_state is not None:
        torch.save(
            {
                "model_state": best_fold_state,
                "config": cfg.__dict__,
                "variable": variable,
                "target_edge_type": target_edge_type,
                "graph_path": graph_path,
                "best_fold_idx": best_fold_idx,
                "best_fold_auc": best_fold_auc,
                "all_fold_metrics": all_fold_metrics,
            },
            save_path,
        )
        _done(t0)

        # Save epoch-level metrics for plotting
        metrics_path = out / f"{variable}_training_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump({
                "variable": variable,
                "n_folds": n_folds,
                "epochs_per_fold": epochs_per_fold,
                "fold_metrics": all_fold_metrics,
                "fold_epoch_metrics": sorted(fold_epoch_metrics, key=lambda x: x["fold_idx"]),
            }, f, indent=2)
        print(f"  Metrics saved → {metrics_path}")

        avg_aucs = [f["best_val_auc"] for f in all_fold_metrics]
        print(f"\n{'='*60}")
        print(f"  K-Fold Results  |  variable: {variable}")
        print(f"{'='*60}")
        for fm in all_fold_metrics:
            print(f"  Fold {fm['fold_idx']+1}: val AUC {fm['best_val_auc']:.4f}")
        print(f"  Best fold : {best_fold_idx + 1}  (AUC: {best_fold_auc:.4f})")
        print(f"  Mean AUC  : {np.mean(avg_aucs):.4f} ± {np.std(avg_aucs):.4f}")
        print(f"  Total time: {time.perf_counter() - wall:.1f}s")
        print(f"  Model saved → {save_path}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Fold link prediction training for a redu_table variable")
    parser.add_argument("--variable", type=str, required=True, help="redu_table column (e.g. SampleType)")
    parser.add_argument("--graph-dir", type=str, default="data/cache", help="Directory containing {variable}_graph.pt")
    parser.add_argument("--save-dir", type=str, default="data/models")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs-per-fold", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pretrained-encoder", type=str, default=None)
    parser.add_argument("--num-threads", type=int, default=0,
                        help="PyTorch intra-op threads per process (0 = all cores)")
    parser.add_argument("--parallel-folds", type=int, default=1,
                        help="Number of folds to run simultaneously (1 = sequential)")
    parser.add_argument("--early-stopping-patience", type=int, default=10,
                        help="Stop fold training if val AUC doesn't improve for this many epochs. "
                             "0 = disabled (run all epochs)")
    args = parser.parse_args()

    graph_path = str(Path(args.graph_dir) / f"{args.variable}_graph.pt")
    if not Path(graph_path).exists():
        raise FileNotFoundError(
            f"Graph not found at {graph_path}. "
            f"Run: python src/data/graph_builder.py --variable {args.variable}"
        )

    train_kfold(
        variable=args.variable,
        graph_path=graph_path,
        n_folds=args.n_folds,
        epochs_per_fold=args.epochs_per_fold,
        lr=args.lr,
        weight_decay=args.weight_decay,
        negative_sampling_ratio=args.neg_ratio,
        device=args.device,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        save_dir=args.save_dir,
        pretrained_encoder_path=args.pretrained_encoder,
        num_threads=args.num_threads,
        parallel_folds=args.parallel_folds,
        early_stopping_patience=args.early_stopping_patience,
    )
