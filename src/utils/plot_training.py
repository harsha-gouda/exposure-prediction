"""
Plot training curves (val AUC vs epoch, train loss vs epoch) from saved metrics JSON.

Usage:
    python -m src.utils.plot_training --variable SampleType
    python -m src.utils.plot_training --variable SampleType --models-dir data/models --out-dir data/plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training(
    variable: str,
    models_dir: str = "data/models",
    out_dir: str = "data/plots",
) -> None:
    metrics_path = Path(models_dir) / f"{variable}_training_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics not found at {metrics_path}. "
            "Re-run training — metrics are saved automatically."
        )

    with open(metrics_path) as f:
        data = json.load(f)

    folds = sorted(data["fold_epoch_metrics"], key=lambda x: x["fold_idx"])
    n_folds = len(folds)
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training curves — {variable}", fontsize=14, fontweight="bold")

    ax_auc, ax_loss = axes

    mean_val_aucs = None

    for fold_data in folds:
        fold_idx = fold_data["fold_idx"]
        epochs_data = fold_data["epochs"]
        epochs   = [e["epoch"]      for e in epochs_data]
        val_auc  = [e["val_auc"]    for e in epochs_data]
        train_loss = [e["train_loss"] for e in epochs_data]

        color = colors[fold_idx % len(colors)]
        label = f"Fold {fold_idx + 1}"

        ax_auc.plot(epochs, val_auc, color=color, alpha=0.8, label=label)
        ax_loss.plot(epochs, train_loss, color=color, alpha=0.8, label=label)

        arr = np.array(val_auc)
        if mean_val_aucs is None:
            mean_val_aucs = arr
        else:
            mean_val_aucs = mean_val_aucs + arr

    # Mean AUC curve
    if mean_val_aucs is not None and n_folds > 1:
        mean_curve = mean_val_aucs / n_folds
        epochs_ref = [e["epoch"] for e in folds[0]["epochs"]]
        ax_auc.plot(epochs_ref, mean_curve, color="black", linewidth=2.5,
                    linestyle="--", label="Mean", zorder=10)

    # Per-fold best AUC markers
    for fm in data["fold_metrics"]:
        fold_idx = fm["fold_idx"]
        best_auc = fm["best_val_auc"]
        fold_epochs = folds[fold_idx]["epochs"]
        # find epoch with this AUC
        best_ep = max(fold_epochs, key=lambda e: e["val_auc"])
        ax_auc.scatter(best_ep["epoch"], best_auc,
                       color=colors[fold_idx % len(colors)], s=60, zorder=5)

    ax_auc.set_xlabel("Epoch")
    ax_auc.set_ylabel("Val AUC")
    ax_auc.set_title("Validation AUC")
    ax_auc.set_ylim(bottom=max(0.0, ax_auc.get_ylim()[0]))
    ax_auc.legend(fontsize=8)
    ax_auc.grid(True, alpha=0.3)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Train Loss")
    ax_loss.set_title("Training Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.3)

    # Summary text box
    fold_aucs = [fm["best_val_auc"] for fm in data["fold_metrics"]]
    summary = (
        f"Mean AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}\n"
        f"Best fold: {max(data['fold_metrics'], key=lambda x: x['best_val_auc'])['fold_idx'] + 1} "
        f"({max(fold_aucs):.4f})"
    )
    fig.text(0.5, 0.01, summary, ha="center", fontsize=10,
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.4))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_path = out / f"{variable}_training_curves.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {plot_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable", type=str, required=True)
    parser.add_argument("--models-dir", type=str, default="data/models")
    parser.add_argument("--out-dir", type=str, default="data/plots")
    args = parser.parse_args()
    plot_training(args.variable, args.models_dir, args.out_dir)
