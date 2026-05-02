"""
pipeline/trainer.py
===================
Master training script — trains all 4 models, compares results,
saves evaluation charts and writes the best model name to disk.

Run from project root:
    python -m pipeline.trainer

This is the main script you run to train the system.
After this completes, run main.py to start the FastAPI server.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import SAVED_MODELS_DIR, RESULTS_DIR
from pipeline.data_loader import load_all
from pipeline.preprocessor import preprocess, STATIC_FEATURES
from models import rf_model, svm_model, lstm_model, bilstm_model
import joblib


# ─── Path for best model info ─────────────────────────────────────────────────
BEST_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "best_model.json")


def run_training() -> dict:
    """
    Full training pipeline — loads data, preprocesses, trains all 4 models,
    evaluates, saves charts and best model info.

    Returns:
        Dictionary of all results keyed by model name
    """

    print("=" * 60)
    print("  STUDENT PERFORMANCE PREDICTION — TRAINING PIPELINE")
    print("=" * 60)

    # ── Step 1: Load data from database ──────────────────────────────────────
    print("\n[Trainer] Step 1: Loading data from database...")
    data = load_all()

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    print("\n[Trainer] Step 2: Preprocessing and feature engineering...")
    prepared = preprocess(data["students"], data["cgpa"])

    # ── Step 3: Train all 4 models ────────────────────────────────────────────
    print("\n[Trainer] Step 3: Training all models...")
    all_results = {}

    # Random Forest
    rf_results = rf_model.train(prepared)
    all_results["Random Forest"] = rf_results

    # SVM
    svm_results = svm_model.train(prepared)
    all_results["SVM"] = svm_results

    # LSTM
    lstm_results = lstm_model.train(prepared)
    all_results["LSTM"] = lstm_results

    # BiLSTM
    bilstm_results = bilstm_model.train(prepared)
    all_results["BiLSTM"] = bilstm_results

    # ── Step 4: Compare results ───────────────────────────────────────────────
    print("\n[Trainer] Step 4: Comparing model performance...")
    _print_comparison_table(all_results)

    # ── Step 5: Save best model info ──────────────────────────────────────────
    best_name = max(all_results, key=lambda k: all_results[k]["f1"])
    best_info = {
        "model":    best_name,
        "accuracy": all_results[best_name]["accuracy"],
        "f1":       all_results[best_name]["f1"],
        "auc":      all_results[best_name]["auc"],
        "mae":      all_results[best_name]["mae"],
    }

    with open(BEST_MODEL_PATH, "w") as f:
        json.dump(best_info, f, indent=2)

    print(f"\n[Trainer] Best model: {best_name}")
    print(f"[Trainer] Best model info saved to {BEST_MODEL_PATH}")

    # ── Step 6: Save scalers and encoders ────────────────────────────────────
    joblib.dump(prepared["static_scaler"],
                os.path.join(SAVED_MODELS_DIR, "static_scaler.pkl"))
    joblib.dump(prepared["seq_scaler"],
                os.path.join(SAVED_MODELS_DIR, "seq_scaler.pkl"))
    joblib.dump(prepared["encoders"],
                os.path.join(SAVED_MODELS_DIR, "encoders.pkl"))
    print(f"[Trainer] Scalers and encoders saved to {SAVED_MODELS_DIR}/")

    # ── Step 7: Generate evaluation charts ───────────────────────────────────
    print("\n[Trainer] Step 7: Generating evaluation charts...")
    _save_comparison_chart(all_results)
    _save_confusion_matrices(all_results)
    _save_feature_importance(rf_results)
    _save_training_curves(lstm_results, bilstm_results)

    # ── Step 8: Save results CSV ──────────────────────────────────────────────
    results_df = pd.DataFrame([
        {
            "Model":    k,
            "Accuracy": round(v["accuracy"], 4),
            "F1":       round(v["f1"], 4),
            "AUC_ROC":  round(v["auc"], 4),
            "MAE":      round(v["mae"], 4),
        }
        for k, v in all_results.items()
    ])
    csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"[Trainer] Results saved to {csv_path}")

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n  Best model:  {best_name}")
    print(f"  F1 Score:    {best_info['f1']:.4f}")
    print(f"  AUC-ROC:     {best_info['auc']:.4f}")
    print(f"  MAE:         {best_info['mae']:.4f}")
    print(f"\n  Models saved to:   {SAVED_MODELS_DIR}/")
    print(f"  Results saved to:  {RESULTS_DIR}/")
    print(f"\n  Next step: python -m main")
    print("=" * 60)

    return all_results


# ─── Helper: print comparison table ──────────────────────────────────────────

def _print_comparison_table(results: dict):
    print()
    print(f"  {'Model':<20} {'Accuracy':>10} {'F1':>10} {'AUC-ROC':>10} {'MAE':>10}")
    print("  " + "-" * 62)
    for name, r in results.items():
        print(f"  {name:<20} {r['accuracy']:>10.4f} {r['f1']:>10.4f} {r['auc']:>10.4f} {r['mae']:>10.4f}")
    print("  " + "-" * 62)
    best = max(results, key=lambda k: results[k]["f1"])
    print(f"  Best (by F1): {best}")


# ─── Helper: model comparison bar chart ──────────────────────────────────────

def _save_comparison_chart(results: dict):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    metrics = ["accuracy", "f1",       "auc",     "mae"]
    titles  = ["Accuracy", "F1 Score", "AUC-ROC", "MAE"]
    colours = ["#2563EB",  "#16A34A",  "#C9922A",  "#DC2626"]

    for ax, metric, title, colour in zip(axes, metrics, titles, colours):
        names = list(results.keys())
        vals  = [results[m][metric] for m in names]
        bars  = ax.bar(names, vals, color=colour, alpha=0.85,
                       edgecolor="white", linewidth=1.5)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_ylim(0, min(1.15, max(vals) * 1.2))
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Model Performance Comparison — Student Risk Prediction",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Trainer] Saved: model_comparison.png")


# ─── Helper: confusion matrices ──────────────────────────────────────────────

def _save_confusion_matrices(results: dict):
    class_names = ["Low Risk", "Medium Risk", "High Risk"]
    fig, axes   = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat   = axes.flatten()

    for ax, (name, r) in zip(axes_flat, results.items()):
        y_true = r["y_test_cls"]
        y_pred = r["pred_cls"]
        cm     = confusion_matrix(y_true, y_pred)

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=0.5, cbar=False)
        ax.set_title(
            f"{name}\nAcc={r['accuracy']:.3f}  F1={r['f1']:.3f}",
            fontweight="bold"
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices — Risk Classification",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Trainer] Saved: confusion_matrices.png")


# ─── Helper: RF feature importances ──────────────────────────────────────────

def _save_feature_importance(rf_results: dict):
    fi = pd.Series(rf_results["feature_importances"])
    fi = fi.sort_values(ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    fi.plot(kind="barh", ax=ax, color="#C9922A", edgecolor="white")
    ax.set_title("Random Forest — Top Feature Importances",
                 fontweight="bold", pad=10)
    ax.set_xlabel("Importance Score")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "feature_importances.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Trainer] Saved: feature_importances.png")


# ─── Helper: LSTM and BiLSTM training curves ─────────────────────────────────

def _save_training_curves(lstm_results: dict, bilstm_results: dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    models_hist = [
        (lstm_results,   "LSTM"),
        (bilstm_results, "BiLSTM"),
    ]

    for row, (r, name) in enumerate(models_hist):
        hist   = r["history"].history
        epochs = range(1, len(hist["loss"]) + 1)

        # Loss
        axes[row][0].plot(epochs, hist["loss"],     color="#DC2626",
                          label="Train Loss", linewidth=2)
        axes[row][0].plot(epochs, hist["val_loss"], color="#C9922A",
                          label="Val Loss", linewidth=2, linestyle="--")
        axes[row][0].set_title(f"{name} — Loss", fontweight="bold")
        axes[row][0].set_xlabel("Epoch")
        axes[row][0].set_ylabel("Loss")
        axes[row][0].legend(fontsize=9)
        axes[row][0].spines["top"].set_visible(False)
        axes[row][0].spines["right"].set_visible(False)

        # Accuracy
        axes[row][1].plot(epochs, hist["accuracy"],     color="#2563EB",
                          label="Train Acc", linewidth=2)
        axes[row][1].plot(epochs, hist["val_accuracy"], color="#16A34A",
                          label="Val Acc", linewidth=2, linestyle="--")
        axes[row][1].set_title(f"{name} — Accuracy", fontweight="bold")
        axes[row][1].set_xlabel("Epoch")
        axes[row][1].set_ylabel("Accuracy")
        axes[row][1].legend(fontsize=9)
        axes[row][1].spines["top"].set_visible(False)
        axes[row][1].spines["right"].set_visible(False)

    plt.suptitle("LSTM and BiLSTM Training Curves",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Trainer] Saved: training_curves.png")


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_training()