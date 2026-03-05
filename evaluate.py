"""
evaluate.py
-----------
Model evaluation utilities.
Computes accuracy, precision, recall, F1-score, and confusion matrix.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def print_metrics(y_true, y_pred, model_name: str = "Model"):
    """Print classification metrics to stdout."""
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print()
    print(classification_report(y_true, y_pred, target_names=["Fake (0)", "Real (1)"]))


def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model", save_path: str = None):
    """Plot and optionally save the confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Confusion matrix saved to: {save_path}")
    plt.show()
    return fig


def get_metrics_dict(y_true, y_pred) -> dict:
    """Return metrics as a dictionary (used by Streamlit app)."""
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred,
        target_names=["Fake", "Real"],
        output_dict=True,
    )
    return {
        "accuracy": round(acc * 100, 2),
        "precision_fake": round(report["Fake"]["precision"] * 100, 2),
        "recall_fake": round(report["Fake"]["recall"] * 100, 2),
        "f1_fake": round(report["Fake"]["f1-score"] * 100, 2),
        "precision_real": round(report["Real"]["precision"] * 100, 2),
        "recall_real": round(report["Real"]["recall"] * 100, 2),
        "f1_real": round(report["Real"]["f1-score"] * 100, 2),
    }
