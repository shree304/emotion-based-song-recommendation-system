"""
evaluate_model.py
-----------------
Standalone evaluation script.  Loads a saved model and runs it on the test set.
Generates a detailed confusion matrix, per-class metrics, and a visual report.

Usage
-----
    python evaluate_model.py [--model models/emotion_cnn.keras] [--data data/] [--batch 64]
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support
)

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE = 48


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate FER2013 Emotion CNN")
    p.add_argument("--model", default="models/emotion_cnn.keras")
    p.add_argument("--data",  default="data")
    p.add_argument("--batch", type=int, default=64)
    return p.parse_args()


def load_test_data(data_dir, batch_size):
    gen = ImageDataGenerator(rescale=1.0 / 255)
    ds = gen.flow_from_directory(
        os.path.join(data_dir, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        classes=EMOTION_LABELS,
    )
    return ds


def plot_report(y_true, y_pred, out_path="models/evaluation_report.png"):
    """Generate a comprehensive visual evaluation report."""
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred)

    fig = plt.figure(figsize=(22, 14), facecolor="#0d0d0d")
    fig.suptitle("Emotion CNN — Evaluation Report", fontsize=18, color="white",
                 fontweight="bold", y=0.98)

    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

    # ── 1. Raw confusion matrix ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS,
                ax=ax1, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax1.set_title("Confusion Matrix (Counts)", color="white", fontsize=12)
    ax1.set_xlabel("Predicted", color="#aaaaaa"); ax1.set_ylabel("True", color="#aaaaaa")
    ax1.tick_params(colors="white")

    # ── 2. Normalised confusion matrix ────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :2])
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS,
                ax=ax2, linewidths=0.5, vmin=0, vmax=1, cbar_kws={"shrink": 0.8})
    ax2.set_title("Confusion Matrix (Normalised)", color="white", fontsize=12)
    ax2.set_xlabel("Predicted", color="#aaaaaa"); ax2.set_ylabel("True", color="#aaaaaa")
    ax2.tick_params(colors="white")

    # ── 3. Per-class F1 bar chart ──────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    colors = ["#e74c3c","#27ae60","#9b59b6","#f1c40f","#95a5a6","#3498db","#e67e22"]
    bars = ax3.barh(EMOTION_LABELS, f1, color=colors, edgecolor="none")
    ax3.set_xlim(0, 1.05)
    ax3.set_title("Per-Class F1 Score", color="white", fontsize=12)
    ax3.set_facecolor("#1a1a1a")
    ax3.tick_params(colors="white")
    ax3.spines[:].set_color("#333333")
    for bar, val in zip(bars, f1):
        ax3.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}", va="center", color="white", fontsize=9)

    # ── 4. Support distribution pie ────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    wedge_props = {"linewidth": 1, "edgecolor": "#0d0d0d"}
    ax4.pie(sup, labels=EMOTION_LABELS, autopct="%1.0f%%",
            colors=colors, wedgeprops=wedge_props,
            textprops={"color": "white", "fontsize": 8})
    ax4.set_title("Test Set Distribution", color="white", fontsize=12)

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close()
    print(f"[Plot] Evaluation report saved → {out_path}")


def main():
    args = parse_args()

    print(f"[Load] Model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    print(f"[Load] Test data from: {args.data}/test")
    test_ds = load_test_data(args.data, args.batch)

    # Predict
    print("[Eval] Running predictions…")
    preds  = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_ds.classes[:len(y_pred)]

    # Metrics
    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\n{'='*60}")
    print(f"  Overall Accuracy : {acc*100:.2f}%")
    print(f"  Overall Loss     : {loss:.4f}")
    print(f"{'='*60}\n")
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))

    # Visual report
    out_dir = os.path.dirname(args.model)
    plot_report(y_true, y_pred, os.path.join(out_dir, "evaluation_report.png"))


if __name__ == "__main__":
    main()
