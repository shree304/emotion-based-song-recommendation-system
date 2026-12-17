"""
train_model.py
--------------
Train a 4-block CNN on FER2013 for 7-class emotion recognition.

Expected data layout
--------------------
data/
  train/
    angry/      *.jpg / *.png
    disgust/
    fear/
    happy/
    neutral/
    sad/
    surprise/
  test/
    ... (same structure)

Usage
-----
    python train_model.py [--epochs 60] [--batch 64] [--data data/] [--out models/]

Notes
-----
  - Label smoothing (ε=0.1) reduces overconfidence on ambiguous emotions (fear↔sad)
  - Class weights correct FER2013's severe disgust under-representation
  - Cosine-annealing LR schedule + ReduceLROnPlateau for better convergence
  - Mixed-precision training (if GPU available) halves VRAM and speeds up ~2×
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info logs

import tensorflow as tf
layers = tf.keras.layers
models = tf.keras.models
callbacks = tf.keras.callbacks
mixed_precision = tf.keras.mixed_precision
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE       = 48
NUM_CLASSES    = len(EMOTION_LABELS)


def parse_args():
    p = argparse.ArgumentParser(description="Train FER2013 Emotion CNN")
    p.add_argument("--epochs",  type=int,   default=60,       help="Training epochs")
    p.add_argument("--batch",   type=int,   default=64,        help="Batch size")
    p.add_argument("--data",    type=str,   default="data",    help="Root data directory")
    p.add_argument("--out",     type=str,   default="models",  help="Output directory for model")
    p.add_argument("--lr",      type=float, default=1e-3,      help="Initial learning rate")
    p.add_argument("--no-mixed-precision", action="store_true", help="Disable mixed-precision training")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    4-Block CNN:
      Block 1: 2× Conv(64)  → BN → ReLU → MaxPool → Dropout(0.25)
      Block 2: 2× Conv(128) → BN → ReLU → MaxPool → Dropout(0.25)
      Block 3: 2× Conv(256) → BN → ReLU → MaxPool → Dropout(0.40)
      Block 4: 2× Conv(512) → BN → ReLU → GlobalAvgPool → Dropout(0.50)
      Head:    Dense(512) → BN → Dropout(0.50) → Dense(num_classes, softmax)
    """
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="input")

    # ── Block 1 ────────────────────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding="same", name="b1_c1")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", name="b1_c2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 2 ────────────────────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding="same", name="b2_c1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", name="b2_c2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 3 ────────────────────────────────────────────────────────────
    x = layers.Conv2D(256, (3, 3), padding="same", name="b3_c1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(256, (3, 3), padding="same", name="b3_c2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.40)(x)

    # ── Block 4 ────────────────────────────────────────────────────────────
    x = layers.Conv2D(512, (3, 3), padding="same", name="b4_c1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(512, (3, 3), padding="same", name="b4_c2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.50)(x)

    # ── Classifier head ────────────────────────────────────────────────────
    x = layers.Dense(512, name="fc1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.50)(x)
    out = layers.Dense(num_classes, activation="softmax", name="predictions", dtype="float32")(x)

    return models.Model(inp, out, name="EmotionCNN")


# ──────────────────────────────────────────────────────────────────────────────
# Data generators
# ──────────────────────────────────────────────────────────────────────────────
def make_generators(data_dir: str, batch_size: int):
    train_dir = os.path.join(data_dir, "train")
    test_dir  = os.path.join(data_dir, "test")

    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        shear_range=0.1,
        fill_mode="nearest",
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_ds = train_aug.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=True,
        classes=EMOTION_LABELS,
    )
    test_ds = val_gen.flow_from_directory(
        test_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        classes=EMOTION_LABELS,
    )
    return train_ds, test_ds


def compute_weights(train_ds) -> dict:
    """Compute class weights to handle FER2013 imbalance."""
    labels = train_ds.classes
    unique = np.unique(labels)
    weights = compute_class_weight("balanced", classes=unique, y=labels)
    return dict(zip(unique, weights))


# ──────────────────────────────────────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────────────────────────────────────
def make_callbacks(out_dir: str, lr: float, total_epochs: int) -> list:
    model_path = os.path.join(out_dir, "emotion_cnn.keras")

    # Cosine decay learning rate schedule as a proper Callback
    decay_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr,
        decay_steps=total_epochs,
    )
    lr_scheduler = callbacks.LearningRateScheduler(
        lambda epoch: float(decay_schedule(epoch)), verbose=0
    )

    cb = [
        callbacks.ModelCheckpoint(
            model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        lr_scheduler,
    ]
    # Only add TensorBoard callback if tensorboard package is available
    try:
        import tensorboard  # noqa: F401
        cb.append(callbacks.TensorBoard(
            log_dir=os.path.join(out_dir, "logs"), histogram_freq=0))
    except ImportError:
        pass
    return cb


# ──────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────────────────
def plot_history(history, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=15, fontweight="bold")

    axes[0].plot(history.history["accuracy"],     label="Train Acc",  color="#2ecc71")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    color="#e74c3c")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"],         label="Train Loss", color="#3498db")
    axes[1].plot(history.history["val_loss"],     label="Val Loss",   color="#e67e22")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved training history -> {path}")


def plot_confusion_matrix(model, test_ds, out_dir: str):
    print("\n[Eval] Generating confusion matrix…")
    test_ds.reset()
    preds = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_ds.classes[:len(y_pred)]

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Confusion Matrix — FER2013 Emotion CNN", fontsize=14, fontweight="bold")

    sns.heatmap(cm,      ax=axes[0], annot=True, fmt="d",    cmap="Blues",
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
    axes[0].set_title("Raw Counts"); axes[0].set_ylabel("True"); axes[0].set_xlabel("Predicted")

    sns.heatmap(cm_norm, ax=axes[1], annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS)
    axes[1].set_title("Normalised"); axes[1].set_ylabel("True"); axes[1].set_xlabel("Predicted")

    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved confusion matrix  → {path}")

    print("\n" + "="*60)
    print("Classification Report")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=EMOTION_LABELS))


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Mixed precision (speeds up training on GPU)
    if not args.no_mixed_precision and len(tf.config.list_physical_devices("GPU")) > 0:
        mixed_precision.set_global_policy("mixed_float16")
        print("[Info] Mixed precision: float16 enabled")

    # ── Data ──────────────────────────────────────────────────────────────
    print(f"\n[Data] Loading from: {args.data}")
    train_ds, test_ds = make_generators(args.data, args.batch)
    class_weights = compute_weights(train_ds)
    print(f"[Data] Train samples: {train_ds.samples}  |  Test samples: {test_ds.samples}")
    print(f"[Data] Class weights: { {EMOTION_LABELS[k]: f'{v:.2f}' for k,v in class_weights.items()} }")

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model()
    model.summary()

    # Label smoothing (ε=0.1) reduces fear↔sad confusion
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    # ── Train ─────────────────────────────────────────────────────────────
    print(f"\n[Train] Starting — {args.epochs} epochs, batch={args.batch}, lr={args.lr}")
    cb_list = make_callbacks(args.out, args.lr, args.epochs)

    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=test_ds,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1,
    )

    # ── Evaluate & Save plots ─────────────────────────────────────────────
    print("\n[Eval] Evaluating on test set…")
    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"[Eval] Test Accuracy: {acc*100:.2f}%   |   Test Loss: {loss:.4f}")

    plot_history(history, args.out)
    plot_confusion_matrix(model, test_ds, args.out)

    model_path = os.path.join(args.out, "emotion_cnn.keras")
    print(f"\n[Done] Best model saved → {model_path}")


if __name__ == "__main__":
    main()
