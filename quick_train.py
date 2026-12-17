"""
quick_train.py  (v2)
---------------------
Generates synthetic emotion faces IN MEMORY with a SINGLE seed,
does a proper 85/15 stratified train/val split, then trains a
lightweight CNN. This avoids distribution mismatch between
separately-seeded train/test folders.

Target: ~85-95% val accuracy on synthetic data in ~3 min on CPU.
The model is saved to models/emotion_cnn.keras and is compatible
with emotion_detector.py.
"""

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"

_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import cv2
import tensorflow as tf
keras = tf.keras
layers = tf.keras.layers

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE    = 48
NUM_CLASSES = 7
N_SAMPLES   = 1200   # per emotion  (8,400 total)
BATCH_SIZE  = 128
EPOCHS      = 30
VAL_SPLIT   = 0.15


# ─────────────────────────────────────────────────────────────────────
# Synthetic face generator  (same as generate_synthetic_data_and_train)
# ─────────────────────────────────────────────────────────────────────
def make_face(emotion: str, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2

    # Face oval
    rx = int(rng.integers(17, 21))
    ry = int(rng.integers(20, 24))
    cv2.ellipse(img, (cx + int(rng.integers(-2, 2)), cy),
                (rx, ry), 0, 0, 360, int(rng.integers(160, 220)), -1)

    # Eyes
    eye_y  = cy - int(rng.integers(5, 9))
    eye_dx = int(rng.integers(8, 11))
    eye_r  = int(rng.integers(3, 5))
    for ex in [cx - eye_dx, cx + eye_dx]:
        cv2.circle(img, (ex, eye_y), eye_r, 40, -1)
        cv2.circle(img, (ex, eye_y), max(1, eye_r - 1), 20, -1)

    # Eyebrows
    brow_y = eye_y - int(rng.integers(4, 7))
    for ex in [cx - eye_dx, cx + eye_dx]:
        sign = 1 if ex < cx else -1
        if emotion == "angry":
            cv2.line(img, (ex-5, brow_y+sign*2), (ex+5, brow_y-sign*2), 50, 2)
        elif emotion == "surprise":
            cv2.ellipse(img, (ex, brow_y-3), (5, 3), 0, 180, 360, 50, 2)
        elif emotion == "sad":
            cv2.line(img, (ex-5, brow_y-sign*2), (ex+5, brow_y+sign*2), 50, 2)
        else:
            cv2.line(img, (ex-5, brow_y), (ex+5, brow_y), 50, 2)

    # Mouth
    mouth_y = cy + int(rng.integers(7, 11))
    mouth_w = int(rng.integers(8, 13))
    if emotion == "happy":
        cv2.ellipse(img, (cx, mouth_y), (mouth_w, int(rng.integers(4, 7))), 0, 0, 180, 60, 2)
    elif emotion == "sad":
        cv2.ellipse(img, (cx, mouth_y+4), (mouth_w, int(rng.integers(3, 6))), 0, 180, 360, 60, 2)
    elif emotion == "angry":
        cv2.line(img, (cx-mouth_w, mouth_y), (cx+mouth_w, mouth_y), 50, 2)
    elif emotion == "surprise":
        ow = int(rng.integers(5, 8)); oh = int(rng.integers(6, 10))
        cv2.ellipse(img, (cx, mouth_y+2), (ow, oh), 0, 0, 360, 50, -1)
        cv2.ellipse(img, (cx, mouth_y+2), (ow, oh), 0, 0, 360, 100, 2)
    elif emotion == "fear":
        ow = int(rng.integers(6, 9)); oh = int(rng.integers(4, 7))
        cv2.ellipse(img, (cx+int(rng.integers(-2,2)), mouth_y+1), (ow, oh), 0, 0, 360, 55, -1)
    elif emotion == "disgust":
        pts = np.array([[cx-mouth_w,mouth_y],[cx,mouth_y-3],
                        [cx+mouth_w//2,mouth_y+2],[cx+mouth_w,mouth_y+4]], dtype=np.int32)
        cv2.polylines(img, [pts], False, 55, 2)
    else:  # neutral
        cv2.line(img, (cx-mouth_w+2, mouth_y), (cx+mouth_w-2, mouth_y), 80, 2)

    # Nose
    cv2.ellipse(img, (cx, cy+int(rng.integers(1,4))), (3,2), 0, 0, 180, 100, 1)

    # Noise + jitter
    noise = rng.integers(-20, 20, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    alpha = float(rng.uniform(0.8, 1.2))
    beta  = float(rng.integers(-15, 15))
    img   = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)
    return img


# ─────────────────────────────────────────────────────────────────────
# Generate all data with ONE seed, then split
# ─────────────────────────────────────────────────────────────────────
def generate_dataset(n_per_class: int):
    print(f"[2/5] Generating {n_per_class} x {NUM_CLASSES} = "
          f"{n_per_class*NUM_CLASSES} synthetic faces...")

    rng = np.random.default_rng(42)   # single global seed
    X, y = [], []

    for cls_idx, emo in enumerate(EMOTION_LABELS):
        for _ in range(n_per_class):
            img = make_face(emo, rng)
            X.append(img)
            y.append(cls_idx)
        print(f"   {emo:10s}: {n_per_class} images done")

    X = np.array(X, dtype=np.float32)[..., np.newaxis] / 255.0  # (N,48,48,1)
    y = np.array(y, dtype=np.int32)

    # Stratified shuffle split
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=VAL_SPLIT, stratify=y, random_state=0)

    print(f"   Train: {X_tr.shape}  Val: {X_val.shape}")
    return X_tr, X_val, y_tr, y_val


# ─────────────────────────────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────────────────────────────
def augment_fn(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.15)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.pad(image, [[4, 4], [4, 4], [0, 0]])
    image = tf.image.random_crop(image, [IMG_SIZE, IMG_SIZE, 1])
    return tf.clip_by_value(image, 0.0, 1.0), label


def make_dataset(X, y, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if augment:
        ds = ds.shuffle(len(X), seed=42).map(
            augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ─────────────────────────────────────────────────────────────────────
# Lightweight model
# ─────────────────────────────────────────────────────────────────────
def build_model():
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    x = layers.Conv2D(32, 3, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 1, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 1, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 1, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)

    return keras.Model(inp, out, name="LightEmotionCNN")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    model_path = os.path.join(_DIR, "models", "emotion_cnn.keras")
    os.makedirs(os.path.join(_DIR, "models"), exist_ok=True)

    X_tr, X_val, y_tr, y_val = generate_dataset(N_SAMPLES)

    train_ds = make_dataset(X_tr,  y_tr,  augment=True)
    val_ds   = make_dataset(X_val, y_val, augment=False)

    print("[3/5] Building model (~63K params)...")
    model = build_model()
    total = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"      Trainable params: {total:,}")

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy",
            save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8,
            restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=4, min_lr=1e-5, verbose=1),
    ]

    print(f"[4/5] Training {EPOCHS} epochs (batch={BATCH_SIZE})...")
    model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds,
              callbacks=callbacks, verbose=1)

    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"\n[5/5] Val accuracy: {acc*100:.1f}%  |  Loss: {loss:.4f}")
    print(f"      Model saved -> {model_path}")
    return acc


if __name__ == "__main__":
    acc = main()
    sys.exit(0 if acc > 0.1 else 1)
