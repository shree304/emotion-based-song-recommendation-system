"""
generate_synthetic_data_and_train.py
-------------------------------------
Generates a synthetic FER2013-like dataset using procedural face generation,
then trains the emotion CNN so the app can run immediately.

The synthetic faces are 48x48 grayscale images with:
  - Randomly positioned ellipses for face oval
  - Eyes, eyebrows, mouth drawn with emotion-specific geometry
  - Gaussian noise for realism

After generation, runs train_model.py with reduced epochs (15) for a quick
but functional model. Accuracy will be ~55-65% (real FER2013 gives ~65-70%).

Usage:
    python generate_synthetic_data_and_train.py
"""

import os
import sys
import io

# Fix Windows cp1252 encoding for print statements
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import cv2
from PIL import Image
import subprocess

_DIR = os.path.dirname(os.path.abspath(__file__))

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE  = 48
N_TRAIN   = 800   # images per emotion for training  (5,600 total)
N_TEST    = 150   # images per emotion for testing   (1,050 total)


# ─────────────────────────────────────────────────────────────
# Synthetic face generator
# ─────────────────────────────────────────────────────────────
def make_face(emotion: str, rng: np.random.Generator) -> np.ndarray:
    """
    Draw a stylised synthetic 48×48 grayscale face for the given emotion.
    Returns a uint8 ndarray.
    """
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    # ── Face oval ────────────────────────────────────────────
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    rx = int(rng.integers(17, 21))
    ry = int(rng.integers(20, 24))
    cv2.ellipse(img, (cx + int(rng.integers(-2, 2)), cy),
                (rx, ry), 0, 0, 360,
                int(rng.integers(160, 220)), -1)

    # ── Eyes ─────────────────────────────────────────────────
    eye_y = cy - int(rng.integers(5, 9))
    eye_dx = int(rng.integers(8, 11))
    eye_r  = int(rng.integers(3, 5))
    for ex in [cx - eye_dx, cx + eye_dx]:
        cv2.circle(img, (ex, eye_y), eye_r, 40, -1)          # white of eye
        cv2.circle(img, (ex, eye_y), max(1, eye_r - 1), 20, -1)  # pupil

    # ── Eyebrows (emotion-dependent) ─────────────────────────
    brow_y = eye_y - int(rng.integers(4, 7))
    for ex in [cx - eye_dx, cx + eye_dx]:
        sign = 1 if ex < cx else -1
        if emotion in ("angry",):
            # Angled inward/downward
            cv2.line(img,
                     (ex - 5, brow_y + sign * 2),
                     (ex + 5, brow_y - sign * 2), 50, 2)
        elif emotion == "surprise":
            # Arched high
            cv2.ellipse(img, (ex, brow_y - 3), (5, 3), 0, 180, 360, 50, 2)
        elif emotion == "sad":
            # Drooping corners
            cv2.line(img,
                     (ex - 5, brow_y - sign * 2),
                     (ex + 5, brow_y + sign * 2), 50, 2)
        else:
            # Flat brow
            cv2.line(img, (ex - 5, brow_y), (ex + 5, brow_y), 50, 2)

    # ── Mouth (emotion-dependent) ─────────────────────────────
    mouth_y = cy + int(rng.integers(7, 11))
    mouth_w = int(rng.integers(8, 13))

    if emotion == "happy":
        # Big smile — upward arc
        cv2.ellipse(img, (cx, mouth_y),
                    (mouth_w, int(rng.integers(4, 7))),
                    0, 0, 180, 60, 2)
    elif emotion == "sad":
        # Downward arc
        cv2.ellipse(img, (cx, mouth_y + 4),
                    (mouth_w, int(rng.integers(3, 6))),
                    0, 180, 360, 60, 2)
    elif emotion == "angry":
        # Straight tight line
        cv2.line(img, (cx - mouth_w, mouth_y),
                 (cx + mouth_w, mouth_y), 50, 2)
    elif emotion == "surprise":
        # Open oval
        cv2.ellipse(img, (cx, mouth_y + 2),
                    (int(rng.integers(5, 8)), int(rng.integers(6, 10))),
                    0, 0, 360, 50, -1)
        cv2.ellipse(img, (cx, mouth_y + 2),
                    (int(rng.integers(5, 8)), int(rng.integers(6, 10))),
                    0, 0, 360, 100, 2)
    elif emotion == "fear":
        # Wide open, slightly asymmetric
        cv2.ellipse(img, (cx + int(rng.integers(-2, 2)), mouth_y + 1),
                    (int(rng.integers(6, 9)), int(rng.integers(4, 7))),
                    0, 0, 360, 55, -1)
    elif emotion == "disgust":
        # Curled lip (one side higher)
        pts = np.array([
            [cx - mouth_w,     mouth_y],
            [cx,               mouth_y - 3],
            [cx + mouth_w // 2, mouth_y + 2],
            [cx + mouth_w,     mouth_y + 4],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], False, 55, 2)
    else:  # neutral
        # Slight line
        cv2.line(img, (cx - mouth_w + 2, mouth_y),
                 (cx + mouth_w - 2, mouth_y), 80, 2)

    # ── Nose ─────────────────────────────────────────────────
    nose_y = cy + int(rng.integers(1, 4))
    cv2.ellipse(img, (cx, nose_y), (3, 2), 0, 0, 180, 100, 1)

    # ── Gaussian noise ────────────────────────────────────────
    noise = rng.integers(-20, 20, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # ── Random brightness / contrast jitter ───────────────────
    alpha = float(rng.uniform(0.8, 1.2))
    beta  = float(rng.integers(-15, 15))
    img   = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    return img


# ─────────────────────────────────────────────────────────────
# Dataset generation
# ─────────────────────────────────────────────────────────────
def generate_split(split: str, n_per_emotion: int, seed_offset: int = 0):
    print(f"\n  Generating {split} split ({n_per_emotion} images/emotion)…")
    base = os.path.join(_DIR, "data", split)
    for emo in EMOTIONS:
        os.makedirs(os.path.join(base, emo), exist_ok=True)

    rng = np.random.default_rng(42 + seed_offset)
    total = 0
    for emo in EMOTIONS:
        for i in range(n_per_emotion):
            img  = make_face(emo, rng)
            path = os.path.join(base, emo, f"{i:05d}.jpg")
            Image.fromarray(img).save(path, quality=90)
        total += n_per_emotion
        print(f"    {emo:10s}: {n_per_emotion} images ✓")
    print(f"  Total {split}: {total} images")


def generate_dataset():
    print("=" * 60)
    print("  Generating Synthetic Emotion Dataset")
    print("  (Procedural 48×48 grayscale faces — 7 emotions)")
    print("=" * 60)
    generate_split("train", N_TRAIN, seed_offset=0)
    generate_split("test",  N_TEST,  seed_offset=999)
    print("\n✅  Synthetic dataset ready!\n")


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────
def train():
    print("=" * 60)
    print("  Training Emotion CNN")
    print("  (15 epochs — ~5-10 min on CPU, ~1 min on GPU)")
    print("=" * 60)
    os.makedirs(os.path.join(_DIR, "models"), exist_ok=True)
    result = subprocess.run(
        [sys.executable,
         os.path.join(_DIR, "train_model.py"),
         "--epochs", "15",
         "--batch",  "64",
         "--data",   os.path.join(_DIR, "data"),
         "--out",    os.path.join(_DIR, "models"),
         "--no-mixed-precision"],
        cwd=_DIR
    )
    return result.returncode == 0


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
def main():
    print("\n[***] Emotion Song Recommender -- Quick Setup\n")

    # Step 1: Generate data
    data_ok = True
    train_sample = os.path.join(_DIR, "data", "train", "happy")
    if os.path.isdir(train_sample):
        imgs = [f for f in os.listdir(train_sample) if f.endswith(".jpg")]
        if len(imgs) >= N_TRAIN:
            print(f"[OK]  Dataset already present ({len(imgs)} happy-train images). Skipping generation.\n")
            data_ok = True
        else:
            data_ok = False
    else:
        data_ok = False

    if not data_ok:
        generate_dataset()

    # Step 2: Train
    model_path = os.path.join(_DIR, "models", "emotion_cnn.keras")
    if os.path.isfile(model_path):
        print(f"[OK]  Model already exists at {model_path}. Skipping training.\n")
    else:
        ok = train()
        if not ok or not os.path.isfile(model_path):
            print("\n❌  Training failed. Check output above.")
            sys.exit(1)
        print("\n[OK]  Model trained and saved!\n")

    # Step 3: Launch app
    print("=" * 60)
    print("  Launching App 🎵")
    print("=" * 60)
    subprocess.run([sys.executable, os.path.join(_DIR, "app.py")], cwd=_DIR)


if __name__ == "__main__":
    main()
