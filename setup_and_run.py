"""
setup_and_run.py
----------------
One-click setup: checks deps → downloads FER2013 → trains model → launches app.

Usage:
    python setup_and_run.py
"""

import os
import sys
import subprocess

_DIR = os.path.dirname(os.path.abspath(__file__))


def pip_install(*packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages, "-q"])


def check_and_install_deps():
    print("=" * 60)
    print("  Step 1: Checking dependencies")
    print("=" * 60)

    required = {
        "tensorflow": "tensorflow>=2.13.0",
        "cv2":        "opencv-python>=4.8.0",
        "numpy":      "numpy>=1.24.0",
        "PIL":        "Pillow>=10.0.0",
        "sklearn":    "scikit-learn>=1.3.0",
        "matplotlib": "matplotlib>=3.7.0",
        "seaborn":    "seaborn>=0.12.0",
        "tqdm":       "tqdm>=4.65.0",
        "kaggle":     "kaggle",
    }

    missing = []
    for mod, pkg in required.items():
        try:
            __import__(mod)
            print(f"  ✅  {mod}")
        except ImportError:
            print(f"  ❌  {mod} missing → will install {pkg}")
            missing.append(pkg)

    if missing:
        print(f"\nInstalling: {', '.join(missing)}")
        pip_install(*missing)
        print("✅  All dependencies installed.\n")
    else:
        print("✅  All dependencies present.\n")


def check_model():
    model_path = os.path.join(_DIR, "models", "emotion_cnn.keras")
    return os.path.isfile(model_path)


def check_data():
    train_dir = os.path.join(_DIR, "data", "train")
    if not os.path.isdir(train_dir):
        return False
    emotions = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    for e in emotions:
        p = os.path.join(train_dir, e)
        if not os.path.isdir(p):
            return False
        imgs = [f for f in os.listdir(p) if f.lower().endswith((".jpg", ".png"))]
        if len(imgs) == 0:
            return False
    return True


def download_dataset():
    print("=" * 60)
    print("  Step 2: Downloading FER2013 dataset")
    print("=" * 60)

    kaggle_json = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if not os.path.isfile(kaggle_json):
        print("\n⚠️  Kaggle API token not found at:", kaggle_json)
        print("\nTo download automatically:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Under 'API', click 'Create New Token'")
        print("  3. Save kaggle.json to:", kaggle_json)
        print("\nAlternatively, download manually:")
        print("  1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
        print("  2. Download & extract so you have: data/train/<emotion>/*.jpg")
        print("  3. Re-run this script\n")
        return False

    result = subprocess.run(
        [sys.executable, os.path.join(_DIR, "download_dataset.py")],
        cwd=_DIR
    )
    return result.returncode == 0


def train_model():
    print("\n" + "=" * 60)
    print("  Step 3: Training emotion CNN")
    print("  (This may take 10-60 minutes depending on your hardware)")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, os.path.join(_DIR, "train_model.py"),
         "--epochs", "30", "--batch", "64"],
        cwd=_DIR
    )
    return result.returncode == 0


def launch_app():
    print("\n" + "=" * 60)
    print("  Step 4: Launching Emotion Song Recommender 🎵")
    print("=" * 60)

    subprocess.run([sys.executable, os.path.join(_DIR, "app.py")], cwd=_DIR)


def main():
    print("\n🎵  Emotion Song Recommender — Setup & Launch\n")

    # Step 1: Dependencies
    check_and_install_deps()

    # Step 2: Dataset
    if check_data():
        print("✅  Dataset already present — skipping download.\n")
    else:
        print("📦  Dataset not found.")
        ok = download_dataset()
        if not ok or not check_data():
            print("\n❌  Dataset setup failed. Please set up the data manually.")
            print("    See README.md for instructions.")
            sys.exit(1)

    # Step 3: Model
    if check_model():
        print("✅  Trained model found — skipping training.\n")
    else:
        print("🧠  No trained model found — starting training...")
        ok = train_model()
        if not ok or not check_model():
            print("\n❌  Training failed. Check the error output above.")
            sys.exit(1)
        print("\n✅  Model trained successfully!\n")

    # Step 4: Launch
    launch_app()


if __name__ == "__main__":
    main()
