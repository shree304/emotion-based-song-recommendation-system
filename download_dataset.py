"""
download_dataset.py
-------------------
Helper script to download the FER2013 dataset from Kaggle and organise it
into the folder structure expected by train_model.py.

Requirements
------------
    pip install kaggle
    Place your kaggle.json API token in: C:/Users/<you>/.kaggle/kaggle.json
    (Download it from: https://www.kaggle.com/settings → API → Create New Token)

Usage
-----
    python download_dataset.py [--dest data]
"""

import os
import argparse
import zipfile
import shutil
import csv


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
KAGGLE_DATASET = "msambare/fer2013"


def parse_args():
    p = argparse.ArgumentParser(description="Download & organise FER2013 dataset")
    p.add_argument("--dest", default="data", help="Destination folder (default: data)")
    return p.parse_args()


def download_fer2013(dest: str):
    """Download FER2013 from Kaggle using the kaggle CLI."""
    try:
        import kaggle
    except ImportError:
        print("[Error] kaggle package not found. Run:  pip install kaggle")
        return False

    os.makedirs(dest, exist_ok=True)
    print(f"[Download] Fetching {KAGGLE_DATASET} …")
    os.system(f"kaggle datasets download -d {KAGGLE_DATASET} -p {dest} --unzip")
    return True


def organize_from_csv(dest: str):
    """
    If the dataset was downloaded as a CSV (older Kaggle format),
    convert it to the folder structure:
        dest/train/<emotion>/<idx>.jpg
        dest/test/<emotion>/<idx>.jpg
    """
    csv_path = os.path.join(dest, "fer2013.csv")
    if not os.path.isfile(csv_path):
        print(f"[Info] No CSV found at {csv_path} — assuming folder structure already correct.")
        return

    print(f"[Organize] Converting {csv_path} to folder structure …")

    # Create folders
    for split in ["train", "test"]:
        for emo in EMOTION_LABELS:
            os.makedirs(os.path.join(dest, split, emo), exist_ok=True)

    # Parse CSV
    from PIL import Image
    import numpy as np

    split_map = {"Training": "train", "PublicTest": "test", "PrivateTest": "test"}
    counters  = {"train": {e: 0 for e in EMOTION_LABELS},
                 "test":  {e: 0 for e in EMOTION_LABELS}}

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            emotion_idx = int(row["emotion"])
            emotion     = EMOTION_LABELS[emotion_idx]
            split       = split_map.get(row["Usage"], "train")
            pixels      = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)

            count = counters[split][emotion]
            path  = os.path.join(dest, split, emotion, f"{count:05d}.jpg")
            Image.fromarray(pixels).save(path)
            counters[split][emotion] += 1

    # Summary
    print("\n[Done] Dataset organized:")
    for split in ["train", "test"]:
        total = sum(counters[split].values())
        print(f"  {split:5s}: {total:6d} images")
        for emo in EMOTION_LABELS:
            print(f"         {emo:10s}: {counters[split][emo]:5d}")


def verify_structure(dest: str) -> bool:
    """Check that the expected folder structure exists."""
    ok = True
    for split in ["train", "test"]:
        for emo in EMOTION_LABELS:
            path = os.path.join(dest, split, emo)
            if not os.path.isdir(path):
                print(f"[Missing] {path}")
                ok = False
            else:
                count = len([f for f in os.listdir(path)
                             if f.lower().endswith((".jpg", ".png"))])
                print(f"[OK] {path:40s}  ({count:5d} images)")
    return ok


def main():
    args = parse_args()

    print("=" * 60)
    print("  FER2013 Dataset Downloader & Organizer")
    print("=" * 60)

    # Check if already organized
    print(f"\n[Check] Verifying structure in '{args.dest}' …")
    if verify_structure(args.dest):
        print("\n✅  Dataset already organized — ready to train!")
        return

    # Try downloading
    print("\n[Info] Dataset not found. Attempting Kaggle download …")
    success = download_fer2013(args.dest)

    if success:
        organize_from_csv(args.dest)
        print("\n[Verify] Final check …")
        verify_structure(args.dest)
        print("\n✅  All done! Run:  python train_model.py")
    else:
        print("\n📌  Manual setup instructions:")
        print("   1. Go to https://www.kaggle.com/datasets/msambare/fer2013")
        print("   2. Download fer2013.zip")
        print("   3. Extract the CSV/folders to: data/")
        print("   4. Run this script again, or organise manually as:")
        print("        data/train/<emotion>/*.jpg")
        print("        data/test/<emotion>/*.jpg")


if __name__ == "__main__":
    main()
