# 🎵 Emotion-Based Song Recommendation System

A complete real-time pipeline that uses your webcam to detect facial emotions using a deep learning CNN, then instantly recommends mood-matched songs — with no manual input required.

---

## 📁 Project Structure

```
EmotionSongRecommender/
├── app.py                  ← Main application (run this)
├── train_model.py          ← CNN training script
├── emotion_detector.py     ← Core detection module
├── song_database.py        ← Curated song map (7 emotions × 12 songs)
├── evaluate_model.py       ← Evaluation + confusion matrix
├── download_dataset.py     ← Kaggle FER2013 downloader helper
├── requirements.txt
├── models/                 ← Trained model saved here
├── haarcascades/           ← Haar cascade (auto-downloaded from OpenCV)
└── data/
    ├── train/<emotion>/*.jpg
    └── test/<emotion>/*.jpg
```

---

## 🚀 Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Get the FER2013 Dataset

**Option A — Automatic (Kaggle API):**
```bash
# 1. Get your API token: kaggle.com → Settings → API → Create New Token
# 2. Place kaggle.json at: C:\Users\<you>\.kaggle\kaggle.json
pip install kaggle
python download_dataset.py
```

**Option B — Manual:**
1. Download from [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Extract so your folder looks like:
   ```
   data/train/happy/*.jpg
   data/train/sad/*.jpg
   ...
   data/test/happy/*.jpg
   ```

### Step 3 — Train the Model

```bash
python train_model.py
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 60 | Training epochs |
| `--batch` | 64 | Batch size |
| `--data` | `data/` | Dataset root |
| `--lr` | 0.001 | Initial learning rate |

Training takes **~2–4 hours on GPU** or **~8–12 hours on CPU**.  
The best model is saved to `models/emotion_cnn.keras`.

### Step 4 — Launch the App

```bash
python app.py
```

Press **▶ Start Camera** to begin real-time emotion detection.

---

## 🧠 Model Architecture

```
Input: 48×48 grayscale image

Block 1: Conv2D(64) × 2 → BatchNorm → ReLU → MaxPool → Dropout(0.25)
Block 2: Conv2D(128) × 2 → BatchNorm → ReLU → MaxPool → Dropout(0.25)
Block 3: Conv2D(256) × 2 → BatchNorm → ReLU → MaxPool → Dropout(0.40)
Block 4: Conv2D(512) × 2 → BatchNorm → ReLU → GlobalAvgPool → Dropout(0.50)
Head:    Dense(512) → Dropout(0.50) → Dense(7, softmax)
```

**Expected accuracy:** ~65–70% on FER2013 test set  
(State-of-art for simple CNN — dataset itself has ~65% human agreement)

---

## 🎯 Optimizations

### Fear ↔ Sad Confusion Fix
These two emotions share overlapping facial features. Addressed with:
- **Label smoothing (ε = 0.1)** — prevents overconfident wrong predictions
- **Temporal smoothing** — 7-frame sliding window averages probabilities
- **Confidence threshold (0.35)** — falls back to `neutral` when uncertain

### Real-time Performance
- Haar Cascade for face detection (lightweight, < 1ms per frame)
- CNN inference runs every **3rd frame** — display stays at full 30fps
- Prediction caching for skipped frames
- Threaded capture loop — UI never freezes

### Class Imbalance (FER2013)
FER2013 has very few `disgust` samples. Fixed with:
- `sklearn.utils.compute_class_weight("balanced", ...)` applied to loss

---

## 📊 Evaluating the Model

```bash
python evaluate_model.py
```

Generates `models/evaluation_report.png` with:
- Raw + normalised confusion matrices
- Per-class F1 score bar chart
- Test set distribution

---

## 🎵 Supported Emotions & Song Styles

| Emotion | Vibe | Example |
|---------|------|---------|
| 😊 Happy | Upbeat, pop, dance | *Happy* — Pharrell Williams |
| 😢 Sad | Melancholic, slow | *Fix You* — Coldplay |
| 😠 Angry | Metal, hard rock | *Break Stuff* — Limp Bizkit |
| 😐 Neutral | Lo-fi, ambient, chill | *Experience* — Einaudi |
| 😲 Surprise | Energetic, explosive | *Bohemian Rhapsody* — Queen |
| 😨 Fear | Calming, ambient | *Weightless* — Marconi Union |
| 🤢 Disgust | Dark, indie, grunge | *Creep* — Radiohead |

Each emotion has **12 curated tracks**. The app shows 5 shuffled picks.  
Click **🔀 Shuffle** to get a fresh selection anytime.

---

## 🛠 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Model not found` | Run `python train_model.py` first |
| `Camera not found` | Check USB webcam is connected and not in use |
| Very slow inference | Reduce `--batch` or use a GPU |
| Low accuracy | Train for more epochs with `--epochs 80` |
| Import errors | Run `pip install -r requirements.txt` |

---

## 📦 Dependencies

```
tensorflow >= 2.13
opencv-python >= 4.8
numpy >= 1.24
Pillow >= 10.0
scikit-learn >= 1.3
matplotlib >= 3.7
seaborn >= 0.12
tqdm >= 4.65
```

---

## 🎓 Dataset

**FER2013** — Facial Expression Recognition 2013  
- ~35,000 48×48 grayscale images  
- 7 emotion classes  
- Source: [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)  
- Originally from: Goodfellow et al., 2013 ICML Workshop

---

*Built with TensorFlow/Keras · OpenCV · Tkinter*
