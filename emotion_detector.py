"""
emotion_detector.py
-------------------
Core emotion detection module.

Features:
  - Loads trained CNN model + Haar Cascade once at startup
  - Temporal smoothing over a 5-frame sliding window (reduces fear↔sad flickering)
  - Processes every N-th frame for inference (configurable, default=3)
  - Thread-safe prediction caching for smooth high-fps display
"""

import os
import cv2
import numpy as np
from collections import deque

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
IMG_SIZE        = 48          # FER2013 image size
EMOTION_LABELS  = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
SMOOTH_WINDOW   = 7           # frames for temporal smoothing
INFER_EVERY     = 3           # run CNN inference every N frames
CONF_THRESHOLD  = 0.35        # minimum confidence to report a non-neutral emotion

# Default paths (relative to this file's location)
_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH   = os.path.join(_DIR, "models", "emotion_cnn.keras")
DEFAULT_CASCADE_PATH = os.path.join(_DIR, "haarcascades",
                                    "haarcascade_frontalface_default.xml")


# ──────────────────────────────────────────────────────────────────────────────
# EmotionDetector
# ──────────────────────────────────────────────────────────────────────────────
class EmotionDetector:
    """
    Real-time facial emotion detector.

    Usage
    -----
    >>> detector = EmotionDetector()
    >>> emotion, confidence, annotated_frame = detector.detect(frame)
    """

    def __init__(self,
                 model_path: str   = DEFAULT_MODEL_PATH,
                 cascade_path: str = DEFAULT_CASCADE_PATH):

        # ── Load Haar Cascade ──────────────────────────────────────────────
        if not os.path.isfile(cascade_path):
            # Fall back to OpenCV's bundled cascade
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {cascade_path}")

        # ── Load CNN Model ─────────────────────────────────────────────────
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'.\n"
                "Please train first:  python train_model.py"
            )

        # Import TensorFlow lazily to avoid slow startup if not needed
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)

        # ── State ──────────────────────────────────────────────────────────
        self._proba_window: deque = deque(maxlen=SMOOTH_WINDOW)   # sliding window of probability arrays
        self._frame_counter: int  = 0
        self._last_proba: np.ndarray | None = None                # cached for skipped frames
        self._last_emotion: str   = "neutral"
        self._last_confidence: float = 0.0

        print(f"[EmotionDetector] Model loaded: {model_path}")
        print(f"[EmotionDetector] Using cascade: {cascade_path}")

    # ── Public API ──────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> tuple[str, float, np.ndarray]:
        """
        Detect faces in `frame` and classify the dominant emotion.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV capture.

        Returns
        -------
        emotion : str
            Predicted emotion label (e.g. 'happy').
        confidence : float
            Confidence in [0, 1].
        annotated : np.ndarray
            Copy of frame with face bounding box and label drawn.
        """
        self._frame_counter += 1
        annotated = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            return self._last_emotion, self._last_confidence, annotated

        # Use largest face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

        # Run CNN inference every INFER_EVERY frames
        if self._frame_counter % INFER_EVERY == 0 or self._last_proba is None:
            roi = gray[y:y+h, x:x+w]
            roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi_norm    = roi_resized.astype("float32") / 255.0
            roi_input   = roi_norm.reshape(1, IMG_SIZE, IMG_SIZE, 1)

            proba = self.model.predict(roi_input, verbose=0)[0]
            self._last_proba = proba
        else:
            proba = self._last_proba

        # ── Temporal smoothing ─────────────────────────────────────────────
        self._proba_window.append(proba)
        smooth_proba = np.mean(self._proba_window, axis=0)

        predicted_idx = int(np.argmax(smooth_proba))
        confidence    = float(smooth_proba[predicted_idx])

        # Fall back to neutral if confidence is too low
        if confidence < CONF_THRESHOLD:
            emotion = "neutral"
            confidence = float(smooth_proba[EMOTION_LABELS.index("neutral")])
        else:
            emotion = EMOTION_LABELS[predicted_idx]

        self._last_emotion    = emotion
        self._last_confidence = confidence

        # ── Draw annotations ───────────────────────────────────────────────
        annotated = self._draw(annotated, x, y, w, h, emotion, confidence, smooth_proba)

        return emotion, confidence, annotated

    def reset(self):
        """Clear sliding window and cached state."""
        self._proba_window.clear()
        self._last_proba      = None
        self._last_emotion    = "neutral"
        self._last_confidence = 0.0
        self._frame_counter   = 0

    # ── Private helpers ─────────────────────────────────────────────────────

    def _draw(self, frame, x, y, w, h, emotion, confidence, smooth_proba):
        """Draw bounding box and labels on frame."""
        # Color per emotion
        COLOR = {
            "angry":    (60,  60, 220),   # Red
            "disgust":  (60, 180,  60),   # Green
            "fear":     (180, 60, 180),   # Purple
            "happy":    (60, 220, 220),   # Cyan/Gold
            "neutral":  (160, 160, 160),  # Grey
            "sad":      (220, 140,  60),  # Blue-ish
            "surprise": (60, 140, 220),   # Orange
        }
        color = COLOR.get(emotion, (200, 200, 200))

        # Bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Rounded label background
        label = f"{emotion.upper()}  {confidence*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x, y - th - 12), (x + tw + 10, y), color, -1)
        cv2.putText(frame, label, (x + 5, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Mini probability bar chart (bottom of face box)
        bar_x, bar_y = x, y + h + 8
        bar_w_max    = w
        bar_h        = 10
        gap          = 2
        for i, (lbl, p) in enumerate(zip(EMOTION_LABELS, smooth_proba)):
            bw = int(p * bar_w_max)
            cv2.rectangle(frame,
                          (bar_x, bar_y + i * (bar_h + gap)),
                          (bar_x + bw, bar_y + i * (bar_h + gap) + bar_h),
                          COLOR.get(lbl, (200, 200, 200)), -1)
            cv2.putText(frame, lbl[:3],
                        (bar_x + bar_w_max + 4, bar_y + i * (bar_h + gap) + bar_h - 1),
                        cv2.FONT_HERSHEY_PLAIN, 0.7, (200, 200, 200), 1)

        return frame
