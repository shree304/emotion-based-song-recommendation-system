"""
app.py
------
Emotion-Based Song Recommendation System — Main Tkinter GUI

Real-time pipeline:
  Webcam → Haar Cascade Face Detection → CNN Emotion Classification
        → Temporal Smoothing → Song Recommendation

Features:
  • Dark glassmorphism UI with emotion-reactive color theming
  • Live webcam feed with annotated bounding box and probability bars
  • Confidence meter that fills / animates in real-time
  • Song list that auto-refreshes when emotion changes (with fade animation)
  • Threaded capture loop so the UI never freezes
  • Manual refresh button for song shuffle
"""

import os
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageFont

# ── Project imports ────────────────────────────────────────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

from song_database import (
    get_recommendations, EMOTION_EMOJI, EMOTION_COLOR
)

# ──────────────────────────────────────────────────────────────────────────────
# Constants & Theme
# ──────────────────────────────────────────────────────────────────────────────
WIN_W, WIN_H     = 1200, 720
CAM_W, CAM_H     = 640, 480
PANEL_W          = WIN_W - CAM_W         # 560 px

FONT_FAMILY      = "Segoe UI"

THEME = {
    "bg_dark":    "#0d0f1a",
    "bg_card":    "#161929",
    "bg_card2":   "#1e2235",
    "accent":     "#7c5cbf",
    "text_main":  "#e8eaf6",
    "text_sub":   "#9e9eb8",
    "border":     "#2a2d45",
    "success":    "#2ecc71",
    "danger":     "#e74c3c",
}

EMOTION_EMOJIS = EMOTION_EMOJI      # from song_database
EMOTION_COLORS = {                  # accent colours per emotion (brighter for UI)
    "happy":    "#FFD700",
    "sad":      "#5dade2",
    "angry":    "#e74c3c",
    "neutral":  "#aab7b8",
    "surprise": "#f39c12",
    "fear":     "#af7ac5",
    "disgust":  "#52be80",
}


# ──────────────────────────────────────────────────────────────────────────────
# Helper: draw rounded-rectangle on Canvas
# ──────────────────────────────────────────────────────────────────────────────
def round_rect(canvas, x1, y1, x2, y2, radius=20, **kwargs):
    """Draw a rounded rectangle on a Tkinter Canvas."""
    pts = [
        x1+radius, y1,
        x2-radius, y1,
        x2, y1,
        x2, y1+radius,
        x2, y2-radius,
        x2, y2,
        x2-radius, y2,
        x1+radius, y2,
        x1, y2,
        x1, y2-radius,
        x1, y1+radius,
        x1, y1,
        x1+radius, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


# ──────────────────────────────────────────────────────────────────────────────
# EmotionApp
# ──────────────────────────────────────────────────────────────────────────────
class EmotionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🎵 Emotion Song Recommender")
        self.root.geometry(f"{WIN_W}x{WIN_H}")
        self.root.resizable(False, False)
        self.root.configure(bg=THEME["bg_dark"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── State ──────────────────────────────────────────────────────────
        self._running         = False
        self._cap             = None
        self._detector        = None
        self._capture_thread  = None
        self._frame_lock      = threading.Lock()
        self._current_frame   = None
        self._current_emotion = "neutral"
        self._current_conf    = 0.0
        self._last_emotion    = None          # track emotion changes
        self._songs           = []
        self._conf_target     = 0.0
        self._conf_displayed  = 0.0
        self._song_fade_step  = 0

        # ── Build UI ───────────────────────────────────────────────────────
        self._build_ui()
        self._animate_conf()                  # start confidence animation loop
        self._update_display()                # start display refresh loop

    # ══════════════════════════════════════════════════════════════════════════
    # UI Construction
    # ══════════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=THEME["bg_dark"], height=54)
        hdr.pack(fill="x", pady=(0, 0))
        hdr.pack_propagate(False)

        tk.Label(hdr, text="🎵  Emotion Song Recommender",
                 font=(FONT_FAMILY, 16, "bold"),
                 fg=THEME["text_main"], bg=THEME["bg_dark"]).pack(side="left", padx=20, pady=12)

        tk.Label(hdr, text="Real-time emotion → music",
                 font=(FONT_FAMILY, 10),
                 fg=THEME["text_sub"], bg=THEME["bg_dark"]).pack(side="left", padx=0, pady=12)

        # Separator line
        sep = tk.Frame(self.root, bg=THEME["border"], height=1)
        sep.pack(fill="x")

        # Main content area
        content = tk.Frame(self.root, bg=THEME["bg_dark"])
        content.pack(fill="both", expand=True)

        # Left: webcam
        self._build_cam_panel(content)

        # Right: emotion + songs
        self._build_info_panel(content)

        # Bottom bar
        self._build_bottom_bar()

    # ── Camera panel ──────────────────────────────────────────────────────
    def _build_cam_panel(self, parent):
        left = tk.Frame(parent, bg=THEME["bg_dark"], width=CAM_W + 2)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        # Label frame for webcam canvas
        cam_frame = tk.Frame(left, bg=THEME["border"], bd=0)
        cam_frame.pack(padx=10, pady=10)

        self._cam_canvas = tk.Canvas(cam_frame,
                                     width=CAM_W, height=CAM_H,
                                     bg="#050508", highlightthickness=0)
        self._cam_canvas.pack()

        # Placeholder text
        self._cam_placeholder = self._cam_canvas.create_text(
            CAM_W // 2, CAM_H // 2,
            text="📷\n\nPress  ▶ Start  to begin\nreal-time detection",
            fill=THEME["text_sub"], font=(FONT_FAMILY, 13), justify="center"
        )

    # ── Info panel ────────────────────────────────────────────────────────
    def _build_info_panel(self, parent):
        right = tk.Frame(parent, bg=THEME["bg_dark"])
        right.pack(side="right", fill="both", expand=True, padx=(0, 10))

        # ── Emotion card ──────────────────────────────────────────────────
        emo_card = tk.Frame(right, bg=THEME["bg_card"], bd=0,
                            highlightthickness=1, highlightbackground=THEME["border"])
        emo_card.pack(fill="x", padx=10, pady=(12, 6))

        # Emoji + emotion name
        top_row = tk.Frame(emo_card, bg=THEME["bg_card"])
        top_row.pack(fill="x", padx=16, pady=(14, 4))

        self._emo_emoji_lbl = tk.Label(top_row, text="😐",
                                       font=(FONT_FAMILY, 42),
                                       bg=THEME["bg_card"], fg=THEME["text_main"])
        self._emo_emoji_lbl.pack(side="left")

        emo_text_col = tk.Frame(top_row, bg=THEME["bg_card"])
        emo_text_col.pack(side="left", padx=14)

        tk.Label(emo_text_col, text="DETECTED EMOTION",
                 font=(FONT_FAMILY, 8, "bold"),
                 fg=THEME["text_sub"], bg=THEME["bg_card"]).pack(anchor="w")

        self._emo_name_lbl = tk.Label(emo_text_col, text="Neutral",
                                      font=(FONT_FAMILY, 24, "bold"),
                                      fg=THEME["text_main"], bg=THEME["bg_card"])
        self._emo_name_lbl.pack(anchor="w")

        self._conf_pct_lbl = tk.Label(emo_text_col, text="Confidence: —",
                                      font=(FONT_FAMILY, 10),
                                      fg=THEME["text_sub"], bg=THEME["bg_card"])
        self._conf_pct_lbl.pack(anchor="w")

        # Confidence bar track
        bar_row = tk.Frame(emo_card, bg=THEME["bg_card"])
        bar_row.pack(fill="x", padx=16, pady=(4, 14))

        tk.Label(bar_row, text="Confidence",
                 font=(FONT_FAMILY, 9), fg=THEME["text_sub"],
                 bg=THEME["bg_card"]).pack(anchor="w")

        self._conf_track = tk.Canvas(bar_row, height=14, bg=THEME["bg_card2"],
                                     highlightthickness=0)
        self._conf_track.pack(fill="x", pady=(3, 0))

        self._conf_bar_id  = None
        self._conf_bar_col = EMOTION_COLORS["neutral"]

        self.root.update_idletasks()

        # ── Songs card ────────────────────────────────────────────────────
        songs_header = tk.Frame(right, bg=THEME["bg_dark"])
        songs_header.pack(fill="x", padx=10, pady=(4, 0))

        tk.Label(songs_header, text="🎧  Songs for Your Mood",
                 font=(FONT_FAMILY, 12, "bold"),
                 fg=THEME["text_main"], bg=THEME["bg_dark"]).pack(side="left")

        self._refresh_btn = tk.Button(songs_header, text="🔀 Shuffle",
                                      font=(FONT_FAMILY, 9),
                                      bg=THEME["bg_card2"], fg=THEME["text_sub"],
                                      activebackground=THEME["accent"],
                                      activeforeground="white",
                                      bd=0, padx=8, pady=3, cursor="hand2",
                                      command=self._refresh_songs)
        self._refresh_btn.pack(side="right")

        self._songs_frame = tk.Frame(right, bg=THEME["bg_dark"])
        self._songs_frame.pack(fill="both", expand=True, padx=10, pady=(6, 0))

        # Build initial song rows
        self._song_rows = []
        for i in range(5):
            row = self._make_song_row(self._songs_frame, i)
            self._song_rows.append(row)

        self._update_songs_ui(get_recommendations("neutral"))

    # ── Individual song row widget ─────────────────────────────────────────
    def _make_song_row(self, parent, idx):
        card = tk.Frame(parent, bg=THEME["bg_card"],
                        highlightthickness=1, highlightbackground=THEME["border"])
        card.pack(fill="x", pady=3)

        # Number badge
        badge = tk.Label(card, text=f"{idx+1}",
                         font=(FONT_FAMILY, 10, "bold"),
                         bg=THEME["accent"], fg="white",
                         width=2, padx=4, pady=6)
        badge.pack(side="left")

        info = tk.Frame(card, bg=THEME["bg_card"])
        info.pack(side="left", fill="both", expand=True, padx=10, pady=6)

        title_lbl = tk.Label(info, text="—",
                             font=(FONT_FAMILY, 11, "bold"),
                             fg=THEME["text_main"], bg=THEME["bg_card"],
                             anchor="w")
        title_lbl.pack(fill="x")

        meta_lbl = tk.Label(info, text="",
                            font=(FONT_FAMILY, 9),
                            fg=THEME["text_sub"], bg=THEME["bg_card"],
                            anchor="w")
        meta_lbl.pack(fill="x")

        vibe_lbl = tk.Label(card, text="",
                            font=(FONT_FAMILY, 8, "italic"),
                            fg=THEME["accent"], bg=THEME["bg_card"],
                            padx=10)
        vibe_lbl.pack(side="right")

        return {"card": card, "badge": badge,
                "title": title_lbl, "meta": meta_lbl, "vibe": vibe_lbl}

    # ── Bottom controls bar ────────────────────────────────────────────────
    def _build_bottom_bar(self):
        bar = tk.Frame(self.root, bg=THEME["bg_card"], height=52)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        sep = tk.Frame(bar, bg=THEME["border"], height=1)
        sep.pack(fill="x")

        btn_frame = tk.Frame(bar, bg=THEME["bg_card"])
        btn_frame.pack(expand=True)

        self._start_btn = tk.Button(btn_frame, text="▶  Start Camera",
                                    font=(FONT_FAMILY, 10, "bold"),
                                    bg="#27ae60", fg="white",
                                    activebackground="#2ecc71",
                                    activeforeground="white",
                                    bd=0, padx=16, pady=8, cursor="hand2",
                                    command=self._start)
        self._start_btn.pack(side="left", padx=8, pady=8)

        self._stop_btn = tk.Button(btn_frame, text="⏹  Stop",
                                   font=(FONT_FAMILY, 10, "bold"),
                                   bg="#c0392b", fg="white",
                                   activebackground="#e74c3c",
                                   activeforeground="white",
                                   bd=0, padx=16, pady=8, cursor="hand2",
                                   state="disabled",
                                   command=self._stop)
        self._stop_btn.pack(side="left", padx=4, pady=8)

        # Status label
        self._status_lbl = tk.Label(btn_frame,
                                    text="⚪  Camera not started",
                                    font=(FONT_FAMILY, 9),
                                    fg=THEME["text_sub"], bg=THEME["bg_card"])
        self._status_lbl.pack(side="left", padx=20)

        # FPS counter
        self._fps_lbl = tk.Label(btn_frame, text="",
                                 font=(FONT_FAMILY, 9),
                                 fg=THEME["text_sub"], bg=THEME["bg_card"])
        self._fps_lbl.pack(side="right", padx=16)

    # ══════════════════════════════════════════════════════════════════════════
    # Camera Control
    # ══════════════════════════════════════════════════════════════════════════
    def _start(self):
        # Lazy-load detector only when user clicks Start
        if self._detector is None:
            self._set_status("⏳  Loading model…", "#f39c12")
            self.root.update_idletasks()
            try:
                from emotion_detector import EmotionDetector
                self._detector = EmotionDetector()
            except FileNotFoundError as e:
                messagebox.showerror("Model Not Found",
                                     str(e) + "\n\nRun:  python train_model.py")
                self._set_status("❌  Model not found", THEME["danger"])
                return
            except Exception as e:
                messagebox.showerror("Error", str(e))
                self._set_status("❌  Error loading model", THEME["danger"])
                return

        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Camera Error",
                                 "Could not open webcam.\n"
                                 "Make sure a camera is connected and not in use by another app.")
            self._set_status("❌  Camera not found", THEME["danger"])
            return

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        self._running = True
        self._start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._set_status("🟢  Running — looking at your face…", THEME["success"])

        # Remove placeholder text
        self._cam_canvas.delete(self._cam_placeholder)

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

    def _stop(self):
        self._running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        if self._detector:
            self._detector.reset()

        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._set_status("⚪  Camera stopped", THEME["text_sub"])

        # Reset webcam canvas
        self._cam_canvas.delete("all")
        self._cam_placeholder = self._cam_canvas.create_text(
            CAM_W // 2, CAM_H // 2,
            text="📷\n\nPress  ▶ Start  to begin\nreal-time detection",
            fill=THEME["text_sub"], font=(FONT_FAMILY, 13), justify="center"
        )
        self._current_emotion = "neutral"
        self._current_conf    = 0.0

    def _on_close(self):
        self._stop()
        self.root.destroy()

    # ══════════════════════════════════════════════════════════════════════════
    # Capture Thread
    # ══════════════════════════════════════════════════════════════════════════
    def _capture_loop(self):
        fps_counter = deque(maxlen=30)
        while self._running:
            t0 = time.perf_counter()

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Run detection
            emotion, confidence, annotated = self._detector.detect(frame)

            # Update shared state (thread-safe)
            with self._frame_lock:
                self._current_frame   = annotated.copy()
                self._current_emotion = emotion
                self._current_conf    = confidence
                self._conf_target     = confidence

            # FPS tracking
            fps_counter.append(time.perf_counter() - t0)

        # Update FPS label (schedule on main thread)
        if fps_counter:
            fps = 1.0 / (sum(fps_counter) / len(fps_counter))
            self.root.after(0, lambda: self._fps_lbl.config(
                text=f"FPS: {fps:.0f}"))

    # ══════════════════════════════════════════════════════════════════════════
    # Display Update Loop  (runs on main thread via after())
    # ══════════════════════════════════════════════════════════════════════════
    def _update_display(self):
        """Refresh webcam canvas and emotion panel — called every 33 ms (~30 fps)."""
        with self._frame_lock:
            frame   = self._current_frame
            emotion = self._current_emotion
            conf    = self._current_conf

        # ── Update webcam canvas ───────────────────────────────────────────
        if frame is not None:
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb).resize((CAM_W, CAM_H), Image.LANCZOS)
            photo = ImageTk.PhotoImage(image=img)
            self._cam_canvas.create_image(0, 0, anchor="nw", image=photo)
            self._cam_canvas._photo = photo   # keep reference

        # ── Update emotion panel ───────────────────────────────────────────
        emoji = EMOTION_EMOJIS.get(emotion, "😐")
        color = EMOTION_COLORS.get(emotion, THEME["text_main"])

        self._emo_emoji_lbl.config(text=emoji)
        self._emo_name_lbl.config(text=emotion.capitalize(), fg=color)
        self._conf_pct_lbl.config(text=f"Confidence: {conf*100:.1f}%")

        # ── Update confidence bar ──────────────────────────────────────────
        self._conf_bar_col = color
        self._draw_conf_bar(conf)

        # ── Update songs if emotion changed ───────────────────────────────
        if emotion != self._last_emotion:
            self._last_emotion = emotion
            self._songs = get_recommendations(emotion, count=5)
            self._update_songs_ui(self._songs, color)

        # Schedule next update
        self.root.after(33, self._update_display)

    # ── Confidence bar drawing ─────────────────────────────────────────────
    def _draw_conf_bar(self, value: float):
        self._conf_track.update_idletasks()
        total_w = self._conf_track.winfo_width()
        if total_w < 2:
            return
        fill_w = max(4, int(value * total_w))
        h = 14
        self._conf_track.delete("all")
        # Track BG
        self._conf_track.create_rectangle(0, 0, total_w, h,
                                          fill=THEME["bg_card2"], outline="")
        # Fill bar
        self._conf_track.create_rectangle(0, 0, fill_w, h,
                                          fill=self._conf_bar_col, outline="")

    # ── Confidence animation ───────────────────────────────────────────────
    def _animate_conf(self):
        """Smoothly animate confidence bar toward target."""
        delta = self._conf_target - self._conf_displayed
        self._conf_displayed += delta * 0.18   # easing factor
        self.root.after(50, self._animate_conf)

    # ── Song list update ───────────────────────────────────────────────────
    def _update_songs_ui(self, songs: list, accent_color: str = None):
        color = accent_color or THEME["accent"]
        for i, row in enumerate(self._song_rows):
            if i < len(songs):
                s = songs[i]
                row["card"].config(highlightbackground=THEME["border"])
                row["badge"].config(bg=color, text=str(i+1))
                row["title"].config(text=s["title"])
                row["meta"].config(text=f'{s["artist"]}  ·  {s["genre"]}')
                row["vibe"].config(text=s["vibe"], fg=color)
            else:
                row["title"].config(text="—")
                row["meta"].config(text="")
                row["vibe"].config(text="")

    def _refresh_songs(self):
        """Shuffle and show new songs for current emotion."""
        self._songs = get_recommendations(self._current_emotion, count=5)
        color = EMOTION_COLORS.get(self._current_emotion, THEME["accent"])
        self._update_songs_ui(self._songs, color)

    # ── Status bar helper ──────────────────────────────────────────────────
    def _set_status(self, text: str, color: str = None):
        kw = {"text": text}
        if color:
            kw["fg"] = color
        self._status_lbl.config(**kw)


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # If on Windows, ensure the window is attached to the interactive 'Default' desktop
    if sys.platform == "win32":
        try:
            import ctypes
            GENERIC_ALL = 0x10000000
            hDesk = ctypes.windll.user32.OpenDesktopW("Default", 0, False, GENERIC_ALL)
            if hDesk:
                ctypes.windll.user32.SetThreadDesktop(hDesk)
        except Exception:
            pass

        # High-DPI awareness (Windows)
        try:
            from ctypes import windll
            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    root = tk.Tk()

    # Set app icon (optional — won't crash if missing)
    try:
        root.iconbitmap(os.path.join(_DIR, "assets", "icon.ico"))
    except Exception:
        pass

    app = EmotionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
