"""
Advanced Emotion Detection Model using Pre-trained ONNX FER+ Model
Detects emotions accurately from real faces.
"""

import numpy as np
import cv2
import os
import onnxruntime as ort

# ─────────────────────────────────────────────────────────────
# Wide emotion set (10 classes in UI, we map FER+ to the first 8)
# ─────────────────────────────────────────────────────────────
EMOTIONS = {
    0: {"name": "Angry",    "emoji": "😠", "color": "#FF4444", "description": "Feeling of frustration or rage"},
    1: {"name": "Contempt", "emoji": "😏", "color": "#FF8C00", "description": "Feeling of superiority or disdain"},
    2: {"name": "Disgusted","emoji": "🤢", "color": "#8B4513", "description": "Feeling of revulsion or strong disapproval"},
    3: {"name": "Fearful",  "emoji": "😨", "color": "#9B59B6", "description": "Feeling of dread or apprehension"},
    4: {"name": "Happy",    "emoji": "😄", "color": "#FFD700", "description": "Feeling of joy or contentment"},
    5: {"name": "Neutral",  "emoji": "😐", "color": "#95A5A6", "description": "No strong emotion detected"},
    6: {"name": "Sad",      "emoji": "😢", "color": "#3498DB", "description": "Feeling of sorrow or unhappiness"},
    7: {"name": "Surprised","emoji": "😲", "color": "#FF69B4", "description": "Feeling of astonishment or shock"},
    8: {"name": "Confused", "emoji": "🤔", "color": "#1ABC9C", "description": "Feeling of uncertainty or bewilderment"},
    9: {"name": "Excited",  "emoji": "🤩", "color": "#FF6B35", "description": "Feeling of enthusiasm or eagerness"},
}

NUM_CLASSES = len(EMOTIONS)
IMG_SIZE = 64  # FER+ expects 64x64

# Mapping from FER+ output indices to our UI EMOTIONS indices
# FER+ order: 0: neutral, 1: happiness, 2: surprise, 3: sadness, 4: anger, 5: disgust, 6: fear, 7: contempt
FERPLUS_TO_UI_MAP = {
    0: 5, # neutral -> Neutral
    1: 4, # happiness -> Happy
    2: 7, # surprise -> Surprised
    3: 6, # sadness -> Sad
    4: 0, # anger -> Angry
    5: 2, # disgust -> Disgusted
    6: 3, # fear -> Fearful
    7: 1  # contempt -> Contempt
}

# ─────────────────────────────────────────────────────────────
# Model manager — handles load / inference
# ─────────────────────────────────────────────────────────────
class EmotionDetector:
    def __init__(self, model_path: str = "models/emotion-ferplus-8.onnx"):
        self.model_path = model_path
        
        # Load ONNX model
        if os.path.exists(model_path):
            self.ort_session = ort.InferenceSession(model_path)
            self.input_name = self.ort_session.get_inputs()[0].name
            print(f"[INFO] Loaded real pre-trained ONNX emotion model from {model_path}")
        else:
            print(f"[ERROR] ONNX model not found at {model_path}!")
            self.ort_session = None

        # Load Haar cascades (OpenCV)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # Emotion history for smoothing
        self._history_len = 5
        self._history: list[np.ndarray] = []

    def preprocess_face(self, face_img: np.ndarray) -> np.ndarray:
        """Convert a BGR face crop to a model-ready tensor for FER+ ONNX."""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        
        # FER+ model expects float32 image
        image_data = np.array(resized, dtype=np.float32)
        
        # Shape must be (1, 1, 64, 64)
        tensor = image_data.reshape(1, 1, IMG_SIZE, IMG_SIZE)
        return tensor

    def predict(self, face_img: np.ndarray) -> dict:
        """Returns emotion probabilities for a face crop."""
        if not self.ort_session:
            # Fallback if model fails to load
            dummy_probs = np.zeros(NUM_CLASSES)
            dummy_probs[5] = 1.0 # Neutral
            return self._format_result(dummy_probs)

        tensor = self.preprocess_face(face_img)
        
        # Run inference
        ort_inputs = {self.input_name: tensor}
        logits = self.ort_session.run(None, ort_inputs)[0][0]
        
        # Softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits))
        fer_probs = exp_logits / exp_logits.sum()

        # Map FER+ probabilities (8 classes) to our UI probabilities (10 classes)
        ui_probs = np.zeros(NUM_CLASSES)
        for fer_idx, ui_idx in FERPLUS_TO_UI_MAP.items():
            ui_probs[ui_idx] = fer_probs[fer_idx]
            
        # We leave Confused (8) and Excited (9) as 0, or we could derive them
        # Let's add a slight bump to Excited if Happy + Surprised is high
        if ui_probs[4] > 0.3 and ui_probs[7] > 0.2:
            ui_probs[9] = min(ui_probs[4], ui_probs[7]) * 0.5
            ui_probs /= ui_probs.sum() # renormalize

        # Temporal smoothing
        self._history.append(ui_probs)
        if len(self._history) > self._history_len:
            self._history.pop(0)
        smoothed = np.mean(self._history, axis=0)

        return self._format_result(smoothed)

    def _format_result(self, smoothed: np.ndarray) -> dict:
        top_idx   = int(np.argmax(smoothed))
        top_prob  = float(smoothed[top_idx])

        # Derive secondary emotions above threshold
        secondary = [
            {"emotion": EMOTIONS[i]["name"], "confidence": float(smoothed[i])}
            for i in np.argsort(smoothed)[::-1]
            if i != top_idx and smoothed[i] > 0.05
        ]

        return {
            "primary": {
                "emotion":     EMOTIONS[top_idx]["name"],
                "emoji":       EMOTIONS[top_idx]["emoji"],
                "color":       EMOTIONS[top_idx]["color"],
                "description": EMOTIONS[top_idx]["description"],
                "confidence":  top_prob,
            },
            "secondary": secondary[:3],
            "all_probs":  {EMOTIONS[i]["name"]: float(smoothed[i]) for i in range(NUM_CLASSES)},
        }

    def detect_faces(self, frame: np.ndarray):
        """Returns list of face bounding boxes (x, y, w, h)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Try strict detection first, fall back to looser settings
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=2, minSize=(30, 30)
            )
        return faces if len(faces) > 0 else []

    def analyse_frame(self, frame: np.ndarray) -> dict:
        """Full pipeline: detect faces + predict emotions."""
        faces = self.detect_faces(frame)
        results = []
        annotated = frame.copy()

        for (x, y, w, h) in faces:
            # Expand crop slightly for context to capture full expression
            pad_x = int(0.15 * w)
            pad_y = int(0.15 * h)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(frame.shape[1], x + w + pad_x)
            y2 = min(frame.shape[0], y + h + pad_y)
            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            prediction = self.predict(face_crop)
            emotion    = prediction["primary"]

            # Draw bounding box with emotion colour
            # emotion dict keys: 'emotion', 'emoji', 'color', 'description', 'confidence'
            color_hex = emotion["color"].lstrip("#")
            bgr = tuple(int(color_hex[i:i+2], 16) for i in (4, 2, 0))

            cv2.rectangle(annotated, (x, y), (x + w, y + h), bgr, 2)

            # Confidence bar below the face box
            bar_w = int(w * emotion["confidence"])
            cv2.rectangle(annotated, (x, y + h + 4), (x + bar_w, y + h + 14), bgr, -1)
            cv2.rectangle(annotated, (x, y + h + 4), (x + w,     y + h + 14), bgr, 1)

            # Label — use ASCII only (cv2.putText can't render Unicode/emoji)
            emotion_name = emotion["emotion"]   # <-- correct key
            conf_pct     = emotion["confidence"] * 100
            label        = f"{emotion_name} {conf_pct:.0f}%"
            label_y      = max(20, y - 10)
            cv2.putText(annotated, label, (x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, bgr, 2, cv2.LINE_AA)

            results.append({
                "bbox":       [int(x), int(y), int(w), int(h)],
                "prediction": prediction,
            })

        return {"faces": results, "count": len(results), "frame": annotated}
