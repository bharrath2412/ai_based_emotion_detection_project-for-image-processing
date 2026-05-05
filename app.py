"""
Advanced Emotion Detection – FastAPI Backend
=============================================
WebSocket-based real-time frame analysis + REST endpoints.
"""

import base64
import io
import json
import time
import asyncio
import threading
from collections import deque
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

# Import emotion detector
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from emotion_model import EmotionDetector, EMOTIONS, NUM_CLASSES

# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Advanced Emotion Detection API",
    description="Real-time facial emotion detection with 10-class CNN",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# Global state
# ─────────────────────────────────────────────────────────────
detector: Optional[EmotionDetector] = None
session_stats = {
    "total_frames":   0,
    "total_faces":    0,
    "emotion_counts": {e["name"]: 0 for e in EMOTIONS.values()},
    "start_time":     time.time(),
    "history":        deque(maxlen=500),  # last 500 detections
}
active_connections: list[WebSocket] = []

# ─────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global detector
    print("[startup] Loading emotion detector …")
    detector = EmotionDetector(model_path="models/emotion-ferplus-8.onnx")
    print("[startup] Ready.")


# ─────────────────────────────────────────────────────────────
# Static frontend
# ─────────────────────────────────────────────────────────────
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    # Serve the whole frontend directory as static files at root /
    app.mount("/css", StaticFiles(directory=os.path.join(frontend_path, "css")), name="css")
    app.mount("/js",  StaticFiles(directory=os.path.join(frontend_path, "js")),  name="js")
    app.mount("/assets", StaticFiles(directory=os.path.join(frontend_path, "assets")), name="assets")



@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Emotion Detector API is running</h1>")


# ─────────────────────────────────────────────────────────────
# REST endpoints
# ─────────────────────────────────────────────────────────────
@app.get("/api/emotions")
async def list_emotions():
    """Return all supported emotion classes."""
    return {"emotions": EMOTIONS, "count": NUM_CLASSES}


@app.get("/api/stats")
async def get_stats():
    """Return session analytics."""
    elapsed = time.time() - session_stats["start_time"]
    fps_avg = session_stats["total_frames"] / max(elapsed, 1)
    history_list = list(session_stats["history"])
    return {
        "total_frames":   session_stats["total_frames"],
        "total_faces":    session_stats["total_faces"],
        "emotion_counts": session_stats["emotion_counts"],
        "session_seconds": round(elapsed, 1),
        "avg_fps":        round(fps_avg, 2),
        "history":        history_list[-50:],  # last 50 for chart
    }


@app.post("/api/reset-stats")
async def reset_stats():
    session_stats["total_frames"]   = 0
    session_stats["total_faces"]    = 0
    session_stats["emotion_counts"] = {e["name"]: 0 for e in EMOTIONS.values()}
    session_stats["start_time"]     = time.time()
    session_stats["history"].clear()
    return {"status": "reset"}


@app.post("/api/analyse-image")
async def analyse_image(file: UploadFile = File(...)):
    """Analyse a single uploaded image file."""
    if detector is None:
        raise HTTPException(503, "Detector not ready")

    contents = await file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode image")

    result = detector.analyse_frame(frame)
    # Encode annotated frame
    _, buf = cv2.imencode(".jpg", result["frame"], [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf).decode()

    return {
        "faces":         result["faces"],
        "count":         result["count"],
        "annotated_img": f"data:image/jpeg;base64,{img_b64}",
    }


# ─────────────────────────────────────────────────────────────
# WebSocket endpoint  (real-time webcam frames)
# ─────────────────────────────────────────────────────────────
@app.websocket("/ws/emotion")
async def websocket_emotion(ws: WebSocket):
    await ws.accept()
    active_connections.append(ws)
    client_addr = ws.client
    print(f"[ws] Connected: {client_addr}")

    try:
        while True:
            # Receive JSON message with base64 frame
            raw = await ws.receive_text()
            payload = json.loads(raw)

            msg_type = payload.get("type", "frame")

            if msg_type == "frame":
                b64_data = payload.get("data", "")
                if not b64_data:
                    continue

                # Decode base64 → OpenCV frame
                try:
                    header, encoded = b64_data.split(",", 1) if "," in b64_data else ("", b64_data)
                    img_bytes = base64.b64decode(encoded)
                    nparr     = np.frombuffer(img_bytes, np.uint8)
                    frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except Exception:
                    await ws.send_json({"type": "error", "message": "Invalid frame"})
                    continue

                if frame is None:
                    continue

                # Run detection
                t0     = time.perf_counter()
                result = detector.analyse_frame(frame)
                latency = (time.perf_counter() - t0) * 1000  # ms

                # Update session stats
                session_stats["total_frames"] += 1
                session_stats["total_faces"]  += result["count"]
                for face in result["faces"]:
                    emo = face["prediction"]["primary"]["emotion"]
                    session_stats["emotion_counts"][emo] = \
                        session_stats["emotion_counts"].get(emo, 0) + 1
                    session_stats["history"].append({
                        "emotion":    emo,
                        "confidence": face["prediction"]["primary"]["confidence"],
                        "timestamp":  time.time(),
                    })

                # Build annotated JPEG
                _, buf = cv2.imencode(".jpg", result["frame"],
                                      [cv2.IMWRITE_JPEG_QUALITY, 75])
                annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

                response = {
                    "type":          "result",
                    "faces":         result["faces"],
                    "count":         result["count"],
                    "latency_ms":    round(latency, 1),
                    "annotated_img": annotated_b64,
                    "frame_count":   session_stats["total_frames"],
                    "emotion_counts":session_stats["emotion_counts"],
                }
                await ws.send_json(response)

            elif msg_type == "ping":
                await ws.send_json({"type": "pong", "ts": time.time()})

    except WebSocketDisconnect:
        print(f"[ws] Disconnected: {client_addr}")
    except Exception as e:
        print(f"[ws] Error: {e}")
    finally:
        if ws in active_connections:
            active_connections.remove(ws)


# ─────────────────────────────────────────────────────────────
# Run directly
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False, workers=1)
