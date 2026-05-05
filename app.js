/* ═══════════════════════════════════════════════════════════════
   EmotiSense AI — Frontend Application
   Real-time WebSocket emotion detection + analytics
═══════════════════════════════════════════════════════════════ */
"use strict";

const WS_URL   = "ws://localhost:8000/ws/emotion";
const API_URL  = "http://localhost:8000/api";
const FPS_CAP  = 10; // max frames/sec sent to backend

// Emotion colour map
const EMOTION_COLORS = {
  "Angry":    "#ef4444", "Contempt":  "#f97316",
  "Disgusted":"#92400e", "Fearful":   "#a855f7",
  "Happy":    "#ffd700", "Neutral":   "#6b7280",
  "Sad":      "#3b82f6", "Surprised": "#ec4899",
  "Confused": "#14b8a6", "Excited":   "#ff6b35",
};
const EMOTION_EMOJIS = {
  "Angry":"😠","Contempt":"😏","Disgusted":"🤢","Fearful":"😨",
  "Happy":"😄","Neutral":"😐","Sad":"😢","Surprised":"😲",
  "Confused":"🤔","Excited":"🤩",
};

/* ── State ───────────────────────────────────────────────────── */
let ws          = null;
let stream      = null;
let capturing   = false;
let mirrored    = false;
let lastSent    = 0;
let frameCount  = 0;
let fpsCounter  = 0;
let fpsTimer    = Date.now();
let sessionStart= Date.now();
let emotionHistory = [];      // [{emotion, confidence, ts}]
let emotionCounts  = {};      // aggregated by JS as backup
let lastResult     = null;

/* ── DOM refs ────────────────────────────────────────────────── */
const video        = document.getElementById("videoFeed");
const canvas       = document.getElementById("renderCanvas");
const captureCanvas= document.getElementById("captureCanvas");
const overlay      = document.getElementById("cameraOverlay");
const scanLine     = document.getElementById("scanLine");
const btnStart     = document.getElementById("btnStart");
const btnMirror    = document.getElementById("btnMirror");
const btnSnapshot  = document.getElementById("btnSnapshot");
const btnFullscreen= document.getElementById("btnFullscreen");
const btnStats     = document.getElementById("btnStats");
const btnUpload    = document.getElementById("btnUpload");
const btnResetStats= document.getElementById("btnResetStats");
const liveIndicator= document.getElementById("liveIndicator");
const fpsDisplay   = document.getElementById("fpsDisplay");
const latDisplay   = document.getElementById("latencyDisplay");
const chipFaces    = document.getElementById("chipFaces");
const chipFrames   = document.getElementById("chipFrames");
const chipSession  = document.getElementById("chipSession");
const uploadModal  = document.getElementById("uploadModal");
const statsModal   = document.getElementById("statsModal");

/* ══════════════════════════════════════════════════════════════
   INIT
══════════════════════════════════════════════════════════════ */
window.addEventListener("DOMContentLoaded", () => {
  buildAllEmotionBars();
  buildEmotionTable();
  startSessionTimer();
  setupUpload();

  btnStart.addEventListener("click", toggleCamera);
  btnMirror.addEventListener("click", () => {
    mirrored = !mirrored;
    video.classList.toggle("mirrored", mirrored);
  });
  btnSnapshot.addEventListener("click", takeSnapshot);
  btnFullscreen.addEventListener("click", toggleFullscreen);
  btnStats.addEventListener("click", openStats);
  btnUpload.addEventListener("click", () => { uploadModal.style.display = "flex"; });
  document.getElementById("modalClose").addEventListener("click", () => { uploadModal.style.display = "none"; });
  document.getElementById("statsClose").addEventListener("click", () => { statsModal.style.display = "none"; });
  btnResetStats.addEventListener("click", resetStats);

  // Close modals on overlay click
  [uploadModal, statsModal].forEach(m => m.addEventListener("click", e => {
    if (e.target === m) m.style.display = "none";
  }));
});

/* ══════════════════════════════════════════════════════════════
   CAMERA
══════════════════════════════════════════════════════════════ */
async function toggleCamera() {
  if (capturing) { stopCamera(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    capturing = true;
    overlay.classList.add("hidden");
    scanLine.classList.add("active");
    btnStart.textContent = "⏹ Stop Camera";
    btnStart.classList.add("running");
    connectWebSocket();
  } catch (err) {
    alert("Camera access denied or not available.\n" + err.message);
  }
}

function stopCamera() {
  capturing = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (ws)     { ws.close(); ws = null; }
  video.srcObject = null;
  overlay.classList.remove("hidden");
  scanLine.classList.remove("active");
  btnStart.textContent = "▶ Start Camera";
  btnStart.classList.remove("running");
  setLive(false);
  clearFaceBoxes();
}

/* ══════════════════════════════════════════════════════════════
   WEBSOCKET
══════════════════════════════════════════════════════════════ */
function connectWebSocket() {
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    setLive(true);
    console.log("[ws] connected");
    requestAnimationFrame(sendFrameLoop);
  };

  ws.onclose = () => {
    setLive(false);
    if (capturing) setTimeout(connectWebSocket, 2000); // auto-reconnect
  };

  ws.onerror = (e) => { console.error("[ws] error", e); };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === "result") handleResult(data);
    } catch (e) { /* ignore */ }
  };
}

/* ══════════════════════════════════════════════════════════════
   FRAME CAPTURE LOOP
══════════════════════════════════════════════════════════════ */
function sendFrameLoop() {
  if (!capturing) return;
  requestAnimationFrame(sendFrameLoop);

  const now = Date.now();
  if (now - lastSent < 1000 / FPS_CAP) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (video.readyState < 2) return;

  lastSent = now;
  frameCount++;
  fpsCounter++;
  if (now - fpsTimer >= 1000) {
    fpsDisplay.textContent = fpsCounter + " FPS";
    fpsCounter = 0; fpsTimer = now;
  }

  // Capture frame to canvas
  captureCanvas.width  = video.videoWidth  || 640;
  captureCanvas.height = video.videoHeight || 480;
  const ctx = captureCanvas.getContext("2d");
  if (mirrored) {
    ctx.translate(captureCanvas.width, 0); ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0);

  // Send as JPEG base64
  const b64 = captureCanvas.toDataURL("image/jpeg", 0.7);
  ws.send(JSON.stringify({ type: "frame", data: b64 }));

  // Update frame chip
  chipFrames.textContent = "🎞 " + frameCount + " frames";
}

/* ══════════════════════════════════════════════════════════════
   HANDLE RESULT
══════════════════════════════════════════════════════════════ */
function handleResult(data) {
  lastResult = data;
  latDisplay.textContent = data.latency_ms + " ms";
  chipFaces.textContent  = "\uD83D\uDC64 " + data.count + " face" + (data.count !== 1 ? "s" : "");

  // Update server-side emotion counts if provided
  if (data.emotion_counts) emotionCounts = data.emotion_counts;

  // Draw annotated image (from server) onto the render canvas overlay
  if (data.annotated_img) {
    const img = new Image();
    img.onload = () => {
      canvas.width  = video.videoWidth  || canvas.offsetWidth  || 640;
      canvas.height = video.videoHeight || canvas.offsetHeight || 480;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = data.annotated_img;
  }

  // Update DOM face boxes (for interactive overlays)
  renderFaceBoxes(data.faces);

  // Update primary emotion display
  if (data.faces && data.faces.length > 0) {
    const face = data.faces[0];
    const p    = face.prediction.primary;
    updatePrimaryCard(p);
    updateSecondary(face.prediction.secondary || []);
    updateAllBars(face.prediction.all_probs || {});

    emotionHistory.push({ emotion: p.emotion, confidence: p.confidence, ts: Date.now() });
    if (emotionHistory.length > 300) emotionHistory.shift();

    updatePieChart();
    updateTimeline();
    updateEmotionTable();
  } else {
    // No faces — clear the emotion bars smoothly
    clearFaceBoxes();
  }
}

/* ══════════════════════════════════════════════════════════════
   FACE BOX OVERLAYS (DOM-based, no canvas needed)
══════════════════════════════════════════════════════════════ */
function renderFaceBoxes(faces) {
  const container = document.getElementById("faceAnnotations");
  container.innerHTML = "";
  if (!faces || faces.length === 0) return;

  const vw = video.offsetWidth, vh = video.offsetHeight;
  const sw = video.videoWidth  || 640, sh = video.videoHeight || 480;

  faces.forEach((face, i) => {
    const [x, y, w, h] = face.bbox;
    const p = face.prediction.primary;
    const color = EMOTION_COLORS[p.emotion] || "#7c6aff";

    const scaleX = vw / sw, scaleY = vh / sh;
    const left   = x * scaleX, top = y * scaleY;
    const bw = w * scaleX, bh = h * scaleY;

    const box = document.createElement("div");
    box.className = "face-box";
    Object.assign(box.style, {
      left: left + "px", top: top + "px",
      width: bw + "px", height: bh + "px",
      borderColor: color,
      boxShadow: `0 0 10px ${color}44`,
      position: "absolute",
    });

    const label = document.createElement("div");
    label.className = "face-label";
    label.textContent = `${p.emoji} ${p.emotion} ${(p.confidence*100).toFixed(0)}%`;
    Object.assign(label.style, {
      background: color + "cc",
      color: "#fff",
    });

    const confBar = document.createElement("div");
    confBar.className = "face-conf-bar";
    Object.assign(confBar.style, {
      width: (bw * p.confidence) + "px",
      background: color,
    });

    box.appendChild(label);
    box.appendChild(confBar);
    container.style.position = "absolute";
    container.style.inset = "0";
    container.style.pointerEvents = "none";
    container.style.zIndex = "4";
    container.appendChild(box);
  });
}

function clearFaceBoxes() {
  document.getElementById("faceAnnotations").innerHTML = "";
}

/* ══════════════════════════════════════════════════════════════
   PRIMARY CARD
══════════════════════════════════════════════════════════════ */
function updatePrimaryCard(p) {
  document.getElementById("primaryEmoji").textContent    = p.emoji;
  document.getElementById("primaryName").textContent     = p.emotion;
  document.getElementById("primaryDescription").textContent = p.description;
  document.getElementById("confValue").textContent       = (p.confidence * 100).toFixed(0) + "%";

  const pct    = p.confidence;
  const circumf = 314;
  const offset  = circumf - pct * circumf;
  const ring    = document.getElementById("ringProgress");
  ring.style.strokeDashoffset = offset;
  ring.style.stroke           = EMOTION_COLORS[p.emotion] || "#7c6aff";
}

function updateSecondary(secondary) {
  const list = document.getElementById("secondaryList");
  if (!secondary.length) { list.innerHTML = '<div class="secondary-placeholder">No secondary signals</div>'; return; }
  list.innerHTML = secondary.map(s => `
    <div class="secondary-item">
      <span>${EMOTION_EMOJIS[s.emotion] || "🎭"}</span>
      <span style="flex:1;font-size:0.78rem">${s.emotion}</span>
      <div class="secondary-item-bar">
        <div class="secondary-item-fill" style="width:${s.confidence*100}%;background:${EMOTION_COLORS[s.emotion]||'#7c6aff'}"></div>
      </div>
      <span style="font-size:0.68rem;font-family:monospace;color:#9ca3af">${(s.confidence*100).toFixed(0)}%</span>
    </div>
  `).join("");
}

/* ══════════════════════════════════════════════════════════════
   ALL EMOTION BARS
══════════════════════════════════════════════════════════════ */
function buildAllEmotionBars() {
  const grid = document.getElementById("allEmotionsGrid");
  const emotions = Object.keys(EMOTION_COLORS);
  grid.innerHTML = emotions.map(name => `
    <div class="emotion-bar-item" id="bar_${name}">
      <div class="emotion-bar-header">
        <span class="emotion-bar-name">${EMOTION_EMOJIS[name] || ""} ${name}</span>
        <span class="emotion-bar-pct" id="pct_${name}">0%</span>
      </div>
      <div class="emotion-bar-track">
        <div class="emotion-bar-fill" id="fill_${name}" style="width:0%;background:${EMOTION_COLORS[name]}"></div>
      </div>
    </div>
  `).join("");
}

function updateAllBars(allProbs) {
  for (const [name, prob] of Object.entries(allProbs)) {
    const fill = document.getElementById("fill_" + name);
    const pct  = document.getElementById("pct_"  + name);
    if (fill) fill.style.width = (prob * 100).toFixed(1) + "%";
    if (pct)  pct.textContent  = (prob * 100).toFixed(0) + "%";
  }
}

/* ══════════════════════════════════════════════════════════════
   PIE CHART (vanilla canvas)
══════════════════════════════════════════════════════════════ */
function updatePieChart() {
  const canvas = document.getElementById("pieChart");
  const ctx    = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2, r = Math.min(W, H) / 2 - 10;

  const counts = emotionCounts;
  const total  = Object.values(counts).reduce((a, b) => a + b, 0);
  if (total === 0) return;

  ctx.clearRect(0, 0, W, H);
  let start = -Math.PI / 2;
  const legend = document.getElementById("pieLegend");
  legend.innerHTML = "";

  for (const [name, count] of Object.entries(counts)) {
    if (count === 0) continue;
    const slice = (count / total) * Math.PI * 2;
    const color = EMOTION_COLORS[name] || "#666";

    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, start, start + slice);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#111218";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Legend
    const pct = ((count / total) * 100).toFixed(0);
    legend.innerHTML += `
      <div class="legend-item">
        <div class="legend-dot" style="background:${color}"></div>
        <span>${name} ${pct}%</span>
      </div>`;

    start += slice;
  }
}

/* ══════════════════════════════════════════════════════════════
   TIMELINE CHART (vanilla canvas)
══════════════════════════════════════════════════════════════ */
function updateTimeline() {
  const canvas = document.getElementById("timelineChart");
  const ctx    = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const now     = Date.now();
  const window_ = 30000; // 30s
  const recent  = emotionHistory.filter(e => now - e.ts < window_);
  if (recent.length < 2) return;

  // Group by emotion
  const emotions = [...new Set(recent.map(e => e.emotion))];
  const tMin = recent[0].ts, tMax = recent[recent.length - 1].ts;
  const tRange = Math.max(tMax - tMin, 1);

  // Grid lines
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = (i / 4) * H;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Plot each emotion as a dot trail
  const emoList = Object.keys(EMOTION_COLORS);
  recent.forEach((entry, idx) => {
    const x     = ((entry.ts - tMin) / tRange) * W;
    const yPos  = ((emoList.indexOf(entry.emotion)) / emoList.length) * H;
    const color = EMOTION_COLORS[entry.emotion] || "#7c6aff";
    const alpha = 0.3 + entry.confidence * 0.7;

    ctx.beginPath();
    ctx.arc(x, yPos + 8, 4, 0, Math.PI * 2);
    ctx.fillStyle = color + Math.round(alpha * 255).toString(16).padStart(2, "0");
    ctx.fill();
  });

  // Labels on left
  ctx.font = "9px Inter, sans-serif";
  ctx.fillStyle = "rgba(156,163,175,0.7)";
  emoList.forEach((name, i) => {
    const y = (i / emoList.length) * H + 12;
    ctx.fillText(name.slice(0, 5), 2, y);
  });
}

/* ══════════════════════════════════════════════════════════════
   EMOTION COUNT TABLE
══════════════════════════════════════════════════════════════ */
function buildEmotionTable() {
  const table  = document.getElementById("emotionTable");
  const emotions = Object.keys(EMOTION_COLORS);
  table.innerHTML = emotions.map(name => `
    <div class="emotion-row" id="row_${name}">
      <span class="emotion-row-emoji">${EMOTION_EMOJIS[name]}</span>
      <span class="emotion-row-name">${name}</span>
      <span class="emotion-row-count" id="rowCount_${name}">0</span>
      <div class="emotion-row-bar">
        <div class="emotion-row-fill" id="rowFill_${name}" style="background:${EMOTION_COLORS[name]}"></div>
      </div>
    </div>
  `).join("");
}

function updateEmotionTable() {
  const max = Math.max(1, ...Object.values(emotionCounts));
  for (const [name, count] of Object.entries(emotionCounts)) {
    const c = document.getElementById("rowCount_" + name);
    const f = document.getElementById("rowFill_"  + name);
    if (c) c.textContent   = count;
    if (f) f.style.width   = (count / max * 100) + "%";
  }
}

/* ══════════════════════════════════════════════════════════════
   SESSION TIMER
══════════════════════════════════════════════════════════════ */
function startSessionTimer() {
  setInterval(() => {
    const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
    const m = Math.floor(elapsed / 60).toString().padStart(2, "0");
    const s = (elapsed % 60).toString().padStart(2, "0");
    chipSession.textContent = "⏱ " + m + ":" + s;
  }, 1000);
}

/* ══════════════════════════════════════════════════════════════
   UPLOAD IMAGE ANALYSIS
══════════════════════════════════════════════════════════════ */
function setupUpload() {
  const zone    = document.getElementById("uploadZone");
  const input   = document.getElementById("fileInput");
  const result  = document.getElementById("uploadResult");
  const preview = document.getElementById("uploadPreview");
  const emDiv   = document.getElementById("uploadEmotions");

  zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", e => { e.preventDefault(); zone.classList.remove("drag-over"); handleFile(e.dataTransfer.files[0]); });
  input.addEventListener("change", () => handleFile(input.files[0]));

  async function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    zone.style.display = "none";
    result.style.display = "flex";
    emDiv.innerHTML = "<div style='color:#9ca3af;font-size:0.8rem'>Analysing…</div>";

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res  = await fetch(API_URL + "/analyse-image", { method: "POST", body: formData });
      const data = await res.json();
      preview.src = data.annotated_img;

      if (data.faces.length === 0) {
        emDiv.innerHTML = "<div style='color:#ef4444;font-size:0.8rem'>No faces detected</div>";
        return;
      }

      const face = data.faces[0];
      const p    = face.prediction.primary;
      emDiv.innerHTML = `
        <div style="text-align:center;padding:1rem;background:rgba(255,255,255,0.03);border-radius:10px;border:1px solid rgba(255,255,255,0.08)">
          <div style="font-size:2.5rem">${p.emoji}</div>
          <div style="font-size:1.2rem;font-weight:700;margin:0.3rem 0">${p.emotion}</div>
          <div style="font-size:0.72rem;color:#9ca3af">${p.description}</div>
          <div style="font-size:1rem;font-weight:700;color:${EMOTION_COLORS[p.emotion]};margin-top:0.5rem">
            ${(p.confidence*100).toFixed(1)}% confidence
          </div>
        </div>
        ${Object.entries(face.prediction.all_probs).map(([name, prob]) => `
          <div class="emotion-bar-item" style="margin-top:0.3rem">
            <div class="emotion-bar-header">
              <span class="emotion-bar-name">${EMOTION_EMOJIS[name]||""} ${name}</span>
              <span class="emotion-bar-pct">${(prob*100).toFixed(1)}%</span>
            </div>
            <div class="emotion-bar-track">
              <div class="emotion-bar-fill" style="width:${prob*100}%;background:${EMOTION_COLORS[name]||'#7c6aff'}"></div>
            </div>
          </div>`).join("")}
      `;
    } catch (err) {
      emDiv.innerHTML = `<div style='color:#ef4444;font-size:0.8rem'>Error: ${err.message}<br>Is the server running?</div>`;
    }
  }
}

/* ══════════════════════════════════════════════════════════════
   STATS MODAL
══════════════════════════════════════════════════════════════ */
async function openStats() {
  statsModal.style.display = "flex";
  const grid = document.getElementById("statsGrid");
  grid.innerHTML = "<div style='color:#9ca3af;padding:1rem'>Loading…</div>";

  try {
    const res  = await fetch(API_URL + "/stats");
    const data = await res.json();
    const top  = Object.entries(data.emotion_counts).sort((a,b)=>b[1]-a[1])[0];

    grid.innerHTML = `
      <div class="stat-card"><div class="stat-card-value">${data.total_frames}</div><div class="stat-card-label">Total Frames</div></div>
      <div class="stat-card"><div class="stat-card-value">${data.total_faces}</div><div class="stat-card-label">Faces Detected</div></div>
      <div class="stat-card"><div class="stat-card-value">${data.avg_fps}</div><div class="stat-card-label">Avg FPS</div></div>
      <div class="stat-card"><div class="stat-card-value">${data.session_seconds}s</div><div class="stat-card-label">Session Time</div></div>
      <div class="stat-card"><div class="stat-card-value">${top ? EMOTION_EMOJIS[top[0]]||top[0] : "—"}</div><div class="stat-card-label">Top Emotion</div></div>
      <div class="stat-card"><div class="stat-card-value">${Object.values(data.emotion_counts).reduce((a,b)=>a+b,0)}</div><div class="stat-card-label">Detections</div></div>
    `;
  } catch (e) {
    grid.innerHTML = `<div style='color:#ef4444;padding:1rem'>Failed to load stats. Server running?</div>`;
  }
}

async function resetStats() {
  await fetch(API_URL + "/reset-stats", { method: "POST" }).catch(() => {});
  emotionHistory = [];
  emotionCounts  = {};
  updatePieChart();
  updateEmotionTable();
  frameCount = 0;
}

/* ══════════════════════════════════════════════════════════════
   UTILITIES
══════════════════════════════════════════════════════════════ */
function setLive(live) {
  liveIndicator.textContent = live ? "⬤ LIVE" : "⬤ OFFLINE";
  liveIndicator.classList.toggle("active", live);
}

function takeSnapshot() {
  if (!video.srcObject) return;
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  const a = document.createElement("a");
  a.download = "emotisense_snapshot_" + Date.now() + ".png";
  a.href = c.toDataURL(); a.click();
}

function toggleFullscreen() {
  const el = document.querySelector(".camera-container");
  if (!document.fullscreenElement) el.requestFullscreen?.();
  else document.exitFullscreen?.();
}
