import { FilesetResolver, FaceLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { Detector, DEFAULTS } from "./core.js";

const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const overlayCtx = overlay.getContext("2d");
const loaderOverlay = document.getElementById("loaderOverlay");
const toggleBtn = document.getElementById("toggleBtn");
const resetBtn = document.getElementById("resetBtn");
const modeSelect = document.getElementById("modeSelect");
const statusBadge = document.getElementById("statusBadge");

const earVal = document.getElementById("earVal");
const marVal = document.getElementById("marVal");
const probVal = document.getElementById("probVal");
const closedTimeVal = document.getElementById("closedTimeVal");
const yawnCountVal = document.getElementById("yawnCountVal");
const fpsVal = document.getElementById("fpsVal");

const earLimitInput = document.getElementById("earLimitInput");
const marLimitInput = document.getElementById("marLimitInput");
const warnSecInput = document.getElementById("warnSecInput");
const dangerSecInput = document.getElementById("dangerSecInput");

const offscreenCanvas = document.createElement("canvas");
const offscreenCtx = offscreenCanvas.getContext("2d", { willReadFrequently: true });

let detector = null, stream = null, running = false, lastFrameTime = 0, audioCtx = null, lastBeepTime = 0;

// متغيرات الأوامر الصوتية (Web Speech API)
let lastSpokenTime = 0;
let lastSpokenLevel = "NORMAL";
let lastYawnAlertCount = 0;
let cachedArabicVoice = null;

function loadArabicVoice() {
  if (!("speechSynthesis" in window)) return;
  const voices = window.speechSynthesis.getVoices();
  cachedArabicVoice =
    voices.find((v) => v.lang === "ar-EG") ||
    voices.find((v) => v.lang === "ar-SA") ||
    voices.find((v) => v.lang.startsWith("ar")) ||
    null;
}

if ("speechSynthesis" in window) {
  loadArabicVoice();
  window.speechSynthesis.addEventListener("voiceschanged", loadArabicVoice);
}

function unlockAudioAndSpeech() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});

  if ("speechSynthesis" in window) {
    loadArabicVoice();
    const unlock = new SpeechSynthesisUtterance("");
    unlock.volume = 0;
    window.speechSynthesis.speak(unlock);
  }
}

function speakAlert(text, level, { urgent = false, cooldownMs = 4000 } = {}) {
  if (!("speechSynthesis" in window)) return false;

  const now = Date.now();
  const escalateToDanger = level === "DANGER" && lastSpokenLevel !== "DANGER";

  // السماح بمقاطعة التنبيه فورًا عند التصعيد إلى DANGER فقط، ومنع التقطع أو التكرار المزعج
  if (!escalateToDanger && (window.speechSynthesis.speaking || now - lastSpokenTime < cooldownMs)) {
    return false;
  }

  if (escalateToDanger) {
    window.speechSynthesis.cancel();
  }

  if (!cachedArabicVoice) loadArabicVoice();

  const msg = new SpeechSynthesisUtterance(text);
  msg.lang = "ar-EG";
  if (cachedArabicVoice) msg.voice = cachedArabicVoice;
  msg.volume = 1.0;
  msg.rate = urgent ? 1.15 : 1.0;
  msg.pitch = urgent ? 1.2 : 1.0;

  window.speechSynthesis.speak(msg);
  lastSpokenTime = now;
  lastSpokenLevel = level;
  return true;
}

function stopSpeech() {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  lastSpokenLevel = "NORMAL";
  lastSpokenTime = 0;
}

function playBeep(freq = 880, duration = 0.15) {
  const now = performance.now();
  if (now - lastBeepTime < 450) return;
  lastBeepTime = now;
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "sine";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + duration);
}

async function initModels() {
  try {
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    window.ort.env.wasm.numThreads = 1;
    const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    const landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "./face_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO",
      numFaces: 1,
    });
    const ortSession = await window.ort.InferenceSession.create("./model.onnx", { executionProviders: ["wasm"] });
    detector = new Detector({ landmarker, ortSession, mode: modeSelect.value, config: DEFAULTS });
    loaderOverlay.classList.add("hidden");
    toggleBtn.disabled = false;
  } catch (err) {
    console.error(err);
    loaderOverlay.textContent = `خطأ في تحميل النماذج: ${err.message}`;
  }
}

function drawOverlay(res) {
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  if (!res.faceDetected || !res.boxes) return;
  overlayCtx.strokeStyle = res.state === "DANGER" ? "#ef4444" : res.state === "WARNING" ? "#f59e0b" : "#10b981";
  overlayCtx.lineWidth = 2;
  for (const box of [res.boxes.leftBox, res.boxes.rightBox]) {
    overlayCtx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
  }
}

function updateUI(res, fps) {
  earVal.textContent = res.ear.toFixed(3);
  marVal.textContent = res.mar.toFixed(3);
  probVal.textContent = res.probAvg !== null ? `${(res.probAvg * 100).toFixed(1)}%` : "N/A";
  closedTimeVal.textContent = `${res.closedSeconds.toFixed(2)} s`;
  yawnCountVal.textContent = res.yawns;
  fpsVal.textContent = Math.round(fps);

  statusBadge.className = "badge";
  if (!res.faceDetected) {
    statusBadge.classList.add("badge-idle");
    statusBadge.textContent = "لا يوجد وجه";
    lastSpokenLevel = "NORMAL";
  } else if (res.state === "DANGER") {
    statusBadge.classList.add("badge-danger");
    statusBadge.textContent = "DANGER - خطر نعاس!";
    playBeep(980, 0.25);
    speakAlert("خطر! افتح عينيك فورًا وتوقف لأخذ راحة", "DANGER", {
      urgent: true,
      cooldownMs: 4000,
    });
  } else if (res.state === "WARNING") {
    statusBadge.classList.add("badge-warning");
    statusBadge.textContent = "WARNING - تنبيه";
    playBeep(660, 0.12);
    speakAlert("انتبه، يبدو أنك تشعر بالنعاس", "WARNING", {
      urgent: false,
      cooldownMs: 6000,
    });
  } else {
    statusBadge.classList.add("badge-alert");
    statusBadge.textContent = "ALERT - طبيعي";
    lastSpokenLevel = "NORMAL";
  }

  // تنبيه صوتي مرة واحدة عند كل 3 تثاؤبات (3، 6، 9...) طالما الحالة ليست DANGER
  if (
    res.faceDetected &&
    res.state !== "DANGER" &&
    res.yawns > 0 &&
    res.yawns % 3 === 0 &&
    res.yawns !== lastYawnAlertCount
  ) {
    const spoke = speakAlert("تكرر التثاؤب، يُنصح بأخذ استراحة قريبًا", "YAWN", {
      urgent: false,
      cooldownMs: 8000,
    });
    if (spoke) lastYawnAlertCount = res.yawns;
  }
}

async function loop(now) {
  if (!running) return;
  if (video.readyState >= 2) {
    const dt = lastFrameTime ? (now - lastFrameTime) / 1000 : 0;
    const fps = dt > 0 ? 1 / dt : 0;
    lastFrameTime = now;
    const res = await detector.frame(video, offscreenCtx, now, dt);
    drawOverlay(res);
    updateUI(res, fps);
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  video.srcObject = stream;
  await video.play();
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
  offscreenCanvas.width = video.videoWidth;
  offscreenCanvas.height = video.videoHeight;
  running = true;
  lastFrameTime = performance.now();
  toggleBtn.textContent = "إيقاف الكاميرا";
  requestAnimationFrame(loop);
}

function stopCamera() {
  running = false;
  stopSpeech();
  lastYawnAlertCount = 0;
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  statusBadge.className = "badge badge-idle";
  statusBadge.textContent = "متوقف";
  toggleBtn.textContent = "تشغيل الكاميرا";
}

toggleBtn.addEventListener("click", () => {
  if (running) {
    stopCamera();
  } else {
    unlockAudioAndSpeech();
    startCamera();
  }
});
resetBtn.addEventListener("click", () => {
  detector?.reset();
  stopSpeech();
  lastYawnAlertCount = 0;
});
modeSelect.addEventListener("change", (e) => { if (detector) detector.mode = e.target.value; });
earLimitInput.addEventListener("input", (e) => { const v = parseFloat(e.target.value); document.getElementById("earLimitText").textContent = v.toFixed(2); if (detector) detector.earLimit = v; });
marLimitInput.addEventListener("input", (e) => { const v = parseFloat(e.target.value); document.getElementById("marLimitText").textContent = v.toFixed(2); if (detector) detector.marLimit = v; });
warnSecInput.addEventListener("input", (e) => { const v = parseFloat(e.target.value); document.getElementById("warnSecText").textContent = v.toFixed(1); if (detector) detector.timers.warningSeconds = v; });
dangerSecInput.addEventListener("input", (e) => { const v = parseFloat(e.target.value); document.getElementById("dangerSecText").textContent = v.toFixed(1); if (detector) detector.timers.dangerSeconds = v; });
window.addEventListener("beforeunload", stopSpeech);

initModels();
