export const DEFAULTS = {
  EAR_LIMIT: 0.10,
  MAR_LIMIT: 0.60,
  WARNING_SECONDS: 0.5,
  DANGER_SECONDS: 1.0,
  YAWN_SECONDS: 1.5,
};

export const LEFT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380];
export const RIGHT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144];
export const LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];
export const RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
export const MOUTH_IDX = [78, 308, 13, 14, 82, 87, 312, 317];

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function computeEAR(landmarks, idx, width, height) {
  const pts = idx.map((i) => ({ x: landmarks[i].x * width, y: landmarks[i].y * height }));
  const v1 = dist(pts[1], pts[5]);
  const v2 = dist(pts[2], pts[4]);
  const h = dist(pts[0], pts[3]);
  return h > 1e-6 ? (v1 + v2) / (2.0 * h) : 0;
}

export function computeMAR(landmarks, width, height) {
  const pts = MOUTH_IDX.map((i) => ({ x: landmarks[i].x * width, y: landmarks[i].y * height }));
  const v1 = dist(pts[2], pts[3]);
  const v2 = dist(pts[4], pts[5]);
  const v3 = dist(pts[6], pts[7]);
  const h = dist(pts[0], pts[1]);
  return h > 1e-6 ? (v1 + v2 + v3) / (3.0 * h) : 0;
}

export function toGray(rgba, width, height) {
  const gray = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
    gray[j] = Math.round(0.114 * rgba[i + 2] + 0.587 * rgba[i + 1] + 0.299 * rgba[i]);
  }
  return gray;
}

export function resize64(gray, imgW, imgH, box) {
  const out = new Float32Array(64 * 64);
  const { x1, y1, x2, y2 } = box;
  const bw = Math.max(1, x2 - x1);
  const bh = Math.max(1, y2 - y1);

  for (let y = 0; y < 64; y++) {
    const srcY = y1 + ((y + 0.5) * bh) / 64 - 0.5;
    const y0 = Math.max(0, Math.min(imgH - 1, Math.floor(srcY)));
    const y1c = Math.max(0, Math.min(imgH - 1, y0 + 1));
    const wy = Math.max(0, srcY - y0);

    for (let x = 0; x < 64; x++) {
      const srcX = x1 + ((x + 0.5) * bw) / 64 - 0.5;
      const x0 = Math.max(0, Math.min(imgW - 1, Math.floor(srcX)));
      const x1c = Math.max(0, Math.min(imgW - 1, x0 + 1));
      const wx = Math.max(0, srcX - x0);

      const top = gray[y0 * imgW + x0] * (1 - wx) + gray[y0 * imgW + x1c] * wx;
      const bot = gray[y1c * imgW + x0] * (1 - wx) + gray[y1c * imgW + x1c] * wx;
      out[y * 64 + x] = (top * (1 - wy) + bot * wy) / 255.0;
    }
  }
  return out;
}

export function getEyeBox(landmarks, contourIdx, width, height, padRatio = 0.35) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const idx of contourIdx) {
    const px = landmarks[idx].x * width;
    const py = landmarks[idx].y * height;
    if (px < minX) minX = px;
    if (py < minY) minY = py;
    if (px > maxX) maxX = px;
    if (py > maxY) maxY = py;
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const half = (Math.max(maxX - minX, maxY - minY) * (1 + padRatio * 2)) / 2;
  return {
    x1: Math.max(0, Math.floor(cx - half)),
    y1: Math.max(0, Math.floor(cy - half)),
    x2: Math.min(width, Math.ceil(cx + half)),
    y2: Math.min(height, Math.ceil(cy + half)),
  };
}

export async function probOpen(session, eyeTensorData) {
  const tensor = new window.ort.Tensor("float32", eyeTensorData, [1, 1, 64, 64]);
  const results = await session.run({ [session.inputNames[0]]: tensor });
  const logit = results[session.outputNames[0]].data[0];
  return 1.0 / (1.0 + Math.exp(-logit));
}

export class Timers {
  constructor(config = {}) {
    this.warningSeconds = config.WARNING_SECONDS ?? DEFAULTS.WARNING_SECONDS;
    this.dangerSeconds = config.DANGER_SECONDS ?? DEFAULTS.DANGER_SECONDS;
    this.yawnSeconds = config.YAWN_SECONDS ?? DEFAULTS.YAWN_SECONDS;
    this.reset();
  }
  reset() {
    this.closedSeconds = 0;
    this.yawnSecondsAcc = 0;
    this.yawns = 0;
    this._yawnCounted = false;
  }
  update(dt, eyeClosed, isYawning) {
    this.closedSeconds = eyeClosed ? this.closedSeconds + dt : 0;
    if (isYawning) {
      this.yawnSecondsAcc += dt;
      if (this.yawnSecondsAcc >= this.yawnSeconds && !this._yawnCounted) {
        this.yawns += 1;
        this._yawnCounted = true;
      }
    } else {
      this.yawnSecondsAcc = 0;
      this._yawnCounted = false;
    }
    let state = "ALERT";
    if (this.closedSeconds >= this.dangerSeconds) state = "DANGER";
    else if (this.closedSeconds >= this.warningSeconds) state = "WARNING";
    return { state, closedSeconds: this.closedSeconds, yawnSeconds: this.yawnSecondsAcc, yawns: this.yawns };
  }
}

export class Detector {
  constructor({ landmarker, ortSession, mode = "BOTH", config = {} }) {
    this.landmarker = landmarker;
    this.ortSession = ortSession;
    this.mode = mode;
    this.earLimit = config.EAR_LIMIT ?? DEFAULTS.EAR_LIMIT;
    this.marLimit = config.MAR_LIMIT ?? DEFAULTS.MAR_LIMIT;
    this.timers = new Timers(config);
  }
  reset() { this.timers.reset(); }
  async frame(videoEl, offscreenCtx, timestampMs, dt) {
    const width = videoEl.videoWidth;
    const height = videoEl.videoHeight;
    const mpResult = this.landmarker.detectForVideo(videoEl, timestampMs);
    if (!mpResult.faceLandmarks || mpResult.faceLandmarks.length === 0) {
      return { faceDetected: false, ...this.timers.update(dt, false, false), ear: 0, mar: 0, probLeft: null, probRight: null, probAvg: null, landmarks: null, boxes: null };
    }
    const landmarks = mpResult.faceLandmarks[0];
    const ear = (computeEAR(landmarks, LEFT_EYE_EAR_IDX, width, height) + computeEAR(landmarks, RIGHT_EYE_EAR_IDX, width, height)) / 2.0;
    const mar = computeMAR(landmarks, width, height);
    const leftBox = getEyeBox(landmarks, LEFT_EYE_CONTOUR, width, height);
    const rightBox = getEyeBox(landmarks, RIGHT_EYE_CONTOUR, width, height);

    let probLeft = null, probRight = null, probAvg = null;
    if (this.mode !== "EAR" && this.ortSession) {
      offscreenCtx.drawImage(videoEl, 0, 0, width, height);
      const gray = toGray(offscreenCtx.getImageData(0, 0, width, height).data, width, height);
      probLeft = await probOpen(this.ortSession, resize64(gray, width, height, leftBox));
      probRight = await probOpen(this.ortSession, resize64(gray, width, height, rightBox));
      probAvg = (probLeft + probRight) / 2.0;
    }

    const earClosed = ear < this.earLimit;
    const cnnClosed = probAvg !== null ? probAvg < 0.5 : false;
    const eyeClosed = this.mode === "EAR" ? earClosed : this.mode === "CNN" ? cnnClosed : (earClosed && cnnClosed);
    const isYawning = mar > this.marLimit;
    return { faceDetected: true, ...this.timers.update(dt, eyeClosed, isYawning), ear, mar, probLeft, probRight, probAvg, eyeClosed, isYawning, landmarks, boxes: { leftBox, rightBox } };
  }
}
