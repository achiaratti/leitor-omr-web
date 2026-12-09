/* =========================================================================
 * Leitor OMR + QR Code (Web PWA — Firefox / Chrome / Edge / Safari)
 * Compatível 100% com gerador_variantes.py (geometria TikZ + QR SHA-256/XOR)
 * Inclui tolerância a molduras/bordas e alinhamento ao vivo via getUserMedia
 * ========================================================================= */

const OMR_ORIGIN_X = 15.0;
const OMR_ORIGIN_Y = 15.0;
const OMR_WIDTH_MM = 180.0;
const OMR_HEIGHT_MM = 267.0;
const BUBBLE_RADIUS_MM = 2.4;
const MATRICULA_DIGITS_DEFAULT = 11;
const NOME_CHARS_DEFAULT = 24;
const LETTERS = "ABCDEFGHIJ";

// Limiares para reconhecimento manuscrito (CNNs MNIST / EMNIST)
const DIGIT_CONF_OK = 0.72;
const DIGIT_MARGIN_OK = 0.30;
const LETTER_CONF_OK = 0.55;

const PX_PER_MM = 5;
const WARP_W = Math.round(OMR_WIDTH_MM * PX_PER_MM);   // 900 px
const WARP_H = Math.round(OMR_HEIGHT_MM * PX_PER_MM);  // 1335 px

const GREEK_BY_VARIANT = {
  V1: "alpha",
  V2: "beta",
  V3: "gamma",
  V4: "delta",
  V5: "epsilon",
  V6: "zeta",
  V7: "eta",
  V8: "theta",
  V9: "iota",
  V10: "kappa",
};


// Limiares de calibração OMR
const THRESH_MARKED_ABS = 0.28;
const THRESH_MARKED_DELTA = 0.14;
const THRESH_WEAK_ABS = 0.19;
const THRESH_WEAK_DELTA = 0.08;
const MIN_GAP_TOP2 = 0.11;

const STORAGE_RESULTS_KEY = "omr_saved_results_v1";
const STORAGE_CONFIG_KEY = "omr_config_v1";
const DEFAULT_CHOICES = 5;

let savedResults = [];
let currentRecordId = null;

// Estado da câmera ao vivo
let liveStream = null;
let liveRafId = null;
let liveRunning = false;
let lastLiveQuad = null; // 4 pontos no espaço do liveVideo / liveCanvas

// -------------------------------------------------------------------------
// Inicialização do OpenCV.js e Service Worker
// -------------------------------------------------------------------------

function formatVariantLabel(variantCode) {
  const code = String(variantCode || "").trim().toUpperCase();
  const greek = GREEK_BY_VARIANT[code];
  return greek ? `${code} (${greek})` : code;
}

function waitForOpenCV() {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const check = () => {
      if (typeof cv !== "undefined") {
        if (typeof cv.Mat === "function") {
          resolve();
          return;
        }
        if (cv instanceof Promise) {
          cv.then(() => resolve()).catch(reject);
          return;
        }
        if (typeof cv.onRuntimeInitialized !== "undefined" || typeof cv === "object") {
          const prev = cv.onRuntimeInitialized;
          cv.onRuntimeInitialized = () => {
            if (typeof prev === "function") prev();
            resolve();
          };
          return;
        }
      }
      if (Date.now() - start > 45000) {
        reject(new Error("Tempo esgotado ao carregar OpenCV.js. Verifique sua conexão."));
        return;
      }
      setTimeout(check, 150);
    };
    check();
  });
}

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

// -------------------------------------------------------------------------
// Decodificação do QR Code (SHA-256 + XOR + Base64URL)
// -------------------------------------------------------------------------
async function keystream(secret, salt, length) {
  if (!window.crypto || !window.crypto.subtle) {
    throw new Error(
      "Web Crypto API indisponível. Abra o site em HTTPS (GitHub Pages/Netlify) ou em localhost."
    );
  }
  const enc = new TextEncoder();
  const out = new Uint8Array(length);
  let offset = 0;
  let counter = 0;

  while (offset < length) {
    const data = enc.encode(`${secret}|${salt}|${counter}`);
    const hashBuf = await crypto.subtle.digest("SHA-256", data);
    const block = new Uint8Array(hashBuf);
    const take = Math.min(block.length, length - offset);
    out.set(block.subarray(0, take), offset);
    offset += take;
    counter++;
  }
  return out;
}

function b64UrlToBytes(token) {
  let b64 = token.replace(/-/g, "+").replace(/_/g, "/");
  while (b64.length % 4 !== 0) b64 += "=";
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

async function decodeQrToken(token, secret, examId, variantCode) {
  const xored = b64UrlToBytes(token);
  const stream = await keystream(secret, `${examId}|${variantCode}`, xored.length);
  const raw = new Uint8Array(xored.length);
  for (let i = 0; i < xored.length; i++) raw[i] = xored[i] ^ stream[i];

  let plain = "";
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] > 127) {
      throw new Error("Chave secreta inválida para o QR Code lido.");
    }
    plain += String.fromCharCode(raw[i]);
  }

  const parts = plain.split(";");
  const ansStr = parts[0];
  if (!ansStr || [...ansStr].some((ch) => !LETTERS.includes(ch))) {
    throw new Error("Gabarito inválido. Confira se a chave secreta coincide com a do gerador.");
  }

  const answers = [...ansStr];
  let weights = new Array(answers.length).fill(1.0);
  let examValue = null;

  if (parts.length >= 2 && parts[1]) {
    weights = parts[1].split(",").map(Number);
    if (weights.length !== answers.length || weights.some((w) => !Number.isFinite(w) || w <= 0)) {
      throw new Error("Pesos inválidos no QR Code.");
    }
  }
  if (parts.length >= 3 && parts[2]) {
    const val = Number(parts[2]);
    if (!Number.isFinite(val) || val <= 0) throw new Error("Valor total inválido no QR Code.");
    examValue = val;
  }

  return { answers, weights, examValue };
}

function fallbackMatriculaLayout(numDigits = MATRICULA_DIGITS_DEFAULT) {
  const startX = 43.0;
  const topY = 45.0;
  const boxH = 9.5;
  const gapX = numDigits <= 11 ? 1.1 : 0.9;
  const maxTotalW = 99.0;
  const boxW = numDigits <= 11 ? 8.0 : Number(((maxTotalW - (numDigits - 1) * gapX) / numDigits).toFixed(3));

  const boxes = [];
  for (let idx = 0; idx < numDigits; idx++) {
    const x1 = startX + idx * (boxW + gapX);
    const y1 = topY;
    const x2 = x1 + boxW;
    const y2 = y1 + boxH;
    boxes.push({
      index: idx,
      x_mm: x1,
      y_mm: y1,
      w_mm: boxW,
      h_mm: boxH,
      u1: (x1 - OMR_ORIGIN_X) / OMR_WIDTH_MM,
      v1: (y1 - OMR_ORIGIN_Y) / OMR_HEIGHT_MM,
      u2: (x2 - OMR_ORIGIN_X) / OMR_WIDTH_MM,
      v2: (y2 - OMR_ORIGIN_Y) / OMR_HEIGHT_MM,
    });
  }

  return {
    mode: "handwritten_boxes",
    num_digits: numDigits,
    start_x_mm: startX,
    top_y_mm: topY,
    box_w_mm: boxW,
    box_h_mm: boxH,
    gap_x_mm: gapX,
    boxes,
  };
}

function fallbackNomeLayout(numChars = NOME_CHARS_DEFAULT) {
  const startX = 24.0;
  const topY = 61.5;
  const boxH = 8.0;
  const gapX = numChars <= 24 ? 0.7 : 0.55;
  const maxTotalW = 160.5;
  const boxW = numChars <= 24 ? 6.0 : Number(((maxTotalW - (numChars - 1) * gapX) / numChars).toFixed(3));

  const boxes = [];
  for (let idx = 0; idx < numChars; idx++) {
    const x1 = startX + idx * (boxW + gapX);
    const y1 = topY;
    const x2 = x1 + boxW;
    const y2 = y1 + boxH;
    boxes.push({
      index: idx,
      x_mm: x1,
      y_mm: y1,
      w_mm: boxW,
      h_mm: boxH,
      u1: (x1 - OMR_ORIGIN_X) / OMR_WIDTH_MM,
      v1: (y1 - OMR_ORIGIN_Y) / OMR_HEIGHT_MM,
      u2: (x2 - OMR_ORIGIN_X) / OMR_WIDTH_MM,
      v2: (y2 - OMR_ORIGIN_Y) / OMR_HEIGHT_MM,
    });
  }

  return {
    mode: "handwritten_boxes",
    num_chars: numChars,
    start_x_mm: startX,
    top_y_mm: topY,
    box_w_mm: boxW,
    box_h_mm: boxH,
    gap_x_mm: gapX,
    boxes,
  };
}

function fallbackBubbleLayout(
  numQuestions,
  maxChoices = 5,
  matriculaDigits = MATRICULA_DIGITS_DEFAULT,
  nomeChars = NOME_CHARS_DEFAULT
) {
  let cols, colXs, dx, dy;
  if (numQuestions <= 20) {
    cols = 1; colXs = [62.0]; dx = 11.0; dy = 9.0;
  } else if (numQuestions <= 40) {
    cols = 2; colXs = [28.0, 114.0]; dx = 10.0; dy = 9.0;
  } else {
    cols = 3; colXs = [20.0, 79.0, 138.0]; dx = 8.5; dy = 9.0;
  }

  const rowsPerCol = Math.ceil(numQuestions / cols);
  // Alinhado exatamente ao grid_top_y = 92.0 mm do gerador_variantes.py
  const gridTopY = 92.0;
  const numToFirstDx = 12.0;
  const bubbles = {};

  for (let qIdx = 0; qIdx < numQuestions; qIdx++) {
    const col = Math.floor(qIdx / rowsPerCol);
    const row = qIdx % rowsPerCol;
    const baseX = colXs[col];
    const cy = gridTopY + row * dy;
    const qKey = String(qIdx + 1).padStart(2, "0");
    bubbles[qKey] = {};
    for (let k = 0; k < maxChoices; k++) {
      const cx = baseX + numToFirstDx + k * dx;
      bubbles[qKey][LETTERS[k]] = {
        u: (cx - OMR_ORIGIN_X) / OMR_WIDTH_MM,
        v: (cy - OMR_ORIGIN_Y) / OMR_HEIGHT_MM,
      };
    }
  }

  return {
    bubble_radius_u: BUBBLE_RADIUS_MM / OMR_WIDTH_MM,
    bubble_radius_v: BUBBLE_RADIUS_MM / OMR_HEIGHT_MM,
    bubbles,
    matricula: fallbackMatriculaLayout(matriculaDigits),
    nome: fallbackNomeLayout(nomeChars),
  };
}

// -------------------------------------------------------------------------
// Geometria e OpenCV.js (Fiduciais Tolerantes a Moldura + Orientação)
// -------------------------------------------------------------------------
function orderPointsCW(pts) {
  const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  return [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );
}

function isConvexQuad(pts) {
  let pos = 0, neg = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % 4];
    const p2 = pts[(i + 2) % 4];
    const cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
    if (cross > 0) pos++;
    else if (cross < 0) neg++;
  }
  return pos === 4 || neg === 4;
}

function quadArea(pts) {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % 4];
    sum += p1.x * p2.y - p2.x * p1.y;
  }
  return 0.5 * Math.abs(sum);
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function concentricScore(grayMat, boxPts) {
  const ordered = orderPointsCW(boxPts);
  const src = cv.matFromArray(4, 1, cv.CV_32FC2, [
    ordered[0].x, ordered[0].y,
    ordered[1].x, ordered[1].y,
    ordered[2].x, ordered[2].y,
    ordered[3].x, ordered[3].y,
  ]);
  const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, 39, 0, 39, 39, 0, 39]);
  const M = cv.getPerspectiveTransform(src, dst);
  const patch = new cv.Mat();

  try {
    cv.warpPerspective(grayMat, patch, M, new cv.Size(40, 40));
    const d = patch.data;

    let outerSum = 0, outerCnt = 0;
    let ringSum = 0, ringCnt = 0;
    let centerSum = 0, centerCnt = 0;

    for (let y = 0; y < 40; y++) {
      for (let x = 0; x < 40; x++) {
        const val = d[y * 40 + x];
        const inOuter =
          (y >= 1 && y < 6 && x >= 1 && x < 39) ||
          (y >= 34 && y < 39 && x >= 1 && x < 39) ||
          (x >= 1 && x < 6 && y >= 1 && y < 39) ||
          (x >= 34 && x < 39 && y >= 1 && y < 39);
        const inRingBox = y >= 9 && y < 31 && x >= 9 && x < 31;
        const inInnerHole = y >= 14 && y < 26 && x >= 14 && x < 26;
        const inCenter = y >= 16 && y < 24 && x >= 16 && x < 24;

        if (inOuter) { outerSum += val; outerCnt++; }
        if (inRingBox && !inInnerHole) { ringSum += val; ringCnt++; }
        if (inCenter) { centerSum += val; centerCnt++; }
      }
    }
    const outerVal = outerSum / outerCnt;
    const ringVal = ringSum / ringCnt;
    const centerVal = centerSum / centerCnt;
    return (ringVal - outerVal) + (ringVal - centerVal);
  } finally {
    src.delete();
    dst.delete();
    M.delete();
    patch.delete();
  }
}

/**
 * Extrai candidatos a marcadores fiduciais a partir de uma imagem binarizada (thresh),
 * usando RETR_LIST para não perder os marcadores mesmo quando há moldura escura externa (ex.: tela/mesa).
 */
function findBestQuadInBinary(gray, thresh, scale) {
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();

  try {
    cv.findContours(thresh, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    const imgArea = gray.rows * gray.cols;
    const margin = Math.max(4, Math.round(Math.min(gray.rows, gray.cols) * 0.01));
    const rawCandidates = [];

    for (let i = 0; i < contours.size(); i++) {
      const cnt = contours.get(i);
      try {
        const area = cv.contourArea(cnt);
        if (area < imgArea * 0.00007 || area > imgArea * 0.03) continue;

        const rect = cv.minAreaRect(cnt);
        const rw = rect.size.width;
        const rh = rect.size.height;
        if (rw < 5 || rh < 5) continue;

        const cx = rect.center.x;
        const cy = rect.center.y;
        if (cx < margin || cy < margin || cx > gray.cols - margin || cy > gray.rows - margin) {
          continue;
        }

        const aspect = Math.min(rw, rh) / Math.max(rw, rh);
        const extent = area / (rw * rh);
        if (aspect < 0.55 || extent < 0.58) continue;

        const boxPts = cv.RotatedRect.points(rect);
        const cScore = concentricScore(gray, boxPts);

        rawCandidates.push({
          center: { x: cx, y: cy },
          area,
          side: 0.5 * (rw + rh),
          concentric: cScore,
        });
      } finally {
        cnt.delete();
      }
    }

    // Deduplica contornos concêntricos (mantém o maior contorno por posição, preservando o maior cScore)
    rawCandidates.sort((a, b) => b.area - a.area);
    const candidates = [];
    for (const cand of rawCandidates) {
      const dup = candidates.find(
        (existing) => dist(existing.center, cand.center) < Math.max(8, existing.side * 0.55)
      );
      if (dup) {
        if (cand.concentric > dup.concentric) dup.concentric = cand.concentric;
      } else {
        candidates.push(cand);
      }
    }

    if (candidates.length < 4) return null;

    const pool = candidates.slice(0, 26);
    const expectedRatio = OMR_WIDTH_MM / OMR_HEIGHT_MM; // ~0.674

    let bestQuad = null;
    let bestMetric = -1;

    const n = pool.length;
    for (let a = 0; a < n - 3; a++) {
      for (let b = a + 1; b < n - 2; b++) {
        for (let c = b + 1; c < n - 1; c++) {
          for (let d = c + 1; d < n; d++) {
            const combo = [pool[a], pool[b], pool[c], pool[d]];
            const areas = combo.map((x) => x.area);
            const maxA = Math.max(...areas);
            const minA = Math.min(...areas);
            if (maxA / minA > 3.8) continue;

            const orderedCombo = orderPointsCW(
              combo.map((x) => ({ x: x.center.x, y: x.center.y, _raw: x }))
            ).map((p) => p._raw);
            const pts = orderedCombo.map((x) => x.center);

            if (!isConvexQuad(pts)) continue;

            const qArea = quadArea(pts);
            if (qArea < imgArea * 0.10) continue;

            const meanFArea = areas.reduce((s, x) => s + x, 0) / 4;
            const areaRatio = qArea / meanFArea;
            if (areaRatio < 130 || areaRatio > 1500) continue;

            const edges = [
              dist(pts[0], pts[1]),
              dist(pts[1], pts[2]),
              dist(pts[2], pts[3]),
              dist(pts[3], pts[0]),
            ];
            if (Math.min(...edges) < 38) continue;

            const r02 = edges[0] / edges[2];
            const r13 = edges[1] / edges[3];
            if (r02 < 0.48 || r02 > 2.1 || r13 < 0.48 || r13 > 2.1) continue;

            const pairA = 0.5 * (edges[0] + edges[2]);
            const pairB = 0.5 * (edges[1] + edges[3]);
            const shortSide = Math.min(pairA, pairB);
            const longSide = Math.max(pairA, pairB);
            const hwRatio = shortSide / longSide;
            if (hwRatio < 0.45 || hwRatio > 0.88) continue;

            const ratioFit = Math.max(0.25, 1.0 - Math.abs(hwRatio - expectedRatio));
            const concSorted = orderedCombo.map((x) => x.concentric).sort((u, v) => v - u);
            const concBonus = concSorted[0] > 28 && concSorted[0] - concSorted[1] > 14 ? 1.35 : 1.0;
            const metric = qArea * ratioFit * concBonus;

            if (metric > bestMetric) {
              bestMetric = metric;
              bestQuad = {
                ptsOrig: pts.map((p) => ({ x: p.x / scale, y: p.y / scale })),
                orderedCombo,
                avgSideOrig: orderedCombo.reduce((s, x) => s + x.side, 0) / 4 / scale,
              };
            }
          }
        }
      }
    }

    return bestQuad;
  } finally {
    contours.delete();
    hierarchy.delete();
  }
}

/**
 * Detecta os 4 marcadores fiduciais com 3 estratégias em cascata (iluminação normal,
 * moiré/reflexo de tela com fechamento morfológico e Otsu global).
 */
function detectFiducialQuad(rgbaMat, maxSide = 1400, allowMultiPass = true) {
  const hOrig = rgbaMat.rows;
  const wOrig = rgbaMat.cols;
  const scale = Math.min(1.0, maxSide / Math.max(hOrig, wOrig));

  const small = new cv.Mat();
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const thresh = new cv.Mat();

  try {
    cv.resize(
      rgbaMat,
      small,
      new cv.Size(Math.round(wOrig * scale), Math.round(hOrig * scale)),
      0, 0,
      cv.INTER_AREA
    );
    cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0);

    let block = Math.floor(Math.min(gray.rows, gray.cols) * 0.045) | 1;
    block = Math.max(21, Math.min(block, 81));

    // Passo 1: limiarização adaptativa padrão
    cv.adaptiveThreshold(
      blur, thresh, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, 10
    );
    let quad = findBestQuadInBinary(gray, thresh, scale);
    if (quad || !allowMultiPass) return quad;

    // Passo 2: limiar mais sensível + fechamento 3x3 (ótimo para moiré de tela ou reflexo)
    cv.adaptiveThreshold(
      blur, thresh, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, 6
    );
    const k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
    cv.morphologyEx(thresh, thresh, cv.MORPH_CLOSE, k3);
    k3.delete();
    quad = findBestQuadInBinary(gray, thresh, scale);
    if (quad) return quad;

    // Passo 3: Otsu global (ótimo para fotos/scans de alto contraste ou tela muito brilhante)
    cv.threshold(blur, thresh, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU);
    return findBestQuadInBinary(gray, thresh, scale);
  } finally {
    small.delete();
    gray.delete();
    blur.delete();
    thresh.delete();
  }
}

/**
 * Refina o centro de cada marcador fiducial em resolução total (sub-pixel via centróide local),
 * eliminando desvios de 1-2 mm causados pelo downscaling ou inclinação da câmera.
 */
function refineFiducialCenter(grayFull, approxPt, approxSidePx) {
  const halfWin = Math.max(14, Math.round(approxSidePx * 0.85));
  const x1 = Math.max(0, Math.round(approxPt.x - halfWin));
  const y1 = Math.max(0, Math.round(approxPt.y - halfWin));
  const x2 = Math.min(grayFull.cols, Math.round(approxPt.x + halfWin));
  const y2 = Math.min(grayFull.rows, Math.round(approxPt.y + halfWin));
  const rw = x2 - x1;
  const rh = y2 - y1;
  if (rw < 10 || rh < 10) return approxPt;

  const roi = grayFull.roi(new cv.Rect(x1, y1, rw, rh));
  const bin = new cv.Mat();
  const labels = new cv.Mat();
  const stats = new cv.Mat();
  const centroids = new cv.Mat();

  try {
    cv.threshold(roi, bin, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU);
    const nLabels = cv.connectedComponentsWithStats(bin, labels, stats, centroids, 8, cv.CV_32S);
    const targetX = approxPt.x - x1;
    const targetY = approxPt.y - y1;
    const expectedArea = approxSidePx * approxSidePx;

    let bestDist = Infinity;
    let bestPt = null;

    for (let lbl = 1; lbl < nLabels; lbl++) {
      const area = stats.intAt(lbl, cv.CC_STAT_AREA);
      if (area < expectedArea * 0.25 || area > expectedArea * 2.2) continue;
      const cx = centroids.doubleAt(lbl, 0);
      const cy = centroids.doubleAt(lbl, 1);
      const d = Math.hypot(cx - targetX, cy - targetY);
      if (d < halfWin * 0.45 && d < bestDist) {
        bestDist = d;
        bestPt = { x: x1 + cx, y: y1 + cy };
      }
    }

    return bestPt || approxPt;
  } finally {
    roi.delete();
    bin.delete();
    labels.delete();
    stats.delete();
    centroids.delete();
  }
}

function findFiducialsAndWarp(rgbaMat) {
  const quad = detectFiducialQuad(rgbaMat, 1600, true);
  if (!quad) {
    throw new Error(
      "Não foi possível alinhar os 4 marcadores de canto. " +
      "Fotografe mais de frente, em local iluminado, sem cortar as bordas."
    );
  }

  const { orderedCombo, avgSideOrig } = quad;
  const grayFull = new cv.Mat();
  let ptsOrig = quad.ptsOrig;
  try {
    cv.cvtColor(rgbaMat, grayFull, cv.COLOR_RGBA2GRAY);
    const sideEst = avgSideOrig || Math.max(18, Math.min(rgbaMat.cols, rgbaMat.rows) * 0.045);
    ptsOrig = quad.ptsOrig.map((p) => refineFiducialCenter(grayFull, p, sideEst));
  } finally {
    grayFull.delete();
  }
  const d0 = dist(ptsOrig[0], ptsOrig[1]);
  const d1 = dist(ptsOrig[1], ptsOrig[2]);
  const d2 = dist(ptsOrig[2], ptsOrig[3]);
  const d3 = dist(ptsOrig[3], ptsOrig[0]);

  const shortStarts = d0 + d2 < d1 + d3 ? [0, 2] : [1, 3];
  const tlIdx =
    orderedCombo[shortStarts[0]].concentric >= orderedCombo[shortStarts[1]].concentric
      ? shortStarts[0]
      : shortStarts[1];

  const srcArr = [];
  for (let k = 0; k < 4; k++) {
    const p = ptsOrig[(tlIdx + k) % 4];
    srcArr.push(p.x, p.y);
  }

  const srcMat = cv.matFromArray(4, 1, cv.CV_32FC2, srcArr);
  const dstMat = cv.matFromArray(4, 1, cv.CV_32FC2, [
    0, 0,
    WARP_W - 1, 0,
    WARP_W - 1, WARP_H - 1,
    0, WARP_H - 1,
  ]);
  const M = cv.getPerspectiveTransform(srcMat, dstMat);
  const warped = new cv.Mat();

  try {
    cv.warpPerspective(rgbaMat, warped, M, new cv.Size(WARP_W, WARP_H), cv.INTER_CUBIC);
    return warped;
  } finally {
    srcMat.delete();
    dstMat.delete();
    M.delete();
  }
}

// -------------------------------------------------------------------------
// Leitura do QR Code com jsQR + Verificação de Orientação (0° / 180°)
// -------------------------------------------------------------------------
function tryDecodeQrRoi(roiRgba) {
  const cont = roiRgba.clone();
  const gray = new cv.Mat();
  const otsu = new cv.Mat();
  const otsuRgba = new cv.Mat();

  try {
    let qr = jsQR(new Uint8ClampedArray(cont.data), cont.cols, cont.rows, {
      inversionAttempts: "attemptBoth",
    });
    if (qr && qr.data && qr.data.includes("|")) return qr.data.trim();

    cv.cvtColor(cont, gray, cv.COLOR_RGBA2GRAY);
    cv.threshold(gray, otsu, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
    cv.cvtColor(otsu, otsuRgba, cv.COLOR_GRAY2RGBA);

    qr = jsQR(new Uint8ClampedArray(otsuRgba.data), otsuRgba.cols, otsuRgba.rows, {
      inversionAttempts: "attemptBoth",
    });
    if (qr && qr.data && qr.data.includes("|")) return qr.data.trim();

    return null;
  } finally {
    cont.delete();
    gray.delete();
    otsu.delete();
    otsuRgba.delete();
  }
}

function decodeQrWithOrientationCheck(warped) {
  const x1 = Math.round(122 * PX_PER_MM);
  const wRoi = Math.round((178 - 122) * PX_PER_MM);
  const y1 = 0;
  const hRoi = Math.round(52 * PX_PER_MM);

  for (const rotated of [false, true]) {
    let img = warped;
    if (rotated) {
      img = new cv.Mat();
      cv.rotate(warped, img, cv.ROTATE_180);
    }

    const roi = img.roi(new cv.Rect(x1, y1, wRoi, hRoi));
    let payload = tryDecodeQrRoi(roi);
    roi.delete();

    if (!payload) {
      const topRoi = img.roi(new cv.Rect(0, 0, WARP_W, Math.round(WARP_H * 0.35)));
      payload = tryDecodeQrRoi(topRoi);
      topRoi.delete();
    }

    if (payload) {
      if (rotated) warped.delete();
      return { payload, warped: img };
    }
    if (rotated) img.delete();
  }

  throw new Error(
    "QR Code não pôde ser lido. Aproxime um pouco mais a câmera ou melhore o foco."
  );
}

// -------------------------------------------------------------------------
// Normalização de Iluminação e Leitura de Bolhas OMR
// -------------------------------------------------------------------------
function preprocessForOMR(warpedRgba) {
  const w = warpedRgba.cols;
  const h = warpedRgba.rows;
  const src = warpedRgba.data;

  const inkMat = new cv.Mat(h, w, cv.CV_8UC1);
  const bgMat = new cv.Mat();

  try {
    const ink = inkMat.data;
    const total = w * h;
    for (let i = 0; i < total; i++) {
      const j = i * 4;
      ink[i] = Math.round(0.45 * src[j] + 0.45 * src[j + 1] + 0.10 * src[j + 2]);
    }

    cv.GaussianBlur(inkMat, bgMat, new cv.Size(71, 71), 0, 0, cv.BORDER_DEFAULT);
    const bg = bgMat.data;
    const norm = new Uint8Array(total);

    for (let i = 0; i < total; i++) {
      const v = Math.round((ink[i] / Math.max(bg[i], 1)) * 255);
      norm[i] = v > 255 ? 255 : v;
    }
    return norm;
  } finally {
    inkMat.delete();
    bgMat.delete();
  }
}

function measureBubbleScore(normGray, w, h, cx, cy, rPx) {
  const rInner = Math.max(4, Math.round(rPx * 0.78));
  const r2 = rInner * rInner;
  const ix = Math.round(cx);
  const iy = Math.round(cy);

  const x1 = Math.max(0, ix - rInner);
  const x2 = Math.min(w - 1, ix + rInner);
  const y1 = Math.max(0, iy - rInner);
  const y2 = Math.min(h - 1, iy + rInner);

  let count = 0;
  let darkCount = 0;
  let sumVal = 0;

  for (let y = y1; y <= y2; y++) {
    const dy2 = (y - cy) * (y - cy);
    const rowOff = y * w;
    for (let x = x1; x <= x2; x++) {
      const dx2 = (x - cx) * (x - cx);
      if (dx2 + dy2 <= r2) {
        const val = normGray[rowOff + x];
        count++;
        sumVal += val;
        if (val < 190) darkCount++;
      }
    }
  }
  if (count === 0) return 0;

  const darkRatio = darkCount / count;
  const meanDarkness = 1.0 - sumVal / count / 255.0;
  return Number((0.60 * darkRatio + 0.40 * meanDarkness).toFixed(4));
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
}

/**
 * Pré-processa um quadriculado manuscrito da matrícula para o formato canônico MNIST 28x28:
 * recorte interno sem borda -> subtração do papel -> limiarização + limpeza de componentes ->
 * reforço leve de traços finos -> redimensionamento 20x20 mantendo proporção ->
 * centralização pelo centro de massa em 28x28.
 */
function preprocessHandwrittenDigitBox(normGray, w, h, x1, y1, x2, y2) {
  const bw = x2 - x1;
  const bh = y2 - y1;
  const padX = Math.max(3, Math.round(bw * 0.11));
  const padY = Math.max(3, Math.round(bh * 0.10));

  const rx1 = Math.max(0, x1 + padX);
  const ry1 = Math.max(0, y1 + padY);
  const rx2 = Math.min(w, x2 - padX);
  const ry2 = Math.min(h, y2 - padY);
  const cw = rx2 - rx1;
  const ch = ry2 - ry1;
  if (cw < 8 || ch < 8) return { isBlank: true };

  // Coleta intensidades e calcula fundo mediano do quadro
  const rawVals = [];
  for (let y = ry1; y < ry2; y++) {
    const rowOff = y * w;
    for (let x = rx1; x < rx2; x++) {
      rawVals.push(normGray[rowOff + x]);
    }
  }
  const bgMedian = median(rawVals);

  const ink = new Uint8Array(cw * ch);
  let maxInk = 0;
  for (let y = 0; y < ch; y++) {
    const rowOff = (ry1 + y) * w + rx1;
    for (let x = 0; x < cw; x++) {
      const diff = Math.max(0, Math.round(bgMedian - normGray[rowOff + x]));
      ink[y * cw + x] = diff > 255 ? 255 : diff;
      if (diff > maxInk) maxInk = diff;
    }
  }

  // Quadro em branco (sem traço de caneta relevante)
  if (maxInk < 42) return { isBlank: true };

  const thr = Math.max(34, Math.round(maxInk * 0.34));
  const binMat = new cv.Mat(ch, cw, cv.CV_8UC1);
  const labels = new cv.Mat();
  const stats = new cv.Mat();
  const centroids = new cv.Mat();

  let cleanMask = null;
  let fgPatch = null;
  let resized = null;

  try {
    let rawFgCount = 0;
    for (let i = 0; i < ink.length; i++) {
      const on = ink[i] >= thr ? 255 : 0;
      binMat.data[i] = on;
      if (on) rawFgCount++;
    }
    if (rawFgCount < 12 || rawFgCount / (cw * ch) < 0.01) {
      return { isBlank: true };
    }

    const nLabels = cv.connectedComponentsWithStats(binMat, labels, stats, centroids, 8, cv.CV_32S);
    const keep = new Uint8Array(nLabels);
    const minArea = Math.max(5, Math.round(rawFgCount * 0.05));
    let keptArea = 0;
    let minX = cw, minY = ch, maxX = -1, maxY = -1;

    for (let lbl = 1; lbl < nLabels; lbl++) {
      const left = stats.intAt(lbl, cv.CC_STAT_LEFT);
      const top = stats.intAt(lbl, cv.CC_STAT_TOP);
      const width = stats.intAt(lbl, cv.CC_STAT_WIDTH);
      const height = stats.intAt(lbl, cv.CC_STAT_HEIGHT);
      const area = stats.intAt(lbl, cv.CC_STAT_AREA);

      if (area < minArea) continue;

      // Descarta fragmentos retos da borda impressa que eventualmente invadam a margem
      const isLeftRightBorder = (left <= 1 || left + width >= cw - 1) && width <= 2 && height > ch * 0.6;
      const isTopBotBorder = (top <= 1 || top + height >= ch - 1) && height <= 2 && width > cw * 0.6;
      if (isLeftRightBorder || isTopBotBorder) continue;

      keep[lbl] = 1;
      keptArea += area;
      if (left < minX) minX = left;
      if (top < minY) minY = top;
      if (left + width - 1 > maxX) maxX = left + width - 1;
      if (top + height - 1 > maxY) maxY = top + height - 1;
    }

    if (keptArea < 12 || maxX <= minX || maxY <= minY) {
      return { isBlank: true };
    }

    // Máscara dos componentes válidos + leve dilatação para preservar antialiasing das bordas do traço
    cleanMask = new cv.Mat(ch, cw, cv.CV_8UC1);
    const lblData = labels.data32S;
    for (let i = 0; i < ink.length; i++) {
      cleanMask.data[i] = keep[lblData[i]] ? 255 : 0;
    }

    const softKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3));
    const maskDil = new cv.Mat();
    cv.dilate(cleanMask, maskDil, softKernel);
    softKernel.delete();

    // Extrai recorte justo do dígito com intensidade suave de tinta
    const bbx1 = Math.max(0, minX - 1);
    const bby1 = Math.max(0, minY - 1);
    const bbx2 = Math.min(cw - 1, maxX + 1);
    const bby2 = Math.min(ch - 1, maxY + 1);
    const pw = bbx2 - bbx1 + 1;
    const ph = bby2 - bby1 + 1;

    fgPatch = new cv.Mat(ph, pw, cv.CV_8UC1);
    const nonZeroVals = [];
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const idx = (bby1 + y) * cw + (bbx1 + x);
        const v = maskDil.data[idx] ? ink[idx] : 0;
        fgPatch.data[y * pw + x] = v;
        if (v > 0) nonZeroVals.push(v);
      }
    }
    maskDil.delete();

    // Se o traço for de caneta esferográfica fina, reforça ligeiramente para se aproximar do padrão MNIST
    const fillDensity = keptArea / (pw * ph);
    if (Math.max(pw, ph) >= 18 && fillDensity < 0.24) {
      const k2 = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(2, 2));
      cv.dilate(fgPatch, fgPatch, k2);
      k2.delete();
    }

    // Normaliza escala mantendo razão de aspecto para caber em 20x20
    const scale = 20.0 / Math.max(pw, ph);
    const newW = Math.max(1, Math.min(20, Math.round(pw * scale)));
    const newH = Math.max(1, Math.min(20, Math.round(ph * scale)));
    resized = new cv.Mat();
    cv.resize(fgPatch, resized, new cv.Size(newW, newH), 0, 0, scale < 1 ? cv.INTER_AREA : cv.INTER_LINEAR);

    // Normaliza pico de intensidade (percentil 95) para [0..1]
    const rVals = [];
    for (let i = 0; i < resized.data.length; i++) {
      if (resized.data[i] > 5) rVals.push(resized.data[i]);
    }
    if (rVals.length === 0) return { isBlank: true };
    rVals.sort((a, b) => a - b);
    const normMax = Math.max(30, rVals[Math.min(rVals.length - 1, Math.floor(rVals.length * 0.95))]);

    // Centraliza pelo centro de massa em canvas 28x28 (padrão MNIST)
    let sumW = 0, sumX = 0, sumY = 0;
    const normPatch = new Float32Array(newW * newH);
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        const v = Math.min(1.0, resized.data[y * newW + x] / normMax);
        const cleanV = v < 0.08 ? 0 : v;
        normPatch[y * newW + x] = cleanV;
        sumW += cleanV;
        sumX += x * cleanV;
        sumY += y * cleanV;
      }
    }
    if (sumW <= 0) return { isBlank: true };

    const comX = sumX / sumW;
    const comY = sumY / sumW;
    let offX = Math.round(13.5 - comX);
    let offY = Math.round(13.5 - comY);
    offX = Math.max(1, Math.min(27 - newW, offX));
    offY = Math.max(1, Math.min(27 - newH, offY));

    const out28 = new Float32Array(28 * 28);
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        out28[(offY + y) * 28 + (offX + x)] = normPatch[y * newW + x];
      }
    }

    return { isBlank: false, pixels28: out28 };
  } finally {
    binMat.delete();
    labels.delete();
    stats.delete();
    centroids.delete();
    if (cleanMask) cleanMask.delete();
    if (fgPatch) fgPatch.delete();
    if (resized) resized.delete();
  }
}

/**
 * Lê os quadriculados manuscritos da matrícula usando a CNN offline (window.DigitRecognizer)
 * e gera um recorte visual (dataURL) da faixa da matrícula para conferência rápida.
 */
function readHandwrittenMatricula(warped, normGray, matGeom) {
  if (!matGeom || !Array.isArray(matGeom.boxes) || matGeom.boxes.length === 0) {
    return { value: "", status: "SEM_GRADE", digits: [], alerts: [], cropDataUrl: null };
  }

  // Captura recorte limpo da faixa completa da matrícula ANTES de desenhar sobreposições coloridas
  let cropDataUrl = null;
  try {
    const firstB = matGeom.boxes[0];
    const lastB = matGeom.boxes[matGeom.boxes.length - 1];
    const padPx = 10;
    const sx1 = Math.max(0, Math.round(Number(firstB.u1) * (WARP_W - 1)) - padPx);
    const sy1 = Math.max(0, Math.round(Number(firstB.v1) * (WARP_H - 1)) - padPx);
    const sx2 = Math.min(WARP_W, Math.round(Number(lastB.u2) * (WARP_W - 1)) + padPx);
    const sy2 = Math.min(WARP_H, Math.round(Number(lastB.v2) * (WARP_H - 1)) + padPx);
    const stripRoi = warped.roi(new cv.Rect(sx1, sy1, sx2 - sx1, sy2 - sy1));
    const tmpCanvas = document.createElement("canvas");
    cv.imshow(tmpCanvas, stripRoi);
    cropDataUrl = tmpCanvas.toDataURL("image/png");
    stripRoi.delete();
  } catch {}

  const hasModel = typeof window.DigitRecognizer !== "undefined" && typeof window.DigitRecognizer.predictDigit === "function";
  const digits = [];
  const lowConfAlerts = [];
  let blankCount = 0;
  let warnCount = 0;

  for (let i = 0; i < matGeom.boxes.length; i++) {
    const b = matGeom.boxes[i];
    const x1 = Math.round(Number(b.u1) * (WARP_W - 1));
    const y1 = Math.round(Number(b.v1) * (WARP_H - 1));
    const x2 = Math.round(Number(b.u2) * (WARP_W - 1));
    const y2 = Math.round(Number(b.v2) * (WARP_H - 1));

    const prep = preprocessHandwrittenDigitBox(normGray, WARP_W, WARP_H, x1, y1, x2, y2);

    if (prep.isBlank) {
      blankCount++;
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(6, 182, 212, 200), 1);
      digits.push({ col: i + 1, detected: null, confidence: 0, status: "BRANCO" });
      continue;
    }

    if (!hasModel) {
      warnCount++;
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(245, 158, 11, 255), 2);
      digits.push({ col: i + 1, detected: "?", confidence: 0, status: "SEM_MODELO" });
      continue;
    }

    const pred = window.DigitRecognizer.predictDigit(prep.pixels28);
    const isOk = pred.confidence >= DIGIT_CONF_OK && pred.margin >= DIGIT_MARGIN_OK;

    if (isOk) {
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(22, 163, 74, 255), 2);
      cv.putText(
        warped,
        pred.digit,
        new cv.Point(x1 + 10, Math.max(14, y1 - 5)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        new cv.Scalar(22, 163, 74, 255),
        2
      );
      digits.push({ col: i + 1, detected: pred.digit, confidence: pred.confidence, status: "OK" });
    } else {
      warnCount++;
      const pct = Math.round(pred.confidence * 100);
      lowConfAlerts.push(`Matrícula dígito ${i + 1}: conferir "${pred.digit}" (${pct}%)`);
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(245, 158, 11, 255), 2);
      cv.putText(
        warped,
        `${pred.digit}?`,
        new cv.Point(x1 + 5, Math.max(14, y1 - 5)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.52,
        new cv.Scalar(217, 119, 6, 255),
        2
      );
      digits.push({ col: i + 1, detected: pred.digit, confidence: pred.confidence, status: "DUVIDA" });
    }
  }

  const totalBoxes = matGeom.boxes.length;
  if (blankCount === totalBoxes) {
    return {
      value: "",
      status: "BRANCO",
      digits,
      alerts: ["Matrícula: em branco"],
      cropDataUrl,
    };
  }

  const alerts = [...lowConfAlerts];
  if (blankCount > 0) {
    const blankCols = digits.filter((d) => d.status === "BRANCO").map((d) => d.col);
    alerts.push(`Matrícula: quadro(s) em branco na(s) posição(ões) ${blankCols.join(", ")}`);
  }

  const value = digits.map((d) => (d.detected !== null ? d.detected : "_")).join("");
  const overallStatus = warnCount === 0 && blankCount === 0 ? "OK" : "REVISAR";

  return { value, status: overallStatus, digits, alerts, cropDataUrl };
}

/**
 * Lê os quadriculados manuscritos do Nome usando a CNN offline A-Z (window.LetterRecognizer).
 * Quadros em branco viram espaços entre palavras; espaços consecutivos são compactados e removidos nas pontas.
 */
function readHandwrittenName(warped, normGray, nameGeom) {
  if (!nameGeom || !Array.isArray(nameGeom.boxes) || nameGeom.boxes.length === 0) {
    return { value: "", status: "SEM_GRADE", chars: [], alerts: [], cropDataUrl: null };
  }

  // Captura recorte limpo da faixa completa do nome ANTES de desenhar sobreposições
  let cropDataUrl = null;
  try {
    const firstB = nameGeom.boxes[0];
    const lastB = nameGeom.boxes[nameGeom.boxes.length - 1];
    const padPx = 8;
    const sx1 = Math.max(0, Math.round(Number(firstB.u1) * (WARP_W - 1)) - padPx);
    const sy1 = Math.max(0, Math.round(Number(firstB.v1) * (WARP_H - 1)) - padPx);
    const sx2 = Math.min(WARP_W, Math.round(Number(lastB.u2) * (WARP_W - 1)) + padPx);
    const sy2 = Math.min(WARP_H, Math.round(Number(lastB.v2) * (WARP_H - 1)) + padPx);
    const stripRoi = warped.roi(new cv.Rect(sx1, sy1, sx2 - sx1, sy2 - sy1));
    const tmpCanvas = document.createElement("canvas");
    cv.imshow(tmpCanvas, stripRoi);
    cropDataUrl = tmpCanvas.toDataURL("image/png");
    stripRoi.delete();
  } catch {}

  const hasModel =
    typeof window.LetterRecognizer !== "undefined" &&
    typeof window.LetterRecognizer.predictLetter === "function";

  const chars = [];
  let nonBlankCount = 0;
  let lowConfCount = 0;

  for (let i = 0; i < nameGeom.boxes.length; i++) {
    const b = nameGeom.boxes[i];
    const x1 = Math.round(Number(b.u1) * (WARP_W - 1));
    const y1 = Math.round(Number(b.v1) * (WARP_H - 1));
    const x2 = Math.round(Number(b.u2) * (WARP_W - 1));
    const y2 = Math.round(Number(b.v2) * (WARP_H - 1));

    const prep = preprocessHandwrittenDigitBox(normGray, WARP_W, WARP_H, x1, y1, x2, y2);

    if (prep.isBlank) {
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(6, 182, 212, 160), 1);
      chars.push({ col: i + 1, detected: " ", confidence: 1, status: "ESPACO" });
      continue;
    }

    nonBlankCount++;
    if (!hasModel) {
      lowConfCount++;
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(245, 158, 11, 255), 2);
      chars.push({ col: i + 1, detected: "?", confidence: 0, status: "SEM_MODELO" });
      continue;
    }

    const pred = window.LetterRecognizer.predictLetter(prep.pixels28);
    const isOk = pred.confidence >= LETTER_CONF_OK;

    if (isOk) {
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(22, 163, 74, 255), 2);
      cv.putText(
        warped,
        pred.letter,
        new cv.Point(x1 + 6, Math.min(WARP_H - 4, y2 + 13)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.45,
        new cv.Scalar(22, 163, 74, 255),
        1
      );
      chars.push({ col: i + 1, detected: pred.letter, confidence: pred.confidence, status: "OK" });
    } else {
      lowConfCount++;
      cv.rectangle(warped, new cv.Point(x1, y1), new cv.Point(x2, y2), new cv.Scalar(245, 158, 11, 255), 2);
      cv.putText(
        warped,
        pred.letter,
        new cv.Point(x1 + 6, Math.min(WARP_H - 4, y2 + 13)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.45,
        new cv.Scalar(217, 119, 6, 255),
        1
      );
      chars.push({ col: i + 1, detected: pred.letter, confidence: pred.confidence, status: "DUVIDA" });
    }
  }

  if (nonBlankCount === 0) {
    return { value: "", status: "BRANCO", chars, alerts: [], cropDataUrl };
  }

  // Converte quadros vazios em espaço simples e limpa espaços nas extremidades
  const rawStr = chars.map((c) => c.detected).join("");
  const value = rawStr.replace(/\s+/g, " ").trim();
  const alerts = lowConfCount > 0 ? [`Nome: conferir ${lowConfCount} letra(s) com baixa confiança`] : [];

  return {
    value,
    status: lowConfCount === 0 ? "OK" : "REVISAR",
    chars,
    alerts,
    cropDataUrl,
  };
}

function resolveGradingScale(qrWeights, qrExamValue, loadedMeta, overrideValue) {
  let weights = [...qrWeights];
  let metaValue = null;

  if (loadedMeta) {
    if (Array.isArray(loadedMeta.weights) && loadedMeta.weights.length === weights.length) {
      weights = loadedMeta.weights.map(Number);
    }
    if (loadedMeta.exam_value !== null && loadedMeta.exam_value !== undefined) {
      metaValue = Number(loadedMeta.exam_value);
    }
  }

  const hasCustomWeights = weights.some((w) => Math.abs(w - 1.0) > 1e-9);
  let maxGrade;
  if (overrideValue !== null) maxGrade = overrideValue;
  else if (metaValue !== null) maxGrade = metaValue;
  else if (qrExamValue !== null) maxGrade = qrExamValue;
  else if (hasCustomWeights) maxGrade = weights.reduce((s, w) => s + w, 0);
  else maxGrade = 100.0;

  const sumW = weights.reduce((s, w) => s + w, 0);
  const pointsPerQ = weights.map((w) => maxGrade * (w / sumW));
  return { maxGrade, pointsPerQ };
}

// -------------------------------------------------------------------------
// Processamento a partir de Canvas / Imagem
// -------------------------------------------------------------------------
function loadImageToCanvas(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      const maxDim = 2400;
      const scale = Math.min(1.0, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Não foi possível decodificar a imagem "${file.name}".`));
    };
    img.src = url;
  });
}

async function processCanvasSource(sourceCanvas, fileName) {
  const secret = document.getElementById("secretInput").value;

  const srcMat = cv.imread(sourceCanvas);
  let warped = null;

  try {
    warped = findFiducialsAndWarp(srcMat);
    const qrResult = decodeQrWithOrientationCheck(warped);
    warped = qrResult.warped;

    const parts = qrResult.payload.split("|");
    if (parts.length !== 4) {
      throw new Error(`Formato inesperado no QR Code: "${qrResult.payload}"`);
    }
    const [examId, variantCode, copyCode, token] = parts;

    const { answers: answerKey, weights: qrWeights, examValue: qrExamValue } =
      await decodeQrToken(token, secret, examId, variantCode);

    const numQuestions = answerKey.length;
    const { maxGrade, pointsPerQ } = resolveGradingScale(
      qrWeights,
      qrExamValue,
      null,
      null
    );

    const geom = fallbackBubbleLayout(numQuestions, DEFAULT_CHOICES);

    const bubblesMap = geom.bubbles;
    const rBubbleU =
      geom.bubble_radius_u !== undefined
        ? Number(geom.bubble_radius_u)
        : Number(geom.radius_mm || BUBBLE_RADIUS_MM) / OMR_WIDTH_MM;
    const rPx = rBubbleU * (WARP_W - 1);
    const normGray = preprocessForOMR(warped);

    // Leitura manuscrita (CNN) dos quadriculados da matrícula (11 dígitos) e do nome (24 letras)
    const matGeom =
      geom.matricula && Array.isArray(geom.matricula.boxes)
        ? geom.matricula
        : fallbackMatriculaLayout(MATRICULA_DIGITS_DEFAULT);
    const matriculaResult = readHandwrittenMatricula(warped, normGray, matGeom);

    const nomeGeom =
      geom.nome && Array.isArray(geom.nome.boxes)
        ? geom.nome
        : fallbackNomeLayout(NOME_CHARS_DEFAULT);
    const nomeResult = readHandwrittenName(warped, normGray, nomeGeom);

    // Círculos cianos de conferência do alinhamento em todas as bolhas esperadas
    const radDraw = Math.round(rPx) + 3;
    for (let qIdx = 0; qIdx < numQuestions; qIdx++) {
      const qKey = String(qIdx + 1).padStart(2, "0");
      const qBubbles = bubblesMap[qKey];
      for (const info of Object.values(qBubbles)) {
        const cx = Math.round(Number(info.u) * (WARP_W - 1));
        const cy = Math.round(Number(info.v) * (WARP_H - 1));
        cv.circle(warped, new cv.Point(cx, cy), radDraw, new cv.Scalar(6, 182, 212, 200), 1);
      }
    }

    const readings = [];
    const alerts = [...matriculaResult.alerts, ...nomeResult.alerts];
    let correctCount = 0;
    let finalGrade = 0;

    for (let qIdx = 0; qIdx < numQuestions; qIdx++) {
      const qNum = qIdx + 1;
      const qKey = String(qNum).padStart(2, "0");
      const expectedLetter = answerKey[qIdx];
      const qMaxPts = pointsPerQ[qIdx];
      const qBubbles = bubblesMap[qKey];

      const scores = {};
      const coords = {};
      for (const [letter, info] of Object.entries(qBubbles)) {
        const cx = Number(info.u) * (WARP_W - 1);
        const cy = Number(info.v) * (WARP_H - 1);
        coords[letter] = { x: Math.round(cx), y: Math.round(cy) };
        scores[letter] = measureBubbleScore(normGray, WARP_W, WARP_H, cx, cy, rPx);
      }

      const sortedItems = Object.entries(scores).sort((a, b) => b[1] - a[1]);
      const baseline = median(Object.values(scores));
      const [top1Letter, top1Score] = sortedItems[0];
      const top2Score = sortedItems.length > 1 ? sortedItems[1][1] : 0;

      const strong = sortedItems
        .filter(([, sc]) => sc >= THRESH_MARKED_ABS && sc - baseline >= THRESH_MARKED_DELTA)
        .map(([ltr]) => ltr);

      const weak = sortedItems
        .filter(
          ([ltr, sc]) =>
            !strong.includes(ltr) &&
            sc >= THRESH_WEAK_ABS &&
            sc - baseline >= THRESH_WEAK_DELTA
        )
        .map(([ltr]) => ltr);

      let detected = null;
      let status = "ERRO";
      let earnedPts = 0;

      if (strong.length === 1 && weak.length === 0 && top1Score - top2Score >= MIN_GAP_TOP2) {
        detected = strong[0];
        if (detected === expectedLetter) {
          status = "OK";
          correctCount++;
          earnedPts = qMaxPts;
          finalGrade += earnedPts;
        } else {
          status = "ERRO";
        }
      } else if (strong.length >= 2) {
        status = "RASURA";
        alerts.push(`Q${qKey}: dupla marcação (${strong.join(", ")})`);
      } else if (strong.length === 0 && weak.length === 0) {
        status = "BRANCO";
        alerts.push(`Q${qKey}: em branco`);
      } else {
        status = "AMBIGUA";
        const sus = [...strong, ...weak].join(", ") || top1Letter;
        alerts.push(`Q${qKey}: marcação fraca/ambígua (${sus})`);
      }

      readings.push({
        qNum,
        expected: expectedLetter,
        detected,
        status,
        maxPoints: qMaxPts,
        earnedPoints: earnedPts,
        scores,
      });

      const expPt = coords[expectedLetter];
      if (status === "OK") {
        cv.circle(warped, new cv.Point(expPt.x, expPt.y), radDraw, new cv.Scalar(22, 163, 74, 255), 3);
      } else if (status === "ERRO" && detected) {
        const detPt = coords[detected];
        cv.circle(warped, new cv.Point(detPt.x, detPt.y), radDraw, new cv.Scalar(220, 38, 38, 255), 3);
        cv.circle(warped, new cv.Point(expPt.x, expPt.y), radDraw, new cv.Scalar(37, 99, 235, 255), 3);
      } else {
        const toMark = strong.length + weak.length > 0 ? [...strong, ...weak] : [expectedLetter];
        for (const ltr of toMark) {
          const pt = coords[ltr];
          cv.circle(warped, new cv.Point(pt.x, pt.y), radDraw + 1, new cv.Scalar(245, 158, 11, 255), 3);
        }
      }
    }

    const scorePct = maxGrade > 0 ? (100.0 * finalGrade) / maxGrade : 0;
    cv.imshow("previewCanvas", warped);

    return {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toISOString(),
      fileName,
      matricula: matriculaResult.value,
      matriculaStatus: matriculaResult.status,
      matriculaDigits: matriculaResult.digits,
      matriculaCropUrl: matriculaResult.cropDataUrl,
      student: nomeResult.value,
      nomeStatus: nomeResult.status,
      nomeChars: nomeResult.chars,
      nomeCropUrl: nomeResult.cropDataUrl,
      examId,
      variant: variantCode,
      copyCode,
      correctCount,
      totalQuestions: numQuestions,
      finalGrade: Number(finalGrade.toFixed(2)),
      maxGrade: Number(maxGrade.toFixed(2)),
      scorePct: Number(scorePct.toFixed(2)),
      alerts,
      responses: readings.map((r) => r.detected || "-").join(""),
      readings,
    };
  } finally {
    srcMat.delete();
    if (warped) warped.delete();
  }
}

async function processSheetFile(file) {
  const offscreen = await loadImageToCanvas(file);
  return processCanvasSource(offscreen, file.name);
}

// -------------------------------------------------------------------------
// Câmera ao Vivo com Alinhamento em Tempo Real (getUserMedia)
// -------------------------------------------------------------------------
function drawLiveOverlay(overlayCanvas, videoEl, quadPtsOrig, srcW, srcH) {
  const dpr = window.devicePixelRatio || 1;
  const dispW = overlayCanvas.clientWidth || videoEl.clientWidth || 640;
  const dispH = overlayCanvas.clientHeight || videoEl.clientHeight || 480;
  if (dispW <= 0 || dispH <= 0) return;

  if (overlayCanvas.width !== Math.round(dispW * dpr) || overlayCanvas.height !== Math.round(dispH * dpr)) {
    overlayCanvas.width = Math.round(dispW * dpr);
    overlayCanvas.height = Math.round(dispH * dpr);
  }

  const ctx = overlayCanvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, dispW, dispH);

  // Calcula mapeamento object-fit: contain entre (srcW, srcH) e (dispW, dispH)
  const scale = Math.min(dispW / srcW, dispH / srcH);
  const drawW = srcW * scale;
  const drawH = srcH * scale;
  const offX = (dispW - drawW) * 0.5;
  const offY = (dispH - drawH) * 0.5;

  const toDisp = (p) => ({
    x: offX + p.x * scale,
    y: offY + p.y * scale,
  });

  if (quadPtsOrig && quadPtsOrig.length === 4) {
    const pts = quadPtsOrig.map(toDisp);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath();
    ctx.stroke();

    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = "#22c55e";
      ctx.beginPath();
      ctx.arc(pts[i].x, pts[i].y, 7, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#06b6d4";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pts[i].x, pts[i].y, 13, 0, Math.PI * 2);
      ctx.stroke();
    }
  } else {
    // Guia suave enquanto procura os 4 quadros de alinhamento
    const padX = drawW * 0.1;
    const padY = drawH * 0.08;
    const gx = offX + padX;
    const gy = offY + padY;
    const gw = drawW - 2 * padX;
    const gh = drawH - 2 * padY;
    const arm = Math.min(gw, gh) * 0.08;

    ctx.strokeStyle = "rgba(6, 182, 212, 0.75)";
    ctx.lineWidth = 2.5;
    const corners = [
      [gx, gy, 1, 1],
      [gx + gw, gy, -1, 1],
      [gx + gw, gy + gh, -1, -1],
      [gx, gy + gh, 1, -1],
    ];
    for (const [cx, cy, dx, dy] of corners) {
      ctx.beginPath();
      ctx.moveTo(cx + dx * arm, cy);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx, cy + dy * arm);
      ctx.stroke();
    }
  }

  ctx.restore();
}

async function startLiveCamera() {
  const liveWrap = document.getElementById("liveCameraWrap");
  const videoEl = document.getElementById("liveVideo");
  const overlayEl = document.getElementById("liveOverlay");
  const badgeEl = document.getElementById("liveAlignBadge");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Câmera ao vivo não suportada neste navegador/contexto (use HTTPS ou Tirar Foto).");
  }

  stopLiveCamera();
  liveStream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    audio: false,
  });

  // Ativa autofoco contínuo quando suportado pela câmera do celular
  try {
    const track = liveStream.getVideoTracks()[0];
    const caps = track && typeof track.getCapabilities === "function" ? track.getCapabilities() : null;
    if (caps && Array.isArray(caps.focusMode) && caps.focusMode.includes("continuous")) {
      await track.applyConstraints({ advanced: [{ focusMode: "continuous" }] });
    }
  } catch {}

  videoEl.srcObject = liveStream;
  liveWrap.classList.remove("hidden");
  await videoEl.play();

  const workCanvas = document.createElement("canvas");
  const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });
  liveRunning = true;
  lastLiveQuad = null;

  let lastDetectTime = 0;
  let missedFrames = 0;
  let stableFrames = 0;

  const tick = (now) => {
    if (!liveRunning) return;

    const vw = videoEl.videoWidth || 0;
    const vh = videoEl.videoHeight || 0;

    if (vw > 0 && vh > 0 && now - lastDetectTime > 120) {
      lastDetectTime = now;
      const targetW = Math.min(720, vw);
      const targetH = Math.round((vh * targetW) / vw);
      workCanvas.width = targetW;
      workCanvas.height = targetH;
      workCtx.drawImage(videoEl, 0, 0, targetW, targetH);

      let frameMat = null;
      try {
        frameMat = cv.imread(workCanvas);
        const found = detectFiducialQuad(frameMat, 720, true);
        if (found) {
          const sx = vw / targetW;
          const sy = vh / targetH;
          const newQuad = found.ptsOrig.map((p) => ({ x: p.x * sx, y: p.y * sy }));
          missedFrames = 0;

          if (lastLiveQuad && lastLiveQuad.length === 4) {
            const maxJump = Math.max(...newQuad.map((p, i) => dist(p, lastLiveQuad[i])));
            if (maxJump < Math.max(vw, vh) * 0.04) {
              // Suavização exponencial para evitar trepidação visual na prévia ao vivo
              lastLiveQuad = newQuad.map((p, i) => ({
                x: 0.45 * p.x + 0.55 * lastLiveQuad[i].x,
                y: 0.45 * p.y + 0.55 * lastLiveQuad[i].y,
              }));
              stableFrames++;
            } else {
              lastLiveQuad = newQuad;
              stableFrames = 1;
            }
          } else {
            lastLiveQuad = newQuad;
            stableFrames = 1;
          }

          if (stableFrames >= 3) {
            badgeEl.textContent = "4 marcadores travados — pronto para capturar!";
          } else {
            badgeEl.textContent = "Alinhando 4 marcadores — mantenha firme...";
          }
          badgeEl.className = "live-badge ok";
        } else {
          missedFrames++;
          stableFrames = 0;
          // Histerese de 3 frames para não piscar ao fotografar tela ou mover levemente a mão
          if (missedFrames > 3) {
            lastLiveQuad = null;
            badgeEl.textContent = "Procurando os 4 quadros de alinhamento...";
            badgeEl.className = "live-badge warn";
          }
        }
      } catch {
        missedFrames++;
        if (missedFrames > 3) lastLiveQuad = null;
      } finally {
        if (frameMat) frameMat.delete();
      }

      drawLiveOverlay(overlayEl, videoEl, lastLiveQuad, vw, vh);
    }

    liveRafId = requestAnimationFrame(tick);
  };

  liveRafId = requestAnimationFrame(tick);
}

function stopLiveCamera() {
  liveRunning = false;
  if (liveRafId !== null) {
    cancelAnimationFrame(liveRafId);
    liveRafId = null;
  }
  if (liveStream) {
    for (const track of liveStream.getTracks()) track.stop();
    liveStream = null;
  }
  const videoEl = document.getElementById("liveVideo");
  if (videoEl) videoEl.srcObject = null;
  const liveWrap = document.getElementById("liveCameraWrap");
  if (liveWrap) liveWrap.classList.add("hidden");
}

async function captureFromLiveCamera() {
  const videoEl = document.getElementById("liveVideo");
  const vw = videoEl.videoWidth || 0;
  const vh = videoEl.videoHeight || 0;
  if (!liveStream || vw === 0 || vh === 0) {
    throw new Error("Câmera ao vivo não está pronta.");
  }

  const maxDim = 2400;
  const scale = Math.min(1.0, maxDim / Math.max(vw, vh));
  const snapCanvas = document.createElement("canvas");
  snapCanvas.width = Math.round(vw * scale);
  snapCanvas.height = Math.round(vh * scale);
  const ctx = snapCanvas.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);

  stopLiveCamera();
  setStatus("Processando captura ao vivo...", "");
  const res = await processCanvasSource(snapCanvas, `camera_${new Date().toISOString().slice(11, 19).replace(/:/g, "-")}.jpg`);
  savedResults.unshift(res);
  persistResults();
  renderLastResult(res);
  renderHistory();
  setStatus("Leitura concluída (captura ao vivo).", "ok");
}

// -------------------------------------------------------------------------
// Interface, Persistência Local e Exportação CSV
// -------------------------------------------------------------------------
function setStatus(msg, type = "") {
  const el = document.getElementById("processStatus");
  el.textContent = msg;
  el.className = `status-msg ${type}`.trim();
  el.classList.remove("hidden");
}

function saveConfig() {
  const cfg = {
    secret: document.getElementById("secretInput").value,
  };
  localStorage.setItem(STORAGE_CONFIG_KEY, JSON.stringify(cfg));
}

function loadConfig() {
  try {
    const cfg = JSON.parse(localStorage.getItem(STORAGE_CONFIG_KEY) || "null");
    if (!cfg) return;
    if (cfg.secret !== undefined) document.getElementById("secretInput").value = cfg.secret;
  } catch {}
}

function decodeBase64Utf8(b64Raw) {
  const cleaned = String(b64Raw || "").trim();
  if (!cleaned) throw new Error("Chave vazia no arquivo .txt.");
  const bin = atob(cleaned);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
}

function parseSummaryTxt(text) {
  const clean = String(text || "").replace(/^\uFEFF/, "");
  const keyMatch = clean.match(/^\s*Chave(?:\s*\([^)]*\))?\s*:\s*(.+?)\s*$/im);
  if (!keyMatch || !keyMatch[1]) {
    throw new Error("Campo 'Chave' não encontrado no arquivo .txt.");
  }
  const secret = decodeBase64Utf8(keyMatch[1]);
  const idMatch = clean.match(/^\s*ID\s+da\s+prova\s*:\s*(.+?)\s*$/im);
  return {
    secret,
    examId: idMatch ? idMatch[1].trim() : "",
  };
}

function persistResults() {
  const slim = savedResults.map(
    ({ readings, matriculaDigits, matriculaCropUrl, nomeChars, nomeCropUrl, ...rest }) => rest
  );
  localStorage.setItem(STORAGE_RESULTS_KEY, JSON.stringify(slim));
}

function loadResults() {
  try {
    savedResults = JSON.parse(localStorage.getItem(STORAGE_RESULTS_KEY) || "[]");
  } catch {
    savedResults = [];
  }
}

function renderLastResult(res) {
  currentRecordId = res.id;
  document.getElementById("resultCard").classList.remove("hidden");
  const matInput = document.getElementById("matriculaInput");
  if (matInput) matInput.value = res.matricula || "";
  document.getElementById("studentInput").value = res.student || "";

  document.getElementById("metricsBox").innerHTML = `
    <div class="metric"><small>Matrícula (OCR)</small><strong>${res.matricula || "—"}</strong></div>
    <div class="metric"><small>Exame</small><strong>${res.examId}</strong></div>
    <div class="metric"><small>Variante / Cópia</small><strong>${formatVariantLabel(res.variant)} | ${res.copyCode}</strong></div>
    <div class="metric"><small>Acertos</small><strong>${res.correctCount} / ${res.totalQuestions}</strong></div>
    <div class="metric"><small>Nota Final</small><strong>${res.finalGrade.toFixed(2)} / ${res.maxGrade.toFixed(2)}</strong></div>
    <div class="metric"><small>Aproveitamento</small><strong>${res.scorePct.toFixed(1)}%</strong></div>
  `;

  // Renderiza o recorte manuscrito da matrícula e chips de confiança por dígito
  const matPreviewWrap = document.getElementById("matriculaPreviewWrap");
  const matCropCanvas = document.getElementById("matriculaCropCanvas");
  const matChipsEl = document.getElementById("matriculaDigitChips");
  if (matPreviewWrap && matCropCanvas && res.matriculaCropUrl) {
    matPreviewWrap.classList.remove("hidden");
    const img = new Image();
    img.onload = () => {
      matCropCanvas.width = img.naturalWidth;
      matCropCanvas.height = img.naturalHeight;
      const ctx = matCropCanvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
    };
    img.src = res.matriculaCropUrl;

    if (matChipsEl && Array.isArray(res.matriculaDigits)) {
      matChipsEl.innerHTML = res.matriculaDigits
        .map((d) => {
          if (d.status === "BRANCO") {
            return `<span class="digit-chip blank">D${d.col}: _</span>`;
          }
          const cls = d.status === "OK" ? "digit-chip" : "digit-chip warn";
          const pct = Math.round((d.confidence || 0) * 100);
          return `<span class="${cls}">${d.detected} (${pct}%)</span>`;
        })
        .join("");
    }
  } else if (matPreviewWrap) {
    matPreviewWrap.classList.add("hidden");
  }

  // Renderiza o recorte manuscrito do Nome e chips de confiança por letra
  const nomePreviewWrap = document.getElementById("nomePreviewWrap");
  const nomeCropCanvas = document.getElementById("nomeCropCanvas");
  const nomeChipsEl = document.getElementById("nomeLetterChips");
  if (nomePreviewWrap && nomeCropCanvas && res.nomeCropUrl) {
    nomePreviewWrap.classList.remove("hidden");
    const imgN = new Image();
    imgN.onload = () => {
      nomeCropCanvas.width = imgN.naturalWidth;
      nomeCropCanvas.height = imgN.naturalHeight;
      const ctx = nomeCropCanvas.getContext("2d");
      ctx.drawImage(imgN, 0, 0);
    };
    imgN.src = res.nomeCropUrl;

    if (nomeChipsEl && Array.isArray(res.nomeChars)) {
      // Exibe até o último caractere não vazio (para não poluir com espaços finais)
      let lastNonBlank = -1;
      for (let i = res.nomeChars.length - 1; i >= 0; i--) {
        if (res.nomeChars[i].status !== "ESPACO") {
          lastNonBlank = i;
          break;
        }
      }
      if (lastNonBlank < 0) {
        nomeChipsEl.innerHTML = `<span class="digit-chip blank">Nome em branco</span>`;
      } else {
        nomeChipsEl.innerHTML = res.nomeChars
          .slice(0, lastNonBlank + 1)
          .map((c) => {
            if (c.status === "ESPACO") {
              return `<span class="digit-chip blank">␣</span>`;
            }
            const cls = c.status === "OK" ? "digit-chip" : "digit-chip warn";
            const pct = Math.round((c.confidence || 0) * 100);
            return `<span class="${cls}">${c.detected} (${pct}%)</span>`;
          })
          .join("");
      }
    }
  } else if (nomePreviewWrap) {
    nomePreviewWrap.classList.add("hidden");
  }

  const alertsBox = document.getElementById("alertsBox");
  if (res.alerts.length > 0) {
    alertsBox.innerHTML = `<strong>Alertas para revisão (${res.alerts.length}):</strong><br>${res.alerts.join(" &bull; ")}`;
    alertsBox.classList.remove("hidden");
  } else {
    alertsBox.classList.add("hidden");
  }

  const tbody = document.getElementById("detailBody");
  tbody.innerHTML = (res.readings || [])
    .map((r) => {
      const scStr = Object.entries(r.scores)
        .map(([k, v]) => `${k}:${v.toFixed(2)}`)
        .join(" ");
      return `<tr>
        <td>${String(r.qNum).padStart(2, "0")}</td>
        <td>${r.status}</td>
        <td>${r.detected || "-"}</td>
        <td>${r.expected}</td>
        <td>${r.earnedPoints.toFixed(2)}/${r.maxPoints.toFixed(2)}</td>
        <td style="font-family:monospace; font-size:0.78rem;">${scStr}</td>
      </tr>`;
    })
    .join("");
}

function renderHistory() {
  document.getElementById("countSaved").textContent = String(savedResults.length);
  document.getElementById("btnExportCsv").disabled = savedResults.length === 0;
  document.getElementById("btnClearAll").disabled = savedResults.length === 0;

  const tbody = document.getElementById("historyBody");
  if (savedResults.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="color:var(--muted); text-align:center;">Nenhuma folha corrigida ainda.</td></tr>`;
    return;
  }

  tbody.innerHTML = savedResults
    .map((r) => {
      const badge =
        r.alerts.length === 0
          ? `<span class="tag tag-ok">Limpa</span>`
          : `<span class="tag tag-warn">${r.alerts.length} alerta(s)</span>`;
      return `<tr>
        <td style="font-family:monospace;">${r.matricula || "<span style='color:#9ca3af'>—</span>"}</td>
        <td>${r.student || "<span style='color:#9ca3af'>—</span>"}</td>
        <td>${r.examId}</td>
        <td>${formatVariantLabel(r.variant)}</td>
        <td>${r.copyCode}</td>
        <td>${r.correctCount}/${r.totalQuestions}</td>
        <td><strong>${r.finalGrade.toFixed(2)}</strong>/${r.maxGrade.toFixed(2)}</td>
        <td>${badge}</td>
        <td><button class="btn btn-secondary" style="padding:4px 8px; font-size:0.78rem;" data-del="${r.id}">X</button></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll("button[data-del]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-del");
      savedResults = savedResults.filter((x) => x.id !== id);
      persistResults();
      renderHistory();
    });
  });
}

function exportCsv() {
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const header = [
    "Matricula",
    "Aluno",
    "Exame",
    "Variante",
    "Copia",
    "Acertos",
    "Total_Questoes",
    "Nota_Final",
    "Valor_Maximo",
    "Nota_Pct",
    "Alertas",
    "Respostas",
    "Arquivo",
  ];
  const lines = [header.join(",")];
  for (const r of savedResults) {
    lines.push(
      [
        r.matricula || "",
        r.student || "",
        r.examId,
        formatVariantLabel(r.variant),
        r.copyCode,
        r.correctCount,
        r.totalQuestions,
        r.finalGrade.toFixed(2),
        r.maxGrade.toFixed(2),
        r.scorePct.toFixed(2),
        r.alerts.join(" | "),
        r.responses,
        r.fileName,
      ]
        .map(esc)
        .join(",")
    );
  }
  const blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `notas_omr_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  let okCount = 0;
  let errCount = 0;
  let lastErr = "";

  for (let i = 0; i < files.length; i++) {
    setStatus(`Processando ${i + 1}/${files.length}: ${files[i].name}...`);
    try {
      const res = await processSheetFile(files[i]);
      savedResults.unshift(res);
      persistResults();
      renderLastResult(res);
      renderHistory();
      okCount++;
    } catch (err) {
      errCount++;
      lastErr = err.message || String(err);
    }
  }

  if (errCount === 0) {
    setStatus(`Leitura concluída (${okCount} folha(s) processada(s)).`, "ok");
  } else if (okCount > 0) {
    setStatus(`${okCount} lida(s), ${errCount} falha(s). Último erro: ${lastErr}`, "error");
  } else {
    setStatus(`Falha na leitura: ${lastErr}`, "error");
  }
}

// -------------------------------------------------------------------------
// Eventos da Página
// -------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
  loadConfig();
  loadResults();
  renderHistory();

  document.getElementById("secretInput").addEventListener("change", saveConfig);

  document.getElementById("summaryTxtInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    const infoEl = document.getElementById("metaInfo");
    if (!file) {
      infoEl.textContent = "";
      return;
    }
    try {
      const parsed = parseSummaryTxt(await file.text());
      document.getElementById("secretInput").value = parsed.secret;
      saveConfig();
      const idLabel = parsed.examId ? ` (${parsed.examId})` : "";
      infoEl.textContent = `Resumo carregado${idLabel}: chave aplicada automaticamente.`;
      infoEl.style.color = "var(--ok)";
    } catch (err) {
      infoEl.textContent = `Erro ao ler resumo .txt: ${err.message || err}`;
      infoEl.style.color = "var(--err)";
    }
  });

  const cameraInput = document.getElementById("cameraInput");
  const galleryInput = document.getElementById("galleryInput");

  const btnLiveCam = document.getElementById("btnLiveCam");
  const btnSnapLive = document.getElementById("btnSnapLive");
  const btnStopLive = document.getElementById("btnStopLive");

  if (btnLiveCam) {
    btnLiveCam.addEventListener("click", async () => {
      try {
        await startLiveCamera();
      } catch (err) {
        setStatus(err.message || String(err), "error");
      }
    });
  }
  if (btnSnapLive) {
    btnSnapLive.addEventListener("click", async () => {
      try {
        await captureFromLiveCamera();
      } catch (err) {
        setStatus(err.message || String(err), "error");
      }
    });
  }
  if (btnStopLive) {
    btnStopLive.addEventListener("click", () => stopLiveCamera());
  }

  document.getElementById("btnCamera").addEventListener("click", () => cameraInput.click());
  document.getElementById("btnGallery").addEventListener("click", () => galleryInput.click());

  cameraInput.addEventListener("change", (e) => {
    handleFiles(e.target.files);
    e.target.value = "";
  });
  galleryInput.addEventListener("change", (e) => {
    handleFiles(e.target.files);
    e.target.value = "";
  });

  document.getElementById("btnSaveStudent").addEventListener("click", () => {
    if (!currentRecordId) return;
    const matInput = document.getElementById("matriculaInput");
    const matVal = matInput ? matInput.value.trim() : "";
    const name = document.getElementById("studentInput").value.trim();
    const rec = savedResults.find((x) => x.id === currentRecordId);
    if (rec) {
      rec.matricula = matVal;
      rec.student = name;
      persistResults();
      renderLastResult(rec);
      renderHistory();
      setStatus(`Identificação salva para ${rec.copyCode}.`, "ok");
    }
  });

  document.getElementById("btnExportCsv").addEventListener("click", exportCsv);
  document.getElementById("btnClearAll").addEventListener("click", () => {
    if (!confirm("Apagar todas as correções salvas neste aparelho?")) return;
    savedResults = [];
    persistResults();
    renderHistory();
    document.getElementById("resultCard").classList.add("hidden");
  });

  window.addEventListener("beforeunload", () => stopLiveCamera());

  try {
    await waitForOpenCV();
    document.getElementById("cvStatus").textContent = "Pronto (OpenCV + jsQR + IA OMR)";
    document.getElementById("btnCamera").disabled = false;
    document.getElementById("btnGallery").disabled = false;
    if (btnLiveCam) btnLiveCam.disabled = false;
  } catch (err) {
    document.getElementById("cvStatus").textContent = "Erro ao carregar";
    setStatus(err.message, "error");
  }
});
