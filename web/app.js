// In-browser brain tumor segmentation: ONNX Runtime (WebAssembly) + the same pre-processing,
// FLAIR baseline and overlay as the Python code in tumorseg/. Nothing leaves the browser.
"use strict";

const SIZE = 256, N = SIZE * SIZE, FLAIR = 1, BRAIN_THRESHOLD = 10;
const RED = [255, 40, 40], GREEN = [40, 230, 90], YELLOW = [255, 210, 0];
const ORT_VERSION = "1.31.1";

const $ = (id) => document.getElementById(id);
const state = { session: null, img: null, truth: null, probs: null, baseline: { k: 3, margin: 10 } };

// ------------------------------------------------------------------ model
async function loadModel() {
  const status = $("model-status");
  try {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    ort.env.wasm.numThreads = 1;   // threads need cross-origin isolation, which static hosts rarely set
    const res = await fetch("model.onnx");
    if (!res.ok) throw new Error(`model.onnx: HTTP ${res.status}`);
    const total = +res.headers.get("content-length") || 0;
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      status.textContent = total ? `Loading model… ${Math.round(100 * got / total)}%`
                                 : `Loading model… ${(got / 1e6).toFixed(0)} MB`;
    }
    const buf = new Uint8Array(got); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    status.textContent = "Starting model…";
    state.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
    status.textContent = `Model ready (${(got / 1e6).toFixed(0)} MB, runs in your browser)`;
    status.className = "pill ok";
    if (state.img) await run();
  } catch (e) {
    console.error(e);
    status.textContent = "Model failed to load: " + e.message;
    status.className = "pill err";
  }
}

// ------------------------------------------------------------------ decoding
async function decodeToRGBA(source) {
  // source: File or URL string -> {w, h, rgba}
  const name = typeof source === "string" ? source : source.name;
  const buf = typeof source === "string" ? await (await fetch(source)).arrayBuffer() : await source.arrayBuffer();
  if (/\.tiff?$/i.test(name)) {
    const ifds = UTIF.decode(buf);
    UTIF.decodeImage(buf, ifds[0]);
    return { w: ifds[0].width, h: ifds[0].height, rgba: UTIF.toRGBA8(ifds[0]) };
  }
  const bmp = await createImageBitmap(new Blob([buf]));
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = c.getContext("2d"); ctx.drawImage(bmp, 0, 0);
  return { w: bmp.width, h: bmp.height, rgba: ctx.getImageData(0, 0, bmp.width, bmp.height).data };
}

function resizeRGBA({ w, h, rgba }, smooth) {
  if (w === SIZE && h === SIZE) return rgba;
  const src = new OffscreenCanvas(w, h);
  src.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  const dst = new OffscreenCanvas(SIZE, SIZE);
  const ctx = dst.getContext("2d");
  ctx.imageSmoothingEnabled = smooth;          // masks: nearest neighbour, never bilinear
  ctx.drawImage(src, 0, 0, SIZE, SIZE);
  return ctx.getImageData(0, 0, SIZE, SIZE).data;
}

async function readImage(source) {
  const d = await decodeToRGBA(source);
  const rgba = resizeRGBA(d, true);
  const rgb = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) { rgb[3 * i] = rgba[4 * i]; rgb[3 * i + 1] = rgba[4 * i + 1]; rgb[3 * i + 2] = rgba[4 * i + 2]; }
  return { rgb, resized: d.w !== SIZE || d.h !== SIZE, w: d.w, h: d.h };
}

async function readMask(source) {
  const rgba = resizeRGBA(await decodeToRGBA(source), false);
  const m = new Uint8Array(N);
  for (let i = 0; i < N; i++) m[i] = rgba[4 * i] > 127 ? 1 : 0;
  return m;
}

// ------------------------------------------------------------------ pre-processing (= tumorseg.data)
function modelInput(rgb) {
  let brain = new Uint8Array(N), count = 0;
  for (let i = 0; i < N; i++) if (rgb[3 * i + FLAIR] > BRAIN_THRESHOLD) { brain[i] = 1; count++; }
  const statsMask = count < 100 ? new Uint8Array(N).fill(1) : brain;
  const nStats = count < 100 ? N : count;
  const mean = [0, 0, 0], sq = [0, 0, 0];
  for (let i = 0; i < N; i++) if (statsMask[i]) for (let c = 0; c < 3; c++) {
    const v = rgb[3 * i + c]; mean[c] += v; sq[c] += v * v;
  }
  const std = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    mean[c] /= nStats;
    std[c] = Math.sqrt(Math.max(sq[c] / nStats - mean[c] * mean[c], 0)) + 1e-6;
  }
  const x = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    if (!brain[i]) continue;                    // background stays 0
    for (let c = 0; c < 3; c++) x[c * N + i] = (rgb[3 * i + c] - mean[c]) / std[c];
  }
  return x;
}

async function predict(rgb) {
  const t = new ort.Tensor("float32", modelInput(rgb), [1, 3, SIZE, SIZE]);
  const out = await state.session.run({ [state.session.inputNames[0]]: t });
  const logits = out[state.session.outputNames[0]].data;
  const p = new Float32Array(N);
  for (let i = 0; i < N; i++) p[i] = 1 / (1 + Math.exp(-logits[i]));
  return p;
}

// ------------------------------------------------------------------ FLAIR baseline (= tumorseg.metrics)
function fillHoles(mask) {
  // background pixels not 4-connected to the border are holes -> part of the head
  const reached = new Uint8Array(N), stack = [];
  const push = (i) => { if (!mask[i] && !reached[i]) { reached[i] = 1; stack.push(i); } };
  for (let k = 0; k < SIZE; k++) { push(k); push((SIZE - 1) * SIZE + k); push(k * SIZE); push(k * SIZE + SIZE - 1); }
  while (stack.length) {
    const i = stack.pop(), y = (i / SIZE) | 0, x = i % SIZE;
    if (x > 0) push(i - 1); if (x < SIZE - 1) push(i + 1);
    if (y > 0) push(i - SIZE); if (y < SIZE - 1) push(i + SIZE);
  }
  const out = new Uint8Array(N);
  for (let i = 0; i < N; i++) out[i] = reached[i] ? 0 : 1;
  return out;
}

function edt1d(f, n) {
  // Felzenszwalb & Huttenlocher squared distance transform of a 1D sampled function
  const d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s;
    for (;;) {
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      if (s <= z[k]) { k--; if (k < 0) { k = 0; break; } } else break;
    }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; d[q] = (q - v[k]) ** 2 + f[v[k]]; }
  return d;
}

function distanceToBackground(mask) {
  // Euclidean distance of each mask pixel to the nearest non-mask pixel (scipy distance_transform_edt)
  const INF = 1e20, g = new Float64Array(N), col = new Float64Array(SIZE), row = new Float64Array(SIZE);
  for (let i = 0; i < N; i++) g[i] = mask[i] ? INF : 0;
  for (let x = 0; x < SIZE; x++) {
    for (let y = 0; y < SIZE; y++) col[y] = g[y * SIZE + x];
    const d = edt1d(col, SIZE);
    for (let y = 0; y < SIZE; y++) g[y * SIZE + x] = d[y];
  }
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) row[x] = g[y * SIZE + x];
    const d = edt1d(row, SIZE);
    for (let x = 0; x < SIZE; x++) g[y * SIZE + x] = Math.sqrt(d[x]);
  }
  return g;
}

function flairBaseline(rgb, k, margin) {
  const head = new Uint8Array(N);
  for (let i = 0; i < N; i++) head[i] = rgb[3 * i + FLAIR] > BRAIN_THRESHOLD ? 1 : 0;
  let brain = head;
  if (margin > 0) {
    const dist = distanceToBackground(fillHoles(head));
    brain = new Uint8Array(N);
    for (let i = 0; i < N; i++) brain[i] = dist[i] > margin ? 1 : 0;
  }
  let n = 0, s = 0, s2 = 0;
  for (let i = 0; i < N; i++) if (brain[i]) { const v = rgb[3 * i + FLAIR]; n++; s += v; s2 += v * v; }
  const out = new Uint8Array(N);
  if (n < 50) return out;
  const mean = s / n, std = Math.sqrt(Math.max(s2 / n - mean * mean, 0));
  for (let i = 0; i < N; i++) out[i] = brain[i] && rgb[3 * i + FLAIR] > mean + k * std ? 1 : 0;
  return out;
}

// ------------------------------------------------------------------ metrics and drawing
const sum = (m) => { let s = 0; for (let i = 0; i < m.length; i++) s += m[i]; return s; };
function dice(a, b) {
  let inter = 0, sa = 0, sb = 0;
  for (let i = 0; i < N; i++) { sa += a[i]; sb += b[i]; inter += a[i] & b[i]; }
  return sa + sb === 0 ? 1 : 2 * inter / (sa + sb);
}

function outline(mask) {
  // background pixels 4-adjacent to the mask (skimage find_boundaries mode="outer"), then 1px cross dilation
  const b = new Uint8Array(N), out = new Uint8Array(N);
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = y * SIZE + x;
    if (mask[i]) continue;
    if ((x > 0 && mask[i - 1]) || (x < SIZE - 1 && mask[i + 1]) ||
        (y > 0 && mask[i - SIZE]) || (y < SIZE - 1 && mask[i + SIZE])) b[i] = 1;
  }
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = y * SIZE + x;
    if (b[i] || (x > 0 && b[i - 1]) || (x < SIZE - 1 && b[i + 1]) ||
        (y > 0 && b[i - SIZE]) || (y < SIZE - 1 && b[i + SIZE])) out[i] = 1;
  }
  return out;
}

function draw(canvas, rgb, layers) {
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(SIZE, SIZE), d = im.data;
  for (let i = 0; i < N; i++) { d[4 * i] = rgb[3 * i]; d[4 * i + 1] = rgb[3 * i + 1]; d[4 * i + 2] = rgb[3 * i + 2]; d[4 * i + 3] = 255; }
  const paint = (mask, col) => { for (let i = 0; i < N; i++) if (mask[i]) { d[4 * i] = col[0]; d[4 * i + 1] = col[1]; d[4 * i + 2] = col[2]; } };
  if (layers.baseline) paint(outline(layers.baseline), YELLOW);
  if (layers.pred) for (let i = 0; i < N; i++) if (layers.pred[i])
    for (let c = 0; c < 3; c++) d[4 * i + c] = 0.75 * d[4 * i + c] + 0.25 * RED[c];
  if (layers.truth) paint(outline(layers.truth), GREEN);
  if (layers.pred) paint(outline(layers.pred), RED);
  ctx.putImageData(im, 0, 0);
}

function drawFlair(canvas, rgb) {
  const g = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) g[3 * i] = g[3 * i + 1] = g[3 * i + 2] = rgb[3 * i + FLAIR];
  draw(canvas, g, {});
}

// ------------------------------------------------------------------ main flow
async function run() {
  if (!state.img) return;
  const { rgb } = state.img;
  drawFlair($("cv-flair"), rgb);
  if (!state.session) { draw($("cv-overlay"), rgb, {}); $("stats").innerHTML = '<p class="muted">Waiting for the model to load…</p>'; return; }
  state.probs = await predict(rgb);
  render();
}

function render() {
  const { rgb, resized, w, h } = state.img, thr = +$("thr").value;
  const pred = new Uint8Array(N); let maxP = 0;
  for (let i = 0; i < N; i++) { pred[i] = state.probs[i] > thr ? 1 : 0; if (state.probs[i] > maxP) maxP = state.probs[i]; }
  const base = flairBaseline(rgb, state.baseline.k, state.baseline.margin);
  draw($("cv-overlay"), rgb, { pred, truth: state.truth, baseline: $("show-baseline").checked ? base : null });

  let brainPx = 0; for (let i = 0; i < N; i++) if (rgb[3 * i + FLAIR] > BRAIN_THRESHOLD) brainPx++;
  const area = sum(pred), lines = [
    `${(100 * area / Math.max(brainPx, 1)).toFixed(1)}% of the brain area in this slice`,
    `FLAIR baseline area: ${sum(base).toLocaleString()} pixels`,
    `Highest tumor probability: ${maxP.toFixed(2)}`];
  if (state.truth) {
    const t = sum(state.truth);
    lines.push(`Ground-truth area: ${t.toLocaleString()} pixels`);
    lines.push(t || area ? `Slice Dice U-Net: <b>${dice(pred, state.truth).toFixed(3)}</b> · baseline: ${dice(base, state.truth).toFixed(3)}`
                         : "Tumor-free slice and nothing predicted ✔");
  }
  if (resized) lines.push(`Resized from ${w}×${h} to 256×256 for the model`);
  $("stats").innerHTML = `<p class="big">Tumor area (U-Net): ${area.toLocaleString()} pixels</p><ul>${lines.map((l) => `<li>${l}</li>`).join("")}</ul>`;
}

async function loadInputs(imageSrc, maskSrc) {
  try {
    state.img = await readImage(imageSrc);
    state.truth = maskSrc ? await readMask(maskSrc) : null;
    await run();
  } catch (e) {
    console.error(e);
    $("stats").innerHTML = `<p class="muted">Could not read that file: ${e.message}</p>`;
  }
}

function setupDrop(labelId, inputId, nameId, onFile) {
  const label = $(labelId), input = $(inputId);
  input.addEventListener("change", () => { if (input.files[0]) { $(nameId).textContent = input.files[0].name; onFile(input.files[0]); } });
  label.addEventListener("dragover", (e) => { e.preventDefault(); label.classList.add("over"); });
  label.addEventListener("dragleave", () => label.classList.remove("over"));
  label.addEventListener("drop", (e) => {
    e.preventDefault(); label.classList.remove("over");
    const f = e.dataTransfer.files[0]; if (f) { $(nameId).textContent = f.name; onFile(f); }
  });
}

let currentImage = null, currentMask = null;
setupDrop("drop-image", "file-image", "name-image", (f) => { currentImage = f; currentMask = null; $("name-mask").textContent = "The matching _mask.tif, to score the prediction"; loadInputs(f, null); });
setupDrop("drop-mask", "file-mask", "name-mask", (f) => { currentMask = f; if (currentImage) loadInputs(currentImage, f); });
$("thr").addEventListener("input", () => { $("thr-out").textContent = (+$("thr").value).toFixed(2); if (state.probs) render(); });
$("show-baseline").addEventListener("change", () => { if (state.probs) render(); });

async function loadExamples() {
  try {
    const res = await fetch("examples/examples.json");
    if (!res.ok) return;
    const list = await res.json();
    if (!list.length) return;
    const box = $("example-buttons");
    for (const ex of list) {
      const b = document.createElement("button");
      b.textContent = ex.label;
      b.addEventListener("click", () => {
        currentImage = "examples/" + ex.image; currentMask = ex.mask ? "examples/" + ex.mask : null;
        $("name-image").textContent = ex.image; $("name-mask").textContent = ex.mask || "—";
        loadInputs(currentImage, currentMask);
      });
      box.appendChild(b);
    }
    $("examples").hidden = false;
    $("howto").innerHTML = "<strong>How to use:</strong> click an example patient below. The model outlines the tumor "
      + "in red and the hand-drawn outline by experts appears in green, with the Dice score showing how well they overlap. "
      + "You can also upload your own slice from the LGG MRI dataset.";
    $("drop-image").querySelector("strong").textContent = "Or upload an MRI slice";
  } catch (e) { /* no bundled examples */ }
}

// ------------------------------------------------------------------ results section
async function loadResults() {
  let s;
  try { const r = await fetch("results/summary.json"); if (!r.ok) return; s = await r.json(); } catch (e) { return; }
  if (s.baseline_k !== undefined) state.baseline = { k: +s.baseline_k, margin: +s.baseline_margin };
  const pct = (a, b) => `${a} / ${b} (${Math.round(100 * a / b)}%)`;
  $("summary-table").innerHTML = `
    <tr><th></th><th class="num">U-Net</th><th class="num">FLAIR baseline</th></tr>
    <tr><td>Mean Dice per patient</td><td class="num win">${s.unet_dice_mean.toFixed(3)}</td><td class="num">${s.baseline_dice_mean.toFixed(3)}</td></tr>
    <tr><td>Median Dice per patient</td><td class="num win">${s.unet_dice_median.toFixed(3)}</td><td class="num">${s.baseline_dice_median.toFixed(3)}</td></tr>
    <tr><td>Tumor-free slices with a false tumor</td><td class="num win">${pct(s.false_alarm_slices_unet, s.tumor_free_slices)}</td>
        <td class="num">${pct(s.false_alarm_slices_baseline, s.tumor_free_slices)}</td></tr>`;
  $("summary-note").textContent = `Dice is computed on each patient's whole 3D scan. Baseline: FLAIR above the brain mean + ${s.baseline_k ?? 3}·std, `
    + `ignoring a ${s.baseline_margin ?? 0}-pixel rim of skull, both chosen on validation patients. Buda et al. report about 0.82 mean Dice on this dataset.`;
  $("results-title").textContent = `Results on ${s.test_patients} held-out patients`;
  $("results").hidden = false;

  try {
    const r = await fetch("results/per_patient.csv"); if (!r.ok) throw 0;
    const [head, ...rows] = (await r.text()).trim().split(/\r?\n/).map((l) => l.split(","));
    const col = (n) => head.indexOf(n);
    const pts = rows.map((r) => ({ p: r[col("patient")], u: +r[col("dice_unet")], b: +r[col("dice_baseline")], t: +r[col("tumor_pixels")] }));
    scatter(pts);
    $("patient-table").innerHTML = "<tr><th>Patient</th><th class='num'>Tumor voxels</th><th class='num'>U-Net Dice</th><th class='num'>Baseline Dice</th></tr>"
      + pts.map((q) => `<tr><td>${q.p}</td><td class="num">${q.t.toLocaleString()}</td><td class="num">${q.u.toFixed(3)}</td><td class="num">${q.b.toFixed(3)}</td></tr>`).join("");
  } catch (e) { /* no per-patient file */ }

  const img = $("worst-img");
  img.onload = () => { $("worst-fig").hidden = false; };
  img.src = "results/worst_cases.png";
}

function scatter(pts) {
  const W = 380, P = 44, S = W - P - 14, X = (v) => P + v * S, Y = (v) => 14 + (1 - v) * S;
  let g = `<svg viewBox="0 0 ${W} ${W}" role="img" aria-label="Per-patient Dice: U-Net versus baseline">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    g += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(t)}" y2="${Y(t)}" stroke="#eceef1"/><line y1="${Y(0)}" y2="${Y(1)}" x1="${X(t)}" x2="${X(t)}" stroke="#eceef1"/>`;
    g += `<text x="${P - 6}" y="${Y(t) + 4}" text-anchor="end" font-size="11" fill="#5d6676">${t}</text>`;
    g += `<text x="${X(t)}" y="${Y(0) + 16}" text-anchor="middle" font-size="11" fill="#5d6676">${t}</text>`;
  }
  g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#9aa3b1" stroke-dasharray="4 4"/>`;
  for (const q of pts) g += `<circle cx="${X(q.b)}" cy="${Y(q.u)}" r="5" fill="#c62828" fill-opacity="0.8" stroke="#fff"><title>${q.p}\nU-Net ${q.u.toFixed(3)} · baseline ${q.b.toFixed(3)}</title></circle>`;
  g += `<text x="${X(0.5)}" y="${W - 2}" text-anchor="middle" font-size="12" fill="#1c2330">FLAIR baseline Dice</text>`;
  g += `<text transform="translate(12 ${Y(0.5)}) rotate(-90)" text-anchor="middle" font-size="12" fill="#1c2330">U-Net Dice</text></svg>`;
  $("scatter").innerHTML = g;
}

loadResults().then(loadExamples);
loadModel();
