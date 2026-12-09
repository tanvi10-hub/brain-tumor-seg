// Brain tumor finder: open a scan, run the FLAIR U-Net on every slice in the browser, outline the tumor.
"use strict";

const ORT_VERSION = "1.31.1", THRESHOLD = 0.5, RED = [255, 40, 40];
const $ = (id) => document.getElementById(id);
const state = { session: null, modelReady: null, scans: [], results: new Map(), current: 0, slice: 0 };

// ------------------------------------------------------------------ model
state.modelReady = (async () => {
  const status = $("model-status");
  try {
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    ort.env.wasm.numThreads = 1;
    const meta = await fetch("model.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    if (meta.channels && meta.channels !== 1)
      throw new Error("this page needs the FLAIR-only model (re-run scripts/export_onnx.py with it)");
    const res = await fetch("model.onnx");
    if (!res.ok) throw new Error(`model.onnx: HTTP ${res.status}`);
    const total = +res.headers.get("content-length") || 0, reader = res.body.getReader(), chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      status.textContent = total ? `Loading the model… ${Math.round(100 * got / total)}%` : `Loading the model… ${(got / 1e6).toFixed(0)} MB`;
    }
    const buf = new Uint8Array(got); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    state.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
    status.textContent = "Model ready";
    status.className = "pill ok";
    return true;
  } catch (e) {
    console.error(e);
    status.textContent = "The model could not be loaded: " + e.message;
    status.className = "pill err";
    return false;
  }
})();

async function runModel(x) {
  const t = new ort.Tensor("float32", x, [1, 1, Scan.SIZE, Scan.SIZE]);
  const out = await state.session.run({ [state.session.inputNames[0]]: t });
  const logits = out[state.session.outputNames[0]].data, p = new Float32Array(logits.length);
  for (let i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-logits[i]));
  return p;
}

// ------------------------------------------------------------------ screens
function show(which) {
  for (const id of ["progress-card", "error-card", "result-card"]) $(id).hidden = id !== which;
  $("upload-card").hidden = which === "result-card" || which === "progress-card";
}
function progress(text, frac) {
  show("progress-card");
  $("progress-text").textContent = text;
  if (frac !== undefined) $("progress-bar").style.width = `${Math.round(100 * frac)}%`;
}
function fail(msg) { show("error-card"); $("upload-card").hidden = false; $("error-text").textContent = msg; }
const tick = () => new Promise((r) => setTimeout(r));

// ------------------------------------------------------------------ opening files
async function openFiles(files) {
  if (!files.length) return;
  try {
    state.results.clear();
    progress("Reading the scan…", 0);
    await tick();
    const { scans, notes } = await Scan.readFiles(files, (t) => progress(t));
    state.scans = scans; state.notes = notes;
    const labels = scans.map((s) => ({ label: s.description || "", n: s.S }));
    const sel = $("series");
    sel.innerHTML = scans.map((s, k) => `<option value="${k}">${escapeHtml(s.description || "Scan " + (k + 1))} (${s.S} slice${s.S > 1 ? "s" : ""})</option>`).join("");
    $("series-row").hidden = scans.length < 2;
    const k = Scan.pickSeries(labels);
    sel.value = String(k);
    await analyse(k);
  } catch (e) {
    console.error(e);
    fail(e.message || String(e));
  }
}

async function analyse(k) {
  state.current = k;
  const scan = state.scans[k];
  if (!state.results.has(k)) {
    progress("Loading the model…", 0);
    if (!(await state.modelReady)) { fail("The model could not be loaded. Check your internet connection and reload the page."); return; }
    progress("Preparing the scan…", 0);
    await tick();
    const prep = Scan.prepare(scan);
    const { H, W, S } = scan, masks = [], counts = new Int32Array(S);
    const todo = prep.inputs.filter(Boolean).length;
    let done = 0;
    const t0 = performance.now();
    for (let s = 0; s < S; s++) {
      const x = prep.inputs[s], mask = new Uint8Array(H * W);
      if (x) {
        const prob = Scan.unframe(await runModel(x), prep.frame);
        for (let i = 0; i < mask.length; i++) if (prob[i] > THRESHOLD) { mask[i] = 1; counts[s]++; }
        done++;
        const left = (performance.now() - t0) / done * (todo - done) / 1000;
        progress(`Looking for a tumor: slice ${done} of ${todo}` + (done > 2 && left > 3 ? ` (about ${Math.ceil(left)} s left)` : ""), done / todo);
        await tick();
      }
      masks.push(mask);
    }
    state.results.set(k, { masks, counts, v8: prep.v8 });
  }
  const r = state.results.get(k);
  let best = 0;
  for (let s = 1; s < scan.S; s++) if (r.counts[s] > r.counts[best]) best = s;
  state.slice = r.counts[best] > 0 ? best : Math.floor(scan.S / 2);
  renderSummary();
  setupSlider();
  draw();
  show("result-card");
  const top = $("app").getBoundingClientRect().top;
  if (top < 0 || top > innerHeight * 0.4) $("app").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ------------------------------------------------------------------ summary
function renderSummary() {
  const scan = state.scans[state.current], r = state.results.get(state.current);
  const tumorSlices = [];
  let total = 0, maxCount = 0;
  r.counts.forEach((c, s) => { if (c > 0) { tumorSlices.push(s); total += c; maxCount = Math.max(maxCount, c); } });
  const v = $("verdict");
  if (!tumorSlices.length) {
    v.className = "verdict none";
    v.innerHTML = "No tumor found<small>The network did not outline anything in this scan. It can still miss a tumor, "
      + "especially a small one or a type it was not trained on.</small>";
  } else {
    v.className = "verdict found";
    let detail;
    if (scan.S === 1) {
      const brain = countHead(r.v8, 0, scan);
      detail = `The outlined area covers about ${(100 * total / Math.max(brain, 1)).toFixed(1)}% of the head in this image.`;
    } else {
      const a = tumorSlices[0] + 1, b = tumorSlices[tumorSlices.length - 1] + 1;
      detail = `Seen on ${tumorSlices.length} of ${scan.S} slices (${a === b ? "slice " + a : `slices ${a}–${b}`}).`;
    }
    if (scan.spacing) {
      const [ss, sr, sc] = scan.spacing;
      const cm3 = total * ss * sr * sc / 1000, cm2 = maxCount * sr * sc / 100;
      detail += scan.S > 1 ? ` Estimated size: about ${cm3.toFixed(1)} cm³ (largest cross-section ${cm2.toFixed(1)} cm²).`
                           : ` Area: about ${cm2.toFixed(1)} cm².`;
    }
    v.innerHTML = `Possible tumor found<small>${detail}</small>`;
  }
  const warns = [...(state.notes || []), ...scan.warnings];
  if (scan.source !== "image" && scan.description && !/flair/i.test(scan.description)) {
    warns.push(`This ${scan.source === "nifti" ? "file" : "series"} is called “${scan.description}”, which does not say FLAIR. `
      + "The network was trained on FLAIR scans, so on other kinds of MRI its outline may be wrong."
      + (state.scans.length > 1 ? " If the scan has a FLAIR series, choose it below." : ""));
  }
  $("warnings").innerHTML = warns.map((w) => `<div class="warn">${escapeHtml(w)}</div>`).join("");
  const marks = $("slice-marks");
  marks.innerHTML = scan.S > 1 ? tumorSlices.map((s) => `<span style="left:${(100 * s / (scan.S - 1)).toFixed(2)}%"></span>`).join("") : "";
}

function countHead(v8, s, scan) {
  let n = 0;
  const base = s * scan.H * scan.W;
  for (let i = 0; i < scan.H * scan.W; i++) if (v8[base + i] > Scan.HEAD_THRESHOLD) n++;
  return n;
}

// ------------------------------------------------------------------ viewer
function setupSlider() {
  const scan = state.scans[state.current], sl = $("slice");
  sl.max = String(scan.S - 1); sl.value = String(state.slice);
  for (const id of ["slice", "slice-nav", "slice-marks"]) $(id).hidden = scan.S < 2;
  const c = $("view");
  c.width = scan.W; c.height = scan.H;
  const [sr, sc] = scan.spacing ? [scan.spacing[1], scan.spacing[2]] : [1, 1];
  c.style.aspectRatio = `${scan.W * sc} / ${scan.H * sr}`;
  c.style.width = scan.W * sc >= scan.H * sr ? "100%" : "auto";
  c.style.height = scan.W * sc >= scan.H * sr ? "auto" : "72vh";
}

function outlineOf(mask, H, W, width) {
  const b = new Uint8Array(H * W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (mask[i]) continue;
    if ((x > 0 && mask[i - 1]) || (x < W - 1 && mask[i + 1]) || (y > 0 && mask[i - W]) || (y < H - 1 && mask[i + W])) b[i] = 1;
  }
  let cur = b;
  for (let k = 1; k < width; k++) {
    const nxt = cur.slice();
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!cur[i] && ((x > 0 && cur[i - 1]) || (x < W - 1 && cur[i + 1]) || (y > 0 && cur[i - W]) || (y < H - 1 && cur[i + W]))) nxt[i] = 1;
    }
    cur = nxt;
  }
  return cur;
}

function paint(canvas, s, withOutline) {
  const scan = state.scans[state.current], r = state.results.get(state.current), { H, W } = scan;
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(W, H), d = im.data, base = s * H * W;
  for (let i = 0; i < H * W; i++) { const v = r.v8[base + i]; d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = v; d[4 * i + 3] = 255; }
  if (withOutline) {
    const mask = r.masks[s];
    for (let i = 0; i < H * W; i++) if (mask[i]) for (let c = 0; c < 3; c++) d[4 * i + c] = 0.72 * d[4 * i + c] + 0.28 * RED[c];
    const line = outlineOf(mask, H, W, Math.max(1, Math.round(Math.max(H, W) / 320)));
    for (let i = 0; i < H * W; i++) if (line[i]) { d[4 * i] = RED[0]; d[4 * i + 1] = RED[1]; d[4 * i + 2] = RED[2]; }
  }
  ctx.putImageData(im, 0, 0);
}

function draw() {
  const scan = state.scans[state.current], r = state.results.get(state.current), s = state.slice;
  paint($("view"), s, $("show-outline").checked);
  $("slice-label").textContent = `Slice ${s + 1} of ${scan.S}`;
  let info;
  if (r.counts[s] > 0) {
    info = `Possible tumor on this slice: ${r.counts[s].toLocaleString()} pixels`;
    if (scan.spacing) info += ` (${(r.counts[s] * scan.spacing[1] * scan.spacing[2] / 100).toFixed(1)} cm²)`;
  } else info = "Nothing outlined on this slice.";
  $("slice-info").textContent = info;
}

function setSlice(s) {
  const scan = state.scans[state.current];
  state.slice = Math.max(0, Math.min(scan.S - 1, s));
  $("slice").value = String(state.slice);
  draw();
}

function download() {
  const scan = state.scans[state.current], [sr, sc] = scan.spacing ? [scan.spacing[1], scan.spacing[2]] : [1, 1];
  const src = document.createElement("canvas");
  src.width = scan.W; src.height = scan.H;
  paint(src, state.slice, $("show-outline").checked);
  const scale = Math.max(1, 512 / Math.max(scan.W * sc / Math.min(sr, sc), scan.H * sr / Math.min(sr, sc)));
  const out = document.createElement("canvas");
  out.width = Math.round(scan.W * sc / Math.min(sr, sc) * scale);
  out.height = Math.round(scan.H * sr / Math.min(sr, sc) * scale);
  const ctx = out.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(src, 0, 0, out.width, out.height);
  const name = (scan.description || "scan").replace(/[^\w.-]+/g, "_").replace(/\.(nii(\.gz)?|png|jpe?g|tiff?)$/i, "");
  out.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${name}_slice${state.slice + 1}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, "image/png");
}

// ------------------------------------------------------------------ inputs
async function filesFromDrop(dt) {
  const items = [...(dt.items || [])].map((it) => (it.webkitGetAsEntry ? it.webkitGetAsEntry() : null));
  if (!items.length || items.some((e) => !e)) return [...dt.files];
  const out = [];
  const walk = async (entry, path) => {
    if (entry.isFile) {
      const f = await new Promise((res, rej) => entry.file(res, rej));
      out.push(Object.assign(f, { path: path + f.name }));
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const e of batch) await walk(e, path + entry.name + "/");
      }
    }
  };
  for (const e of items) await walk(e, "");
  return out;
}

const drop = $("drop");
$("pick-files").addEventListener("click", (e) => { e.preventDefault(); $("file-input").click(); });
$("pick-folder").addEventListener("click", (e) => { e.preventDefault(); $("folder-input").click(); });
$("file-input").addEventListener("change", (e) => openFiles([...e.target.files]));
$("folder-input").addEventListener("change", (e) => openFiles([...e.target.files].map((f) => Object.assign(f, { path: f.webkitRelativePath }))));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => { e.preventDefault(); drop.classList.remove("over"); openFiles(await filesFromDrop(e.dataTransfer)); });
$("series").addEventListener("change", (e) => analyse(+e.target.value));
$("slice").addEventListener("input", (e) => setSlice(+e.target.value));
$("prev").addEventListener("click", () => setSlice(state.slice - 1));
$("next").addEventListener("click", () => setSlice(state.slice + 1));
$("show-outline").addEventListener("change", draw);
$("download").addEventListener("click", download);
$("again").addEventListener("click", () => { show(null); $("upload-card").hidden = false; $("file-input").value = ""; $("folder-input").value = ""; });
document.addEventListener("keydown", (e) => {
  if ($("result-card").hidden || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft" || e.key === "ArrowDown") setSlice(state.slice - 1);
  if (e.key === "ArrowRight" || e.key === "ArrowUp") setSlice(state.slice + 1);
});

// ------------------------------------------------------------------ examples
async function loadExamples() {
  try {
    const res = await fetch("examples/examples.json");
    if (!res.ok) return;
    const list = await res.json();
    if (!list.length) return;
    for (const ex of list) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = ex.label;
      b.addEventListener("click", async () => {
        progress("Downloading the example…", 0);
        const files = await Promise.all(ex.files.map(async (path) => {
          const buf = await (await fetch(path)).arrayBuffer();
          return { name: path.split("/").pop(), path, arrayBuffer: async () => buf };
        }));
        openFiles(files);
      });
      $("example-buttons").appendChild(b);
    }
    $("examples").hidden = false;
  } catch (e) { /* no examples */ }
}

// ------------------------------------------------------------------ research results (About)
async function loadResults() {
  let s;
  try { const r = await fetch("results/summary.json"); if (!r.ok) return; s = await r.json(); } catch (e) { return; }
  const pct = (a, b) => `${a} / ${b} (${Math.round(100 * a / b)}%)`;
  $("results-title").textContent = `Results on ${s.test_patients} patients the network never saw`;
  $("summary-table").innerHTML = `
    <tr><th></th><th class="num">U-Net</th><th class="num">Brightness threshold</th></tr>
    <tr><td>Mean Dice per patient</td><td class="num win">${s.unet_dice_mean.toFixed(3)}</td><td class="num">${s.baseline_dice_mean.toFixed(3)}</td></tr>
    <tr><td>Median Dice per patient</td><td class="num win">${s.unet_dice_median.toFixed(3)}</td><td class="num">${s.baseline_dice_median.toFixed(3)}</td></tr>
    <tr><td>Tumor-free slices wrongly outlined</td><td class="num win">${pct(s.false_alarm_slices_unet, s.tumor_free_slices)}</td>
        <td class="num">${pct(s.false_alarm_slices_baseline, s.tumor_free_slices)}</td></tr>`;
  $("summary-note").textContent = `Dice compares the network's outline with the experts' outline over each patient's whole scan `
    + `(1 = identical). Model: ${s.model || "U-Net"}. Buda et al. report about 0.82 on this dataset.`;
  if (s.robustness) {
    $("robustness-table").innerHTML = "<tr><th>Scan delivered as</th><th class='num'>Mean Dice</th></tr>"
      + Object.entries(s.robustness).map(([k, v]) => `<tr><td>${escapeHtml(k.charAt(0).toUpperCase() + k.slice(1))}</td><td class="num">${v.toFixed(3)}</td></tr>`).join("");
    $("robustness").hidden = false;
  }
  $("results").hidden = false;
  $("stat-dice").textContent = s.unet_dice_mean.toFixed(2);
  $("stat-base").textContent = s.baseline_dice_mean.toFixed(2);
  $("stat-fa").textContent = `${Math.round(100 * s.false_alarm_slices_unet / s.tumor_free_slices)}%`;
  $("stats").hidden = false;
  try {
    const r = await fetch("results/per_patient.csv"); if (!r.ok) throw 0;
    const [head, ...rows] = (await r.text()).trim().split(/\r?\n/).map((l) => l.split(","));
    const col = (n) => head.indexOf(n);
    const pts = rows.map((q) => ({ p: q[col("patient")], u: +q[col("dice_unet")], b: +q[col("dice_baseline")], t: +q[col("tumor_pixels")] }));
    scatter(pts);
    $("patient-table").innerHTML = "<tr><th>Patient</th><th class='num'>Tumor voxels</th><th class='num'>Network Dice</th><th class='num'>Threshold Dice</th></tr>"
      + pts.map((q) => `<tr><td>${escapeHtml(q.p)}</td><td class="num">${q.t.toLocaleString()}</td><td class="num">${q.u.toFixed(3)}</td><td class="num">${q.b.toFixed(3)}</td></tr>`).join("");
  } catch (e) { /* no per-patient file */ }
  const img = $("worst-img");
  img.onload = () => { $("worst-fig").hidden = false; };
  img.src = "results/worst_cases.png";
}

function scatter(pts) {
  const W = 380, P = 44, S = W - P - 14, X = (v) => P + v * S, Y = (v) => 14 + (1 - v) * S;
  let g = `<svg viewBox="0 0 ${W} ${W}" role="img" aria-label="Per-patient Dice: network versus threshold">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    g += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(t)}" y2="${Y(t)}" stroke="#eceef1"/><line y1="${Y(0)}" y2="${Y(1)}" x1="${X(t)}" x2="${X(t)}" stroke="#eceef1"/>`;
    g += `<text x="${P - 6}" y="${Y(t) + 4}" text-anchor="end" font-size="11" fill="#5d6676">${t}</text>`;
    g += `<text x="${X(t)}" y="${Y(0) + 16}" text-anchor="middle" font-size="11" fill="#5d6676">${t}</text>`;
  }
  g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#9aa3b1" stroke-dasharray="4 4"/>`;
  for (const q of pts) g += `<circle cx="${X(q.b)}" cy="${Y(q.u)}" r="5" fill="#0f766e" fill-opacity="0.85" stroke="#fff"><title>${escapeHtml(q.p)}\nnetwork ${q.u.toFixed(3)} · threshold ${q.b.toFixed(3)}</title></circle>`;
  g += `<text x="${X(0.5)}" y="${W - 2}" text-anchor="middle" font-size="12" fill="#1c2330">Brightness threshold Dice</text>`;
  g += `<text transform="translate(12 ${Y(0.5)}) rotate(-90)" text-anchor="middle" font-size="12" fill="#1c2330">Network Dice</text></svg>`;
  $("scatter").innerHTML = g;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

loadExamples();
loadResults();
