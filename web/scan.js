// Reading MRI scans in the browser, and the model's pre-processing.
// Mirrors tumorseg/scan_io.py (readers) and tumorseg/pipeline.py (pre-processing) line for line,
// so the browser gives the same answer as Python. Needs globals: dicomParser, fflate, UTIF.
"use strict";

const Scan = (() => {
  const SIZE = 256, HEAD_THRESHOLD = 10, MARGIN = 0.06, PROFILE_FRACTION = 0.02;
  const MAX_PERCENTILE_VALUES = 4000000, EMPTY_SLICE_FRACTION = 0.005, BACKGROUND_FRACTION = 0.1;
  const IMAGE_EXT = /\.(png|jpe?g|tiff?|bmp)$/i;
  const UNCOMPRESSED = new Set(["1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.1.99"]);

  // ---------------------------------------------------------------- orientation (= scan_io.orient)
  // get(i0,i1,i2) reads the source array; dims = its 3 sizes; m[row][axis] = world (RAS mm) step.
  function orient(get, dims, m) {
    let sAx = 0;
    for (let a = 1; a < 3; a++) if (Math.abs(m[2][a]) > Math.abs(m[2][sAx])) sAx = a;
    const rest = [0, 1, 2].filter((a) => a !== sAx);
    const rAx = Math.abs(m[1][rest[1]]) > Math.abs(m[1][rest[0]]) ? rest[1] : rest[0];
    const cAx = rest.find((a) => a !== rAx);
    const S = dims[sAx], H = dims[rAx], W = dims[cAx];
    const flipS = m[2][sAx] < 0, flipR = m[1][rAx] > 0, flipC = m[0][cAx] > 0;
    const vol = new Float32Array(S * H * W), idx = [0, 0, 0];
    for (let s = 0; s < S; s++) {
      idx[sAx] = flipS ? S - 1 - s : s;
      for (let r = 0; r < H; r++) {
        idx[rAx] = flipR ? H - 1 - r : r;
        const base = (s * H + r) * W;
        for (let c = 0; c < W; c++) {
          idx[cAx] = flipC ? W - 1 - c : c;
          vol[base + c] = get(idx[0], idx[1], idx[2]);
        }
      }
    }
    const norm = (a) => Math.hypot(m[0][a], m[1][a], m[2][a]);
    return { volume: vol, S, H, W, spacing: [norm(sAx), norm(rAx), norm(cAx)] };
  }

  // ---------------------------------------------------------------- NIfTI-1
  function readNifti(buf, name) {
    let u8 = new Uint8Array(buf);
    if (u8[0] === 0x1f && u8[1] === 0x8b) u8 = fflate.gunzipSync(u8);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let le = true;
    if (dv.getInt32(0, true) !== 348) {
      if (dv.getInt32(0, false) === 348) le = false;
      else if (dv.getInt32(0, true) === 540 || dv.getInt32(0, false) === 540)
        throw new Error("NIfTI-2 files are not supported yet; please save the scan as NIfTI-1.");
      else throw new Error("not a NIfTI-1 file");
    }
    const i16 = (o) => dv.getInt16(o, le), f32 = (o) => dv.getFloat32(o, le);
    const magic = String.fromCharCode(u8[344], u8[345], u8[346]);
    if (magic !== "n+1") throw new Error("only single-file NIfTI (.nii / .nii.gz) is supported, not .hdr/.img pairs");
    const ndim = i16(40), nx = i16(42), ny = i16(44), nz = ndim >= 3 ? i16(46) : 1;
    const dtype = i16(70), pix = [0, 1, 2, 3].map((k) => f32(76 + 4 * k));
    const off = Math.round(f32(108));
    let slope = f32(112), inter = f32(116);
    if (!slope || !isFinite(slope)) { slope = 1; inter = 0; }
    if (!isFinite(inter)) inter = 0;
    const readers = { 2: [1, (o) => dv.getUint8(o)], 4: [2, (o) => dv.getInt16(o, le)], 8: [4, (o) => dv.getInt32(o, le)],
      16: [4, (o) => dv.getFloat32(o, le)], 64: [8, (o) => dv.getFloat64(o, le)], 256: [1, (o) => dv.getInt8(o)],
      512: [2, (o) => dv.getUint16(o, le)], 768: [4, (o) => dv.getUint32(o, le)] };
    if (!readers[dtype]) throw new Error(`NIfTI data type ${dtype} is not supported`);
    const [bytes, rd] = readers[dtype];
    // affine: sform, else qform, else pixdim with x flipped (as nibabel)
    let m;
    if (i16(254) > 0) {
      m = [0, 1, 2].map((row) => [0, 1, 2].map((col) => f32(280 + 16 * row + 4 * col)));
    } else if (i16(252) > 0) {
      const b = f32(256), c = f32(260), d = f32(264), a = Math.sqrt(Math.max(1 - b * b - c * c - d * d, 0));
      const R = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                 [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                 [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c]];
      const qfac = pix[0] < 0 ? -1 : 1, sc = [pix[1], pix[2], qfac * pix[3]];
      m = R.map((row) => row.map((v, col) => v * sc[col]));
    } else {
      m = [[-pix[1], 0, 0], [0, pix[2], 0], [0, 0, pix[3]]];
    }
    const get = (i, j, k) => rd(off + bytes * (i + nx * (j + ny * k))) * slope + inter;
    const o = orient(get, [nx, ny, nz], m);
    return { ...o, source: "nifti", description: name, warnings: [] };
  }

  // ---------------------------------------------------------------- DICOM
  const nums = (ds, tag) => { const s = ds && ds.string(tag); return s ? s.split("\\").map(Number) : null; };

  function parseDicom(u8) {
    try { return dicomParser.parseDicom(u8, { inflater: (arr, pos) => fflate.inflateSync(arr.slice(pos)) }); }
    catch (e) {
      try { return dicomParser.parseDicom(u8, { TransferSyntaxUID: "1.2.840.10008.1.2" }); } catch (e2) { return null; }
    }
  }

  function pixelReader(ds) {
    const el = ds.elements.x7fe00010;
    if (!el) return null;
    const ts = ds.string("x00020010") || "1.2.840.10008.1.2";
    if (!UNCOMPRESSED.has(ts) || el.encapsulatedPixelData) {
      const e = new Error("compressed"); e.compressed = true; throw e;
    }
    const rows = ds.uint16("x00280010"), cols = ds.uint16("x00280011");
    const bits = ds.uint16("x00280100"), signed = ds.uint16("x00280103") === 1;
    const spp = ds.uint16("x00280002") || 1;
    const dv = new DataView(ds.byteArray.buffer, ds.byteArray.byteOffset + el.dataOffset, el.length);
    const rd = bits === 8 ? (signed ? (o) => dv.getInt8(o) : (o) => dv.getUint8(o))
      : bits === 16 ? (signed ? (o) => dv.getInt16(o * 2, true) : (o) => dv.getUint16(o * 2, true))
      : bits === 32 ? (signed ? (o) => dv.getInt32(o * 4, true) : (o) => dv.getUint32(o * 4, true)) : null;
    if (!rd) throw new Error(`${bits}-bit DICOM pixels are not supported`);
    const planar = ds.uint16("x00280006") === 1, n = rows * cols;
    // value of pixel p of frame f (colour images: average of the channels, as Python)
    const value = (f, p) => {
      if (spp === 1) return rd(f * n + p);
      let s = 0;
      for (let k = 0; k < spp; k++) s += rd(planar ? f * n * spp + k * n + p : (f * n + p) * spp + k);
      return s / spp;
    };
    return { rows, cols, value };
  }

  // one entry per frame: {ipp, iop, ps, thick, slope, inter, number, px: {rows, cols, value}, f}
  function dicomFrames(ds) {
    const px = pixelReader(ds);
    if (!px) return [];
    const nFrames = parseInt(ds.string("x00280008") || "1", 10) || 1;
    const top = { ipp: nums(ds, "x00200032"), iop: nums(ds, "x00200037"), ps: nums(ds, "x00280030"),
      thick: ds.floatString("x00180050"), slope: ds.floatString("x00281053"), inter: ds.floatString("x00281052") };
    if (nFrames === 1)
      return [{ ...top, number: parseInt(ds.string("x00200013") || "0", 10), px, f: 0 }];
    const item = (seq, k) => seq && seq.items && seq.items[k] ? seq.items[k].dataSet : null;
    const sub = (group, tag) => group ? item(group.elements[tag], 0) : null;
    const shared = item(ds.elements.x52009229, 0);
    const out = [];
    for (let f = 0; f < nFrames; f++) {
      const per = item(ds.elements.x52009230, f);
      const find = (seqTag, tag, parse) => {
        for (const g of [per, shared]) { const d = sub(g, seqTag); if (d && d.elements[tag]) return parse(d, tag); }
        return null;
      };
      const fl = (d, t) => d.floatString(t);
      out.push({ ipp: find("x00209113", "x00200032", nums), iop: find("x00209116", "x00200037", nums),
        ps: find("x00289110", "x00280030", nums), thick: find("x00289110", "x00180050", fl),
        slope: find("x00289145", "x00281053", fl), inter: find("x00289145", "x00281052", fl),
        number: f + 1, px, f });
    }
    return out;
  }

  function dicomToScan(frames, description) {
    const f0 = frames[0], warnings = [];
    let m, known;
    if (f0.iop && f0.ipp) {
      const iop = f0.iop, normal = [iop[1] * iop[5] - iop[2] * iop[4], iop[2] * iop[3] - iop[0] * iop[5], iop[0] * iop[4] - iop[1] * iop[3]];
      const dot = (p) => normal[0] * p[0] + normal[1] * p[1] + normal[2] * p[2];
      frames = frames.slice().sort((a, b) => dot(a.ipp) - dot(b.ipp));
      const n = frames.length;
      const step = n > 1 ? [0, 1, 2].map((k) => (frames[n - 1].ipp[k] - frames[0].ipp[k]) / (n - 1))
                         : normal.map((v) => v * (f0.thick || 1));
      const ps = f0.ps || [1, 1];
      const lps = [0, 1, 2].map((k) => [step[k], iop[3 + k] * ps[0], iop[k] * ps[1]]);
      m = [lps[0].map((v) => -v), lps[1].map((v) => -v), lps[2]];   // LPS -> RAS
      known = !!f0.ps;
    } else {
      frames = frames.slice().sort((a, b) => a.number - b.number);
      m = [[0, 0, -1], [0, -1, 0], [1, 0, 0]];
      known = false;
      warnings.push("This DICOM has no position information; slices are ordered by number.");
    }
    const { rows, cols } = f0.px, n = rows * cols;
    const get = (k, r, c) => {
      const fr = frames[k];
      const slope = fr.slope === undefined || fr.slope === null || isNaN(fr.slope) || fr.slope === 0 ? 1 : fr.slope;
      const inter = fr.inter === undefined || fr.inter === null || isNaN(fr.inter) ? 0 : fr.inter;
      return fr.px.value(fr.f, r * cols + c) * slope + inter;
    };
    const o = orient(get, [frames.length, rows, cols], m);
    return { ...o, spacing: known ? o.spacing : null, source: "dicom", description, warnings };
  }

  // ---------------------------------------------------------------- pictures (= scan_io.to_gray)
  async function decodePicture(file, buf) {
    if (/\.tiff?$/i.test(file.name)) {
      const ifds = UTIF.decode(buf);
      UTIF.decodeImage(buf, ifds[0]);
      return { w: ifds[0].width, h: ifds[0].height, rgba: UTIF.toRGBA8(ifds[0]), tif: true };
    }
    const bmp = await createImageBitmap(new Blob([buf]));
    const c = new OffscreenCanvas(bmp.width, bmp.height), ctx = c.getContext("2d");
    ctx.drawImage(bmp, 0, 0);
    return { w: bmp.width, h: bmp.height, rgba: ctx.getImageData(0, 0, bmp.width, bmp.height).data, tif: false };
  }

  function toGray({ w, h, rgba, tif }) {
    const n = w * h, out = new Float32Array(n);
    let diff = 0;
    for (let i = 0; i < n; i++) diff += Math.abs(rgba[4 * i] - rgba[4 * i + 1]) + Math.abs(rgba[4 * i + 1] - rgba[4 * i + 2]);
    const gray = diff / n < 2;
    for (let i = 0; i < n; i++) {
      const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
      out[i] = gray ? r : tif ? g : Math.fround(0.299 * r + 0.587 * g + 0.114 * b);
    }
    return out;
  }

  const sliceNumber = (name) => { const m = name.match(/\d+/g); return m ? parseInt(m[m.length - 1], 10) : 0; };

  async function readPictures(files) {
    files = files.filter((f) => !/_mask/.test(f.name)).sort((a, b) => sliceNumber(a.name) - sliceNumber(b.name));
    let H = 0, W = 0;
    const slices = [];
    for (const f of files) {
      const d = await decodePicture(f, await f.arrayBuffer());
      if (slices.length && (d.w !== W || d.h !== H)) throw new Error("all pictures of a scan must have the same size");
      W = d.w; H = d.h; slices.push(toGray(d));
    }
    const volume = new Float32Array(slices.length * H * W);
    slices.forEach((s, k) => volume.set(s, k * H * W));
    const warnings = [(slices.length > 1 ? "These are pictures" : "This is a picture")
      + ", not a scanner file, so the real size is unknown: the app can show where the tumor is "
      + "but cannot measure it."];
    return { volume, S: slices.length, H, W, spacing: null, source: "image",
      description: files.length === 1 ? files[0].name : `${files.length} pictures`, warnings };
  }

  // ---------------------------------------------------------------- any files -> scans
  // files: [{name, arrayBuffer()}] (File objects or zip entries)
  async function readFiles(files, onStatus = () => {}) {
    const expanded = [];
    for (const f of files) {
      if (/\.zip$/i.test(f.name)) {
        onStatus(`Unpacking ${f.name}…`);
        const entries = fflate.unzipSync(new Uint8Array(await f.arrayBuffer()));
        for (const [path, data] of Object.entries(entries)) {
          if (path.endsWith("/") || /(^|\/)(__MACOSX|\.)/.test(path) || /DICOMDIR$/i.test(path)) continue;
          expanded.push({ name: path.split("/").pop(), path, arrayBuffer: async () => data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) });
        }
      } else expanded.push(f);
    }
    const scans = [], pictures = [], series = new Map();
    let compressed = 0, unreadable = 0, i = 0;
    for (const f of expanded) {
      i++;
      if (i % 20 === 0) { onStatus(`Reading file ${i} of ${expanded.length}…`); await new Promise((r) => setTimeout(r)); }
      if (/\.nii(\.gz)?$/i.test(f.name)) { scans.push(readNifti(await f.arrayBuffer(), f.name)); continue; }
      if (IMAGE_EXT.test(f.name)) { pictures.push(f); continue; }
      const ds = parseDicom(new Uint8Array(await f.arrayBuffer()));
      if (!ds || !ds.elements.x7fe00010) { unreadable++; continue; }
      let frames;
      try { frames = dicomFrames(ds); } catch (e) { if (e.compressed) compressed++; else unreadable++; continue; }
      const multi = frames.length > 1 && frames[0].f !== frames[1].f;
      const key = (ds.string("x0020000e") || "") + (multi ? "#" + (f.path || f.name) : "");
      const label = ds.string("x0008103e") || ds.string("x00181030") || "Series";
      if (!series.has(key)) series.set(key, { label, frames: [] });
      series.get(key).frames.push(...frames);
    }
    for (const s of series.values()) {
      const sizes = new Set(s.frames.map((fr) => fr.px.rows + "x" + fr.px.cols));
      if (sizes.size > 1) { unreadable += s.frames.length; continue; }
      scans.push(dicomToScan(s.frames, s.label));
    }
    if (pictures.length) scans.push(await readPictures(pictures));
    const notes = [];
    if (compressed) notes.push(`${compressed} DICOM file(s) use image compression this app cannot read yet `
      + "(JPEG / JPEG 2000). Export the scan uncompressed, or as NIfTI, and try again.");
    if (!scans.length) {
      throw new Error(notes[0] || "No MRI scan found. Supported: DICOM files or folders, .zip, NIfTI (.nii / .nii.gz), PNG / JPG / TIF.");
    }
    return { scans, notes };
  }

  function pickSeries(labels) {   // = scan_io.pick_series: FLAIR, else T2, else most slices
    for (const re of [/flair/i, /t2/i]) { const k = labels.findIndex((l) => re.test(l.label)); if (k >= 0) return k; }
    let best = 0;
    labels.forEach((l, k) => { if (l.n > labels[best].n) best = k; });
    return best;
  }

  // ---------------------------------------------------------------- pre-processing (= pipeline.py)
  function percentile(vals, n, q) {   // = pipeline._percentile: linear, every k-th value if huge
    const stride = n > MAX_PERCENTILE_VALUES ? Math.ceil(n / MAX_PERCENTILE_VALUES) : 1;
    const v = new Float64Array(Math.ceil(n / stride));
    let k = 0;
    for (let i = 0; i < n; i += stride) v[k++] = vals[i];
    const s = v.subarray(0, k).sort();
    if (!k) return 0;
    const pos = (k - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }

  function rescale(vol) {   // = pipeline.rescale
    let n = 0;
    for (let i = 0; i < vol.length; i++) if (vol[i] > 0) n++;
    let p = 1;
    if (n) {
      const pos = new Float64Array(n);
      let k = 0;
      for (let i = 0; i < vol.length; i++) if (vol[i] > 0) pos[k++] = vol[i];
      const bg = BACKGROUND_FRACTION * percentile(pos, n, 99);
      let m = 0;
      for (let i = 0; i < n; i++) if (pos[i] > bg) pos[m++] = pos[i];
      p = m ? percentile(pos, m, 99.5) : 1;
      if (!(p > 0)) p = 1;
    }
    const out = new Float32Array(vol.length);
    for (let i = 0; i < vol.length; i++) out[i] = Math.min(Math.max(vol[i] / p * 255, 0), 255);
    return out;
  }

  function findFrame(v8, S, H, W, spacing) {
    const rows = new Float64Array(H), cols = new Float64Array(W);
    for (let s = 0; s < S; s++) for (let r = 0; r < H; r++) {
      const base = (s * H + r) * W;
      for (let c = 0; c < W; c++) if (v8[base + c] > HEAD_THRESHOLD) { rows[r]++; cols[c]++; }
    }
    const extent = (prof) => {
      let mx = 0; for (const v of prof) if (v > mx) mx = v;
      let lo = -1, hi = -1;
      for (let i = 0; i < prof.length; i++) if (prof[i] > PROFILE_FRACTION * mx) { if (lo < 0) lo = i; hi = i; }
      return [lo, hi];
    };
    let rMax = 0; for (const v of rows) if (v > rMax) rMax = v;
    let rLo, rHi, cLo, cHi;
    if (rMax === 0) { rLo = 0; rHi = H - 1; cLo = 0; cHi = W - 1; } else { [rLo, rHi] = extent(rows); [cLo, cHi] = extent(cols); }
    const [sr, sc] = spacing;
    const cy = (rLo + rHi + 1) / 2 * sr, cx = (cLo + cHi + 1) / 2 * sc;
    const side = Math.max((rHi - rLo + 1) * sr, (cHi - cLo + 1) * sc) * (1 + 2 * MARGIN);
    return { r0: cy / sr - side / 2 / sr, c0: cx / sc - side / 2 / sc, stepR: side / SIZE / sr, stepC: side / SIZE / sc, H, W };
  }

  function bilinear(img, h, w, r, c) {   // pixel centres at integers, outside = 0
    const r0 = Math.floor(r), c0 = Math.floor(c), fr = r - r0, fc = c - c0;
    let out = 0;
    for (const [dr, wr] of [[0, 1 - fr], [1, fr]]) for (const [dc, wc] of [[0, 1 - fc], [1, fc]]) {
      const rr = r0 + dr, cc = c0 + dc;
      if (rr >= 0 && rr < h && cc >= 0 && cc < w) out += wr * wc * img[rr * w + cc];
    }
    return out;
  }

  function frameSlice(v8, s, f) {   // -> Float32Array(256*256), 0-255
    const { H, W } = f, plane = v8.subarray(s * H * W, (s + 1) * H * W), out = new Float32Array(SIZE * SIZE);
    for (let i = 0; i < SIZE; i++) {
      const r = f.r0 + (i + 0.5) * f.stepR - 0.5;
      for (let j = 0; j < SIZE; j++) out[i * SIZE + j] = bilinear(plane, H, W, r, f.c0 + (j + 0.5) * f.stepC - 0.5);
    }
    return out;
  }

  function unframe(prob, f) {        // 256*256 probabilities -> H*W on the scan grid
    const { H, W } = f, out = new Float32Array(H * W);
    for (let r = 0; r < H; r++) {
      const i = (r + 0.5 - f.r0) / f.stepR - 0.5;
      for (let c = 0; c < W; c++) out[r * W + c] = bilinear(prob, SIZE, SIZE, i, (c + 0.5 - f.c0) / f.stepC - 0.5);
    }
    return out;
  }

  // whole scan -> {inputs: per-slice Float32Array or null (empty slice), frame, v8}
  function prepare(scan) {
    const { volume, S, H, W } = scan, spacing = scan.spacing ? [scan.spacing[1], scan.spacing[2]] : [1, 1];
    const v8 = rescale(volume), f = findFrame(v8, S, H, W, spacing);
    const framed = [];
    for (let s = 0; s < S; s++) framed.push(frameSlice(v8, s, f));
    let n = 0, sum = 0;
    for (const fr of framed) for (let i = 0; i < fr.length; i++) if (fr[i] > HEAD_THRESHOLD) { n++; sum += fr[i]; }
    let mean, std;
    const useAll = n < 100;
    if (useAll) { n = 0; sum = 0; for (const fr of framed) for (let i = 0; i < fr.length; i++) { n++; sum += fr[i]; } }
    mean = sum / n;
    let sq = 0;
    for (const fr of framed) for (let i = 0; i < fr.length; i++) if (useAll || fr[i] > HEAD_THRESHOLD) sq += (fr[i] - mean) ** 2;
    std = Math.sqrt(sq / n) + 1e-6;
    const inputs = framed.map((fr) => {
      let head = 0;
      for (let i = 0; i < fr.length; i++) if (fr[i] > HEAD_THRESHOLD) head++;
      if (head / fr.length < EMPTY_SLICE_FRACTION) return null;
      const x = new Float32Array(fr.length);
      for (let i = 0; i < fr.length; i++) x[i] = fr[i] > HEAD_THRESHOLD ? (fr[i] - mean) / std : 0;
      return x;
    });
    return { inputs, frame: f, v8 };
  }

  return { readFiles, pickSeries, prepare, unframe, SIZE, HEAD_THRESHOLD };
})();
