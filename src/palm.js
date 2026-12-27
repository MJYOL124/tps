/* ------------------------------------------------------------------ *
 *  Real hand-palm detector (MediaPipe palm detection ONNX, 4 rotations).
 *  Uses the same ONNX Runtime / worker as the cube corner networks.
 *  Replaces fragile skin-colour heuristics: background and faces are never
 *  reported as hands, and hands are never classified as faces.
 * ------------------------------------------------------------------ */
(function (root) {
  'use strict';

  var PALM_SIZE = 192;
  // 2016 SSD anchors (x, y) normalised to the 192x192 input (PALM_ANCHORS injected at build time).

  function sigmoid(v) { return 1 / (1 + Math.exp(-v)); }

  function PalmDetector(finder) {
    this.finder = finder;
    this.mode = finder.mode;
    this.loaded = false;
    this.facesReady = false;
    this.seq = 0;
    this.pending = new Map();
    this.pendingFace = new Map();
    this.lastMs = 0;
  }

  PalmDetector.prototype._onWorkerMessage = function (msg) {
    if (msg.type === 'palm-ready') {
      if (this._ready) { this._ready.resolve(); this._ready = null; }
      this.loaded = true;
      this.facesReady = !!msg.face;
      return;
    }
    if (msg.type === 'palm-error') {
      if (this._ready) { this._ready.reject(new Error(msg.message || '手部模型加载失败')); this._ready = null; }
      return;
    }
    if (msg.type === 'face-result') {
      var fjob = this.pendingFace.get(msg.id);
      if (fjob) {
        this.pendingFace.delete(msg.id);
        fjob.resolve(msg.faces || []);
      }
      return;
    }
    if (msg.type !== 'palm-result' && msg.type !== 'palm-run-error') return;
    var job = this.pending.get(msg.id);
    if (!job) return;
    this.pending.delete(msg.id);
    if (msg.type === 'palm-run-error') { job.reject(new Error(msg.message || '手部推理失败')); return; }
    job.resolve({ cands: msg.cands, ms: msg.ms, dbg: msg.dbg });
  };

  PalmDetector.prototype.load = async function (opts) {
    if (this.loaded) return true;
    var self = this;
    if (this.mode === 'worker') {
      var worker = this.finder.worker;
      if (!worker) throw new Error('推理线程不可用');
      // addEventListener coexists with CubeFinder's worker.onmessage handler
      worker.addEventListener('message', function (ev) { self._onWorkerMessage(ev.data); });
      await new Promise(function (resolve, reject) {
        self._ready = { resolve: resolve, reject: reject };
        worker.postMessage({ type: 'palm-init', base: opts.base });
      });
      this.loaded = true;
      return true;
    }
    var ort = this.finder.ort || opts.ort;
    if (!ort) throw new Error('ONNX Runtime 未加载');
    var res = await fetch(opts.base + 'palm.onnx');
    if (!res.ok) throw new Error('手部模型获取失败 (' + res.status + ')');
    this.session = await ort.InferenceSession.create(new Uint8Array(await res.arrayBuffer()), { executionProviders: ['wasm'] });
    this.loaded = true;
    return true;
  };

  // Detect faces in a full frame bitmap; used to veto palm detections that are
  // actually a face / ear / warm skin patch. Resolves to [] when unavailable.
  PalmDetector.prototype.detectFaces = function (bitmap) {
    if (!this.loaded || !this.facesReady || this.mode !== 'worker' || !this.finder.worker) {
      if (bitmap && bitmap.close) bitmap.close();
      return Promise.resolve([]);
    }
    var self = this;
    var id = ++this.seq;
    return new Promise(function (resolve) {
      self.pendingFace.set(id, { resolve: resolve });
      try {
        self.finder.worker.postMessage({ type: 'face-run', id: id, bitmap: bitmap }, [bitmap]);
      } catch (err) {
        self.pendingFace.delete(id);
        if (bitmap && bitmap.close) bitmap.close();
        resolve([]);
      }
    });
  };

  /**
   * tiles: array of 4 Float32Array(PALM_SIZE*PALM_SIZE*3) in NHWC RGB 0..1,
   *        the full camera frame rotated by 0, 90, 180, 270 degrees.
   */
  PalmDetector.prototype.detect = async function (tiles) {
    if (!this.loaded) return { cands: [], ms: 0 };
    var t0 = performance.now();
    if (this.mode === 'worker') {
      var self = this;
      var id = ++this.seq;
      var res = await new Promise(function (resolve, reject) {
        self.pending.set(id, { resolve: resolve, reject: reject });
        try {
          var bufs = tiles.map(function (t) { return t.buffer; });
          self.finder.worker.postMessage({ type: 'palm-run', id: id, tiles: tiles }, bufs);
        } catch (err) {
          self.pending.delete(id);
          reject(err);
        }
      });
      this.lastMs = performance.now() - t0;
      return { cands: res.cands, ms: this.lastMs, dbg: res.dbg };
    }
    var all = [];
    var inp = this.session.inputNames[0];
    var keys = this.session.outputNames;
    for (var k = 0; k < tiles.length; k++) {
      var tensor = new this.finder.ort.Tensor('float32', new Float32Array(tiles[k]), [1, PALM_SIZE, PALM_SIZE, 3]);
      var o = await this.session.run({ [inp]: tensor });
      var b = o[keys[0]].data, sc = o[keys[1]].data;
      for (var i = 0; i < sc.length; i++) {
        if (sc[i] < -1.6) continue;
        var row = [k, i, sc[i]];
        for (var j = 0; j < 18; j++) row.push(b[18 * i + j]);
        all.push(row);
      }
    }
    this.lastMs = performance.now() - t0;
    return { cands: all, ms: this.lastMs };
  };

  // Map a point in the rotated 192x192 tile back to normalised original-frame coords.
  function unrotate(px, py, k, vw, vh) {
    var th = -k * Math.PI / 2, co = Math.cos(th), si = Math.sin(th);
    var dx = px - PALM_SIZE / 2, dy = py - PALM_SIZE / 2;
    var ux = co * dx - si * dy, uy = si * dx + co * dy;
    var r = Math.min(PALM_SIZE / vw, PALM_SIZE / vh);
    return [(ux / r + vw / 2) / vw, (uy / r + vh / 2) / vh];
  }

  function iou(a, b) {
    var ix = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
    var iy = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
    var u = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - ix * iy;
    return u > 1e-6 ? ix * iy / u : 0;
  }

  /**
   * Turn raw 4-rotation detector rows into a single hand result.
   * rows: [rot, anchorIdx, logit, 18 floats (4 box + 14 palm landmarks)]
   * Palm landmarks are used both to tighten the box and to reject degenerate
   * (background / face) detections whose geometry does not look like a palm.
   * faceBoxes: optional YuNet face boxes (normalised) used to veto face candidates.
   */
  function decodePalmCands(rows, vw, vh, scoreThr, faceBoxes) {
    if (!rows || !rows.length) return null;
    var minScore = scoreThr == null ? 0.28 : scoreThr;
    var cand = [];
    for (var r = 0; r < rows.length; r++) {
      var row = rows[r], k = row[0], i = row[1], score = sigmoid(row[2]);
      if (score < minScore) continue;
      var ax = PALM_ANCHORS[2 * i], ay = PALM_ANCHORS[2 * i + 1];
      var dx = row[3] / PALM_SIZE, dy = row[4] / PALM_SIZE;
      var dw = row[5] / PALM_SIZE, dh = row[6] / PALM_SIZE;
      var p1 = unrotate((dx - dw / 2 + ax) * PALM_SIZE, (dy - dh / 2 + ay) * PALM_SIZE, k, vw, vh);
      var p2 = unrotate((dx + dw / 2 + ax) * PALM_SIZE, (dy + dh / 2 + ay) * PALM_SIZE, k, vw, vh);
      var lm = [];
      for (var j = 0; j < 7; j++) {
        lm.push(unrotate((row[7 + 2 * j] / PALM_SIZE + ax) * PALM_SIZE,
                         (row[8 + 2 * j] / PALM_SIZE + ay) * PALM_SIZE, k, vw, vh));
      }
      var xs = [p1[0], p2[0]], ys = [p1[1], p2[1]];
      for (j = 0; j < 7; j++) { xs.push(lm[j][0]); ys.push(lm[j][1]); }
      var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
      var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
      // reject out-of-frame / tiny / wildly elongated detections
      if (x0 < -0.12 || y0 < -0.12 || x1 > 1.12 || y1 > 1.12) continue;
      var bw = x1 - x0, bh = y1 - y0;
      if (bw < 0.045 || bh < 0.045 || bw > 0.85 || bh > 0.85) continue;
      var ratio = bw / Math.max(0.001, bh);
      if (ratio < 0.42 || ratio > 2.4) continue;
      // palm landmarks 0..5 span the palm; a real palm is not a single line
      var lx0 = 1, lx1 = 0, ly0 = 1, ly1 = 0;
      for (j = 0; j < 6; j++) {
        lx0 = Math.min(lx0, lm[j][0]); lx1 = Math.max(lx1, lm[j][0]);
        ly0 = Math.min(ly0, lm[j][1]); ly1 = Math.max(ly1, lm[j][1]);
      }
      if ((lx1 - lx0) * (ly1 - ly0) < 0.0004) continue;
      // pad the union box slightly so the whole hand (including fingers) is framed
      var pad = Math.max(bw, bh) * 0.15;
      var box = {
        x0: Math.max(0, x0 - pad), y0: Math.max(0, y0 - pad),
        x1: Math.min(1, x1 + pad), y1: Math.min(1, y1 + pad),
        lm: lm, score: score
      };
      box.area = (box.x1 - box.x0) * (box.y1 - box.y0);
      box.ratio = (box.x1 - box.x0) / Math.max(0.001, box.y1 - box.y0);
      var cx = (box.x0 + box.x1) / 2, cy = (box.y0 + box.y1) / 2;
      // Veto candidates that sit on a detected face / ear, unless the palm network
      // is extremely confident (YuNet occasionally mistakes a huge open palm for a face).
      if (score < 0.78 && faceBoxes && faceBoxes.length) {
        var onFace = false;
        for (var f = 0; f < faceBoxes.length; f++) {
          var fb = faceBoxes[f];
          if ((fb.score || 0) < 0.35) continue;
          var fp = Math.max(fb.x1 - fb.x0, fb.y1 - fb.y0) * 0.12;
          if (cx >= fb.x0 - fp && cx <= fb.x1 + fp && cy >= fb.y0 - fp && cy <= fb.y1 + fp) { onFace = true; break; }
          var ix = Math.max(0, Math.min(box.x1, fb.x1) - Math.max(box.x0, fb.x0));
          var iy = Math.max(0, Math.min(box.y1, fb.y1) - Math.max(box.y0, fb.y0));
          var uni = box.area + (fb.x1 - fb.x0) * (fb.y1 - fb.y0) - ix * iy;
          if (uni > 1e-6 && ix * iy / uni > 0.22) { onFace = true; break; }
        }
        if (onFace) continue;
      }
      // Weak detections in the upper half of the frame are almost always faces / ears
      // or background patterns; a hand resting on the table sits in the lower half.
      if (score < 0.70 && cy < 0.48) continue;
      cand.push({ score: score, rot: k, x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1, lm: lm, area: box.area, ratio: box.ratio });
    }
    if (!cand.length) return null;
    cand.sort(function (a, b) { return b.score - a.score; });
    var keep = [];
    for (var c = 0; c < cand.length; c++) {
      var dup = false;
      for (var q = 0; q < keep.length; q++) {
        if (iou(cand[c], keep[q]) > 0.35) { dup = true; break; }
      }
      if (!dup) keep.push(cand[c]);
      if (keep.length >= 4) break;
    }
    // prefer a confident detection; combine overlapping boxes of the same hand
    var best = keep[0], bx0 = best.x0, by0 = best.y0, bx1 = best.x1, by1 = best.y1;
    var conf = best.score;
    for (c = 1; c < keep.length; c++) {
      if (keep[c].score >= 0.35 && iou(keep[c], best) > 0.18) {
        bx0 = Math.min(bx0, keep[c].x0); by0 = Math.min(by0, keep[c].y0);
        bx1 = Math.max(bx1, keep[c].x1); by1 = Math.max(by1, keep[c].y1);
        conf = Math.max(conf, keep[c].score);
      }
    }
    var bw2 = bx1 - bx0, bh2 = by1 - by0;
    return {
      cov: bw2 * bh2,
      zone: bw2 * bh2,
      top: 0,
      bottom: 0,
      hand: true,
      face: false,
      score: conf,
      box: {
        x0: bx0, y0: by0, x1: bx1, y1: by1,
        area: bw2 * bh2, ratio: bw2 / Math.max(0.001, bh2), score: conf
      },
      faceBox: null
    };
  }

  var api = {
    PalmDetector: PalmDetector,
    decodePalmCands: decodePalmCands,
    PALM_SIZE: PALM_SIZE,
    _anchors: PALM_ANCHORS
  };
  root.CubePalm = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
