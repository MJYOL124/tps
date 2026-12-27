/*
 * CubeTPS Vision
 * Browser-side, privacy-friendly computer vision for a Rubik's-cube speed tracker.
 *
 *   CubeFinder   - ONNX Runtime Web + two tiny corner networks (finder / refiner) locate the
 *                  cube's 7 visible corners in the live video and track them smoothly.
 *   motionScore  - de-flickered frame-to-frame motion inside the cube patch (live trigger).
 *   analyzeSolve - offline analysis of a recorded solve: counts turns, timing, TPS curve, pauses.
 *
 * Corner model: "CubeCheck" by darshanvss (AGPL-3.0), https://github.com/darshanvss/cubecheck
 * No pixel data and no inference ever leaves this device.
 */
(function (root) {
  'use strict';

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  /* ------------------------------------------------------------------ *
   *  CubeFinder
   * ------------------------------------------------------------------ */

  var IN_PX = 256;
  var MARGIN = 1.35;
  var ACQUIRE_MIN = 0.5;
  var STAY_MIN = 0.38;
  var FINDER_MIN = 0.035;
  var MAX_MISSES = 5;

  function refineView(pts, vw, vh, margin) {
    var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (var i = 0; i < pts.length; i++) {
      if (pts[i][0] < minX) minX = pts[i][0];
      if (pts[i][0] > maxX) maxX = pts[i][0];
      if (pts[i][1] < minY) minY = pts[i][1];
      if (pts[i][1] > maxY) maxY = pts[i][1];
    }
    var cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    var side = Math.max(maxX - minX, maxY - minY) * (margin || MARGIN);
    var shortSide = Math.min(vw, vh);
    if (!(side > 8)) side = shortSide * 0.5;
    side = clamp(side, shortSide * 0.16, Math.max(vw, vh) * 1.6);
    return { cx: cx, cy: cy, side: side };
  }

  function CubeFinder(opts) {
    this.mode = (opts && opts.mode === 'worker') ? 'worker' : 'local';
    this.loaded = false;
    this.finder = null;
    this.refiner = null;
    this.ort = null;
    this.canvas = null;
    this.ctx = null;
    this.worker = null;
    this.pending = new Map();
    this.jobSeq = 0;
    this._workerReady = null;
    this.tileCanvas = null;
    this.tileCtx = null;
    this.vw = 0;
    this.vh = 0;
    this.track = null;
    this.misses = 0;
    this.lastMs = 0;
    this.lastMode = 'idle';
  }

  /**
   * Load both ONNX models. In worker mode inference runs off the main thread so that
   * motion/turn sampling and video rendering never stall while the model is thinking.
   * @param {{mode?:string, ort?:Object, base:string, wasmPaths:string, workerUrl?:string, runtimeUrl?:string}} opts
   */
  CubeFinder.prototype.load = async function (opts) {
    var base = opts.base;
    if (this.mode === 'worker') {
      if (typeof Worker === 'undefined' || typeof OffscreenCanvas === 'undefined') {
        throw new Error('当前浏览器不支持后台推理线程');
      }
      if (this.worker) {
        try { this.worker.terminate(); } catch (e) { /* ignore */ }
        this.worker = null;
      }
      this.loaded = false;
      var self = this;
      var worker = new Worker(opts.workerUrl);
      this.worker = worker;
      this.pending = new Map();
      worker.onmessage = function (ev) { self._onWorkerMessage(ev.data); };
      worker.onerror = function (ev) {
        var err = new Error('推理线程异常' + (ev && ev.message ? '：' + ev.message : ''));
        if (self._workerReady) { self._workerReady.reject(err); self._workerReady = null; }
        self.pending.forEach(function (job) { job.reject(err); });
        self.pending.clear();
      };
      await new Promise(function (resolve, reject) {
        self._workerReady = { resolve: resolve, reject: reject };
        worker.postMessage({
          type: 'init',
          runtimeUrl: opts.runtimeUrl,
          wasmPaths: opts.wasmPaths,
          base: base
        });
      });
      this._workerReady = null;
      this.loaded = true;
      return true;
    }

    var ort = opts.ort;
    if (!ort) throw new Error('ONNX Runtime 未加载');
    this.ort = ort;
    try {
      ort.env.wasm.wasmPaths = opts.wasmPaths;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      if (ort.env.logLevel) ort.env.logLevel = 'error';
    } catch (e) { /* older runtimes may not expose env */ }
    var responses = await Promise.all([
      fetch(base + 'finder.onnx'),
      fetch(base + 'refiner.onnx')
    ]);
    if (!responses[0].ok || !responses[1].ok) {
      throw new Error('模型文件获取失败 (' + responses[0].status + '/' + responses[1].status + ')');
    }
    var finderBuf = await responses[0].arrayBuffer();
    var refinerBuf = await responses[1].arrayBuffer();
    var options = { executionProviders: ['wasm'] };
    this.finder = await ort.InferenceSession.create(new Uint8Array(finderBuf), options);
    this.refiner = await ort.InferenceSession.create(new Uint8Array(refinerBuf), options);
    this.loaded = true;
    return true;
  };

  CubeFinder.prototype._onWorkerMessage = function (msg) {
    if (msg.type === 'ready') {
      if (this._workerReady) this._workerReady.resolve();
      return;
    }
    if (msg.type === 'init-error') {
      if (this._workerReady) { this._workerReady.reject(new Error(msg.message || '模型加载失败')); this._workerReady = null; }
      return;
    }
    // The worker is shared with palm / face messages; ignore anything that is not ours.
    if (msg.type !== 'result' && msg.type !== 'error') return;
    var job = this.pending.get(msg.id);
    if (!job) return;
    this.pending.delete(msg.id);
    if (msg.type === 'error') {
      job.reject(new Error(msg.message || '推理失败'));
      return;
    }
    var view = job.view;
    var s = IN_PX / view.side;
    var xy = msg.corners;
    var pts = [];
    for (var k = 0; k < 7; k++) {
      pts.push([
        (xy[2 * k] * IN_PX - IN_PX / 2) / s + view.cx,
        (xy[2 * k + 1] * IN_PX - IN_PX / 2) / s + view.cy
      ]);
    }
    job.resolve({ present: msg.present, pts: pts, ms: msg.ms });
  };

  // Draw the square crop (256x256, grey outside the frame) on the main thread and hand it
  // to the worker as an ImageBitmap. Drawing + transfer is cheap (a few ms at most).
  CubeFinder.prototype._grabTile = async function (video, view) {
    if (!this.tileCanvas) {
      if (typeof OffscreenCanvas !== 'undefined') {
        this.tileCanvas = new OffscreenCanvas(IN_PX, IN_PX);
      } else {
        this.tileCanvas = document.createElement('canvas');
        this.tileCanvas.width = IN_PX;
        this.tileCanvas.height = IN_PX;
      }
      this.tileCtx = this.tileCanvas.getContext('2d');
    }
    var c = this.tileCtx;
    var s = IN_PX / view.side;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = 'rgb(114,114,114)';
    c.fillRect(0, 0, IN_PX, IN_PX);
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = 'high';
    c.setTransform(s, 0, 0, s, IN_PX / 2 - view.cx * s + 0.5 * (1 - s), IN_PX / 2 - view.cy * s + 0.5 * (1 - s));
    c.drawImage(video, 0, 0);
    c.setTransform(1, 0, 0, 1, 0, 0);
    if (typeof this.tileCanvas.transferToImageBitmap === 'function') {
      return this.tileCanvas.transferToImageBitmap();
    }
    return createImageBitmap(this.tileCanvas);
  };

  CubeFinder.prototype._runWorker = async function (netName, video, view) {
    var t0 = performance.now();
    var tile = await this._grabTile(video, view);
    var self = this;
    var jobId = ++this.jobSeq;
    return new Promise(function (resolve, reject) {
      self.pending.set(jobId, {
        view: view,
        reject: reject,
        resolve: function (res) {
          res.ms = performance.now() - t0;
          resolve(res);
        }
      });
      try {
        self.worker.postMessage({ type: 'run', id: jobId, net: netName, bitmap: tile }, [tile]);
      } catch (err) {
        self.pending.delete(jobId);
        if (tile && tile.close) tile.close();
        reject(err);
      }
    });
  };

  CubeFinder.prototype.reset = function () {
    this.track = null;
    this.misses = 0;
  };

  CubeFinder.prototype.setVideoSize = function (vw, vh) {
    if (vw === this.vw && vh === this.vh) return;
    this.vw = vw;
    this.vh = vh;
    this.reset();
  };

  CubeFinder.prototype._prepareCanvas = function () {
    if (this.canvas) return;
    this.canvas = document.createElement('canvas');
    this.canvas.width = IN_PX;
    this.canvas.height = IN_PX;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  };

  // Square crop of the video around (cx, cy) with the given side, resized to 256x256,
  // grey (114) outside the frame, converted to a NCHW float tensor in 0..1.
  CubeFinder.prototype._tensor = function (video, view) {
    this._prepareCanvas();
    var c = this.ctx;
    var s = IN_PX / view.side;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = 'rgb(114,114,114)';
    c.fillRect(0, 0, IN_PX, IN_PX);
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = 'high';
    c.setTransform(s, 0, 0, s, IN_PX / 2 - view.cx * s + 0.5 * (1 - s), IN_PX / 2 - view.cy * s + 0.5 * (1 - s));
    c.drawImage(video, 0, 0);
    var rgba = c.getImageData(0, 0, IN_PX, IN_PX).data;
    var n = IN_PX * IN_PX;
    var input = new Float32Array(3 * n);
    for (var i = 0, p = 0; i < n; i++, p += 4) {
      input[i] = rgba[p] / 255;
      input[n + i] = rgba[p + 1] / 255;
      input[2 * n + i] = rgba[p + 2] / 255;
    }
    c.setTransform(1, 0, 0, 1, 0, 0);
    return new this.ort.Tensor('float32', input, [1, 3, IN_PX, IN_PX]);
  };

  CubeFinder.prototype._runNet = async function (netName, video, view) {
    if (this.mode === 'worker') {
      return this._runWorker(netName, video, view);
    }
    var net = netName === 'refiner' ? this.refiner : this.finder;
    var t0 = performance.now();
    var out = await net.run({ image: this._tensor(video, view) });
    var xy = out.corners.data;
    var present = out.present.data[0];
    var s = IN_PX / view.side;
    var pts = [];
    for (var k = 0; k < 7; k++) {
      pts.push([
        (xy[2 * k] * IN_PX - IN_PX / 2) / s + view.cx,
        (xy[2 * k + 1] * IN_PX - IN_PX / 2) / s + view.cy
      ]);
    }
    var t1 = performance.now();
    return { present: present, pts: pts, ms: t1 - t0 };
  };

  CubeFinder.prototype._snapshotTrack = function (pts) {
    var W = this.vw, H = this.vh;
    var px = [], nx = [], ny = [];
    var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (var i = 0; i < 7; i++) {
      var x = pts[i][0], y = pts[i][1];
      px.push([x, y]);
      nx.push(clamp(x / W, 0, 1));
      ny.push(clamp(y / H, 0, 1));
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    var pad = Math.max(4, 0.045 * Math.max(maxX - minX, maxY - minY));
    var x0 = clamp(minX - pad, 0, W), x1 = clamp(maxX + pad, 0, W);
    var y0 = clamp(minY - pad, 0, H), y1 = clamp(maxY + pad, 0, H);
    return {
      px: px, nx: nx, ny: ny,
      bbox: { x0: x0 / W, y0: y0 / H, x1: x1 / W, y1: y1 / H },
      present: 0, misses: 0, age: 0
    };
  };

  CubeFinder.prototype._smoothTrack = function (prev, pts, present) {
    var alpha = prev.misses > 0 ? 0.68 : 0.46;
    for (var i = 0; i < 7; i++) {
      prev.px[i][0] += (pts[i][0] - prev.px[i][0]) * alpha;
      prev.px[i][1] += (pts[i][1] - prev.px[i][1]) * alpha;
    }
    var W = this.vw, H = this.vh;
    var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (var k = 0; k < 7; k++) {
      var x = prev.px[k][0], y = prev.px[k][1];
      prev.nx[k] = clamp(x / W, 0, 1);
      prev.ny[k] = clamp(y / H, 0, 1);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    var pad = Math.max(4, 0.045 * Math.max(maxX - minX, maxY - minY));
    prev.bbox.x0 = clamp(minX - pad, 0, W) / W;
    prev.bbox.x1 = clamp(maxX + pad, 0, W) / W;
    prev.bbox.y0 = clamp(minY - pad, 0, H) / H;
    prev.bbox.y1 = clamp(maxY + pad, 0, H) / H;
    prev.present += (present - prev.present) * 0.5;
    prev.misses = 0;
    prev.age++;
  };

  CubeFinder.prototype._find = async function (video, now) {
    var W = this.vw, H = this.vh;
    var full = { cx: W / 2, cy: H / 2, side: Math.max(W, H) };
    var fr = await this._runNet('finder', video, full);
    if (fr.present < FINDER_MIN) {
      return { present: 0, pts: fr.pts, source: 'finder-skip' };
    }
    var view = refineView(fr.pts, W, H, MARGIN);
    var rr = await this._runNet('refiner', video, view);
    return { present: rr.present, pts: rr.pts, source: 'full', finderPresent: fr.present };
  };

  /**
   * Run one detection/tracking step.
   * @returns {Promise<{locked:boolean, acquired:boolean, track:?Object, present:number, source:string}>}
   */
  CubeFinder.prototype.detectOnce = async function (video, now) {
    if (!this.loaded || !video || video.readyState < 2 || !video.videoWidth) {
      return { locked: false, acquired: false, track: this.track, present: 0, source: 'idle' };
    }
    if (this.vw !== video.videoWidth || this.vh !== video.videoHeight) {
      this.vw = video.videoWidth; this.vh = video.videoHeight;
    }
    var t0 = performance.now();
    var W = this.vw, H = this.vh;
    var tracked = !!this.track && this.misses <= MAX_MISSES;
    var res, source = 'full';

    if (tracked) {
      var view = refineView(this.track.px, W, H, MARGIN);
      var rr = await this._runNet('refiner', video, view);
      res = { present: rr.present, pts: rr.pts, source: 'track' };
      source = 'track';
      if (rr.present < STAY_MIN) {
        // Tracking crop failed (fast motion, occlusion): re-find on the whole frame.
        var fullRes = await this._find(video, now);
        if (fullRes.present > res.present) { res = fullRes; source = fullRes.source; }
      }
    } else {
      res = await this._find(video, now);
      source = res.source;
    }

    var accepted = res.present >= (tracked ? STAY_MIN : ACQUIRE_MIN);
    var acquired = false;
    if (accepted) {
      if (!tracked) {
        this.track = this._snapshotTrack(res.pts);
        this.track.present = res.present;
        this.misses = 0;
        acquired = true;
      } else {
        this._smoothTrack(this.track, res.pts, res.present);
        this.misses = 0;
      }
    } else if (this.track) {
      this.misses++;
      if (this.misses > MAX_MISSES) {
        this.track = null;
        source = 'lost';
      } else {
        this.track.misses = this.misses;
        source = 'hold';
      }
    } else {
      source = 'search';
    }

    this.lastMs = performance.now() - t0;
    this.lastMode = source;
    return {
      locked: !!this.track,
      acquired: acquired,
      track: this.track,
      present: res.present,
      source: source
    };
  };

  /* ------------------------------------------------------------------ *
   *  Motion scoring
   *  Frame-to-frame motion inside the cube patch: mean absolute difference
   *  after removing the average brightness shift (auto-exposure flicker),
   *  so a global lighting change contributes ~0.
   * ------------------------------------------------------------------ */

  function motionScore(prev, cur, n) {
    var sum = 0, i, d;
    for (i = 0; i < n; i++) sum += cur[i] - prev[i];
    var mean = sum / n;
    var mad = 0;
    for (i = 0; i < n; i++) { d = cur[i] - prev[i] - mean; mad += d < 0 ? -d : d; }
    return mad / n;
  }

  /* ------------------------------------------------------------------ *
   *  SolveAnalyzer: offline analysis of recorded frames
   *  Frames: [{t: ms, data: Uint8Array(N)}] sampled at camera frame rate.
   *  1) per-frame motion score (de-flickered), 3-point smoothing
   *  2) activity bursts via hysteresis against an adaptive noise floor
   *  3) peaks inside bursts; long merged gaps split using the clip's own
   *     shortest stable peak spacing as the base move period
   *  4) stats: duration, avg / peak TPS (1 s sliding window), pauses, curve
   * ------------------------------------------------------------------ */

  var SENSITIVITY = {
    low:    { enter: 0.32,  exit: 0.15,  minSep: 78, promAbs: 1.0,  promRel: 0.10, pauseMs: 480 },
    normal: { enter: 0.23,  exit: 0.105, minSep: 60, promAbs: 0.75, promRel: 0.08, pauseMs: 420 },
    high:   { enter: 0.165, exit: 0.075, minSep: 50, promAbs: 0.55, promRel: 0.06, pauseMs: 360 }
  };

  function quantileSorted(sorted, q) {
    if (!sorted.length) return 0;
    var pos = (sorted.length - 1) * q;
    var lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function emptySolve(opts) {
    return {
      count: 0, moves: [], startMs: 0, endMs: 0, durationMs: 0,
      avgTps: 0, maxTps: 0, maxAt: 0,
      pauses: { totalMs: 0, longestMs: 0, count: 0, spans: [] },
      curve: [{ t: 0, v: 0 }],
      floor: 0, top: 0, scale: 0, fps: 0, _s: null, _frames: null, _opts: opts
    };
  }

  /**
   * @param {Array<{t:number,data:Uint8Array|Uint8ClampedArray}>} frames
   * @param {{sensitivity?:string, pauseMs?:number, curveStepMs?:number, withCurve?:boolean}} opts
   */
  function analyzeSolve(frames, opts) {
    opts = opts || {};
    var P = SENSITIVITY[opts.sensitivity] || SENSITIVITY.normal;
    var n = frames ? frames.length : 0;
    if (n < 6) return emptySolve(opts);
    var i, a, b, q, k;
    var dts = [];
    for (i = 1; i < n; i++) {
      var dd = frames[i].t - frames[i - 1].t;
      if (dd > 0) dts.push(dd);
    }
    if (dts.length < 4) return emptySolve(opts);
    dts.sort(function (x, y) { return x - y; });
    var medDt = dts[Math.floor(dts.length / 2)] || 16.7;
    var N = frames[0].data.length;

    var raw = new Float64Array(n);
    var valid = new Uint8Array(n);
    for (i = 1; i < n; i++) {
      var dt = frames[i].t - frames[i - 1].t;
      if (dt > 3 * medDt || dt <= 0) { raw[i] = 0; valid[i] = 0; continue; }
      raw[i] = motionScore(frames[i - 1].data, frames[i].data, N);
      valid[i] = 1;
    }
    // 3-point weighted smoothing (skips gaps)
    var s = new Float64Array(n);
    for (i = 1; i < n; i++) {
      if (!valid[i]) { s[i] = 0; continue; }
      var l = i > 1 && valid[i - 1] ? raw[i - 1] : raw[i];
      var r = i < n - 1 && valid[i + 1] ? raw[i + 1] : raw[i];
      s[i] = 0.25 * l + 0.5 * raw[i] + 0.25 * r;
    }
    var vals = [];
    for (i = 1; i < n; i++) if (valid[i]) vals.push(s[i]);
    vals.sort(function (x, y) { return x - y; });
    var floor = quantileSorted(vals, 0.2);
    var top = quantileSorted(vals, 0.95);
    var scale = top - floor;

    function zeroResult() {
      var z = emptySolve(opts);
      z.floor = floor; z.top = top; z.scale = scale; z.fps = 1000 / medDt;
      z._s = s; z._frames = frames; z._valid = valid;
      return z;
    }
    if (scale < 2.0) return zeroResult();

    var enter = floor + Math.max(1.5, P.enter * scale);
    var exit = floor + Math.max(0.8, P.exit * scale);
    var prom = Math.max(P.promAbs, P.promRel * scale);

    // 1) activity bursts
    var bursts = [];
    i = 1;
    while (i < n) {
      if (valid[i] && s[i] >= enter) {
        var start = i;
        while (start > 1 && valid[start - 1] && s[start - 1] > exit) start--;
        var j = i;
        while (j + 1 < n && (!valid[j + 1] || s[j + 1] > exit)) j++;
        var bpeak = 0;
        for (k = start; k <= j; k++) if (s[k] > bpeak) bpeak = s[k];
        if ((j - start + 1 >= 2) || bpeak > 2 * enter) bursts.push({ start: start, end: j, peak: bpeak });
        i = j + 1;
      } else i++;
    }
    if (!bursts.length) return zeroResult();

    // drop tiny, weak bursts (camera glitches / a couple of stray frames) that are
    // negligible compared with the main activity; real moves are either strong or long
    if (bursts.length > 1) {
      var maxBurstPeak = 0;
      for (q = 0; q < bursts.length; q++) if (bursts[q].peak > maxBurstPeak) maxBurstPeak = bursts[q].peak;
      var keptBursts = [];
      for (q = 0; q < bursts.length; q++) {
        var bb = bursts[q];
        var durB = frames[bb.end].t - frames[bb.start].t;
        var tinyB = (bb.end - bb.start + 1) <= 4 || durB <= 75;
        if (tinyB && bb.peak < 0.35 * maxBurstPeak) continue;
        keptBursts.push(bb);
      }
      bursts = keptBursts;
      if (!bursts.length) return zeroResult();
    }

    // 2) peaks inside each burst (prominence filtered, min separation)
    var minSep = P.minSep;
    for (q = 0; q < bursts.length; q++) {
      b = bursts[q];
      var cand = [];
      for (k = b.start; k <= b.end; k++) {
        var v = s[k];
        var lv2 = k > b.start ? s[k - 1] : -Infinity;
        var rv2 = k < b.end ? s[k + 1] : -Infinity;
        if (v >= lv2 && v > rv2) cand.push(k);
      }
      var keep = [];
      for (k = 0; k < cand.length; k++) if (s[cand[k]] >= enter * 0.8) keep.push(cand[k]);
      if (!keep.length) {
        var mk = b.start;
        for (k = b.start; k <= b.end; k++) if (s[k] > s[mk]) mk = k;
        keep = [mk];
      }
      var sel = [];
      for (k = 0; k < keep.length; k++) {
        var pk = keep[k];
        // walk left / right while below the peak, find the deepest valley within prominence distance
        var lval = s[pk], kk = pk - 1;
        while (kk >= b.start && s[kk] < s[pk]) { if (s[kk] < lval) lval = s[kk]; kk--; }
        var rval = s[pk], kk2 = pk + 1;
        while (kk2 <= b.end && s[kk2] < s[pk]) { if (s[kk2] < rval) rval = s[kk2]; kk2++; }
        if (s[pk] - Math.max(lval, rval) >= prom || s[pk] === b.peak) sel.push(pk);
      }
      sel.sort(function (x, y) { return x - y; });
      var merged = [];
      for (k = 0; k < sel.length; k++) {
        if (merged.length && frames[sel[k]].t - frames[merged[merged.length - 1]].t < minSep) {
          if (s[sel[k]] > s[merged[merged.length - 1]]) merged[merged.length - 1] = sel[k];
        } else merged.push(sel[k]);
      }
      // v3: plateau merge — a single move rendered at constant speed is a flat plateau whose
      // noise bumps look like several peaks; merge neighbouring peaks when the smoothed score
      // between them never dips below valleyFrac of the burst amplitude.
      var vThr = floor + (opts.valleyFrac === undefined ? 0.42 : opts.valleyFrac) * (b.peak - floor);
      var merged2 = [];
      for (k = 0; k < merged.length; k++) {
        var pk2 = merged[k];
        if (merged2.length) {
          var prevPk = merged2[merged2.length - 1];
          var dip = Infinity;
          for (var vv = prevPk + 1; vv < pk2; vv++) if (s[vv] < dip) dip = s[vv];
          if (dip > vThr && frames[pk2].t - frames[prevPk].t < Math.max(160, minSep * 2.2)) {
            if (s[pk2] > s[prevPk]) merged2[merged2.length - 1] = pk2;
            continue;
          }
        }
        merged2.push(pk2);
      }
      b._peaks = merged2;
    }

    // 3) split merged gaps using the clip's shortest stable peak spacing as base period
    var gapsAll = [];
    for (q = 0; q < bursts.length; q++) {
      var mp0 = bursts[q]._peaks;
      for (k = 1; k < mp0.length; k++) gapsAll.push(frames[mp0[k]].t - frames[mp0[k - 1]].t);
    }
    var g0 = 0;
    if (gapsAll.length >= 1) {
      gapsAll.sort(function (x, y) { return x - y; });
      g0 = quantileSorted(gapsAll, 0.25);
      g0 = clamp(g0, 50, 320);
    }
    var moves = [];
    for (q = 0; q < bursts.length; q++) {
      b = bursts[q];
      var mp = b._peaks.slice();
      var bStartT = frames[b.start].t, bEndT = frames[b.end].t;
      // Burst-local unit period: a slow burst (all of its own gaps longer than 1.55*g0)
      // must not be split by the faster rhythm of other bursts in the same clip.
      var unit = g0;
      if (mp.length >= 2) {
        var localGaps = [];
        for (k = 1; k < mp.length; k++) localGaps.push(frames[mp[k]].t - frames[mp[k - 1]].t);
        if (g0) {
          var shortG = [];
          for (k = 0; k < localGaps.length; k++) if (localGaps[k] <= 1.5 * g0) shortG.push(localGaps[k]);
          if (shortG.length) {
            shortG.sort(function (x, y) { return x - y; });
            unit = clamp(quantileSorted(shortG, 0.25), 45, 320);
          } else {
            localGaps.sort(function (x, y) { return x - y; });
            unit = clamp(quantileSorted(localGaps, 0.5), 45, 350);
          }
        }
      }
      if (!mp.length) {
        var nb = unit ? Math.max(1, Math.round((bEndT - bStartT) / unit)) : 1;
        for (k = 0; k < nb; k++) moves.push({ t: bStartT + (bEndT - bStartT) * (k + 0.5) / nb, amp: b.peak, burst: q });
        continue;
      }
      if (unit && mp.length >= 2) {
        // head: moves before the first detected peak
        var head = frames[mp[0]].t - bStartT;
        var headExtra = Math.max(0, Math.round(head / unit - 0.8));
        for (k = headExtra; k >= 1; k--) {
          moves.push({ t: frames[mp[0]].t - k * head / (headExtra + 0.55), amp: b.peak, burst: q });
        }
        for (k = 0; k < mp.length; k++) {
          if (k > 0) {
            var gapP = frames[mp[k]].t - frames[mp[k - 1]].t;
            if (gapP > 1.5 * unit) {
              var nm = Math.round(gapP / unit);
              for (var e = 1; e < nm; e++) {
                moves.push({ t: frames[mp[k - 1]].t + gapP * e / nm, amp: Math.min(s[mp[k - 1]], s[mp[k]]), burst: q });
              }
            }
          }
          moves.push({ t: frames[mp[k]].t, amp: s[mp[k]], burst: q });
        }
        // tail: moves after the last detected peak
        var tail = bEndT - frames[mp[mp.length - 1]].t;
        var tailExtra = Math.max(0, Math.round(tail / unit - 0.8));
        for (k = 1; k <= tailExtra; k++) {
          moves.push({ t: frames[mp[mp.length - 1]].t + k * tail / (tailExtra + 0.55), amp: b.peak, burst: q });
        }
      } else {
        for (k = 0; k < mp.length; k++) moves.push({ t: frames[mp[k]].t, amp: s[mp[k]], burst: q });
      }
    }
    moves.sort(function (x, y) { return x.t - y.t; });

    var count = moves.length;
    var first = bursts[0], last = bursts[bursts.length - 1];
    var startMs = Math.max(0, frames[first.start].t - medDt);
    var endMs = Math.min(frames[n - 1].t, frames[last.end].t + medDt);
    var durationMs = Math.max(1, endMs - startMs);

    // 4) stats
    var maxTps = 0, maxAt = 0;
    var bi = 0;
    for (a = 0; a < count; a++) {
      if (bi < a) bi = a;
      while (bi + 1 < count && moves[bi + 1].t - moves[a].t < 1000) bi++;
      var cnt = bi - a + 1;
      if (cnt > maxTps) { maxTps = cnt; maxAt = moves[a].t - startMs; }
    }
    var avgTps = count / (durationMs / 1000);

    // pauses: gap between consecutive moves beyond the normal move rhythm
    var pauseGap = opts.pauseMs || P.pauseMs;
    var activeGaps = [];
    for (k = 1; k < count; k++) {
      var g = moves[k].t - moves[k - 1].t;
      if (g <= pauseGap) activeGaps.push(g);
    }
    activeGaps.sort(function (x, y) { return x - y; });
    var baseGap = activeGaps.length ? quantileSorted(activeGaps, 0.5) : 80;
    baseGap = clamp(baseGap, 45, 140);
    var spans = [];
    var totalMs = 0, longestMs = 0;
    for (k = 1; k < count; k++) {
      var gap = moves[k].t - moves[k - 1].t;
      if (gap > pauseGap + baseGap * 0.5) {
        var ms = gap - baseGap;
        spans.push({ from: moves[k - 1].t - startMs + baseGap * 0.5, to: moves[k].t - startMs - baseGap * 0.5, ms: ms, afterMove: k });
        totalMs += ms;
        if (ms > longestMs) longestMs = ms;
      }
    }

    var normMoves = moves.map(function (m) { return { t: m.t - startMs, amp: m.amp }; });
    var out = {
      count: count,
      moves: normMoves,
      startMs: startMs, endMs: endMs, durationMs: durationMs,
      avgTps: avgTps, maxTps: maxTps, maxAt: maxAt,
      pauses: { totalMs: totalMs, longestMs: longestMs, count: spans.length, spans: spans },
      bursts: bursts.map(function (bb) { return { from: frames[bb.start].t - startMs, to: frames[bb.end].t - startMs }; }),
      curve: [],
      floor: floor, top: top, scale: scale, fps: 1000 / medDt,
      _s: s, _frames: frames, _valid: valid
    };
    out.curve = buildCurve(normMoves, durationMs, opts.curveStepMs || 100);
    return out;
  }

  // rolling 1 s TPS sampled every `step` ms along the solve
  function buildCurve(moves, durationMs, step) {
    step = step || 100;
    var pts = [];
    var hi = 0, lo = 0, n = moves.length;
    for (var t = 0; t <= durationMs + 0.5; t += step) {
      while (hi < n && moves[hi].t <= t) hi++;
      while (lo < hi && moves[lo].t < t - 1000) lo++;
      pts.push({ t: t, v: hi - lo });
    }
    var lastV = pts.length ? pts[pts.length - 1].v : 0;
    if (!pts.length || pts[pts.length - 1].t < durationMs - 1) pts.push({ t: durationMs, v: lastV });
    return pts;
  }



  /* ------------------------------------------------------------------ *
   *  v3: plateau-aware move segmentation (offline analysis of the recording)
   *  Same motion score as analyzeSolve, but tuned for constant-speed turns:
   *  an active run is one move when short; long continuous runs are split
   *  with prominence peaks + the clip's unit period.
   * ------------------------------------------------------------------ */

  function segmentMoves(frames, opts) {
    opts = opts || {};
    var P = SENSITIVITY[opts.sensitivity] || SENSITIVITY.normal;
    var n = frames ? frames.length : 0;
    var out = emptySolve(opts);
    if (n < 6) return out;
    var i, k, q;
    var dts = [];
    for (i = 1; i < n; i++) { var dd = frames[i].t - frames[i - 1].t; if (dd > 0) dts.push(dd); }
    if (dts.length < 4) return out;
    dts.sort(function (a, b) { return a - b; });
    var medDt = dts[dts.length >> 1] || 16.7;
    var N = frames[0].data.length;
    var raw = new Float64Array(n), valid = new Uint8Array(n);
    for (i = 1; i < n; i++) {
      var dt = frames[i].t - frames[i - 1].t;
      if (dt > 3 * medDt || dt <= 0) { raw[i] = 0; valid[i] = 0; continue; }
      raw[i] = motionScore(frames[i - 1].data, frames[i].data, N);
      valid[i] = 1;
    }
    var s = new Float64Array(n);
    for (i = 1; i < n; i++) {
      if (!valid[i]) { s[i] = 0; continue; }
      var l = i > 1 && valid[i - 1] ? raw[i - 1] : raw[i];
      var r = i < n - 1 && valid[i + 1] ? raw[i + 1] : raw[i];
      s[i] = 0.25 * l + 0.5 * raw[i] + 0.25 * r;
    }
    var vals = [];
    for (i = 1; i < n; i++) if (valid[i]) vals.push(s[i]);
    vals.sort(function (a, b) { return a - b; });
    var floor = quantileSorted(vals, 0.2);
    var top = quantileSorted(vals, 0.95);
    var scale = top - floor;
    out.floor = floor; out.top = top; out.scale = scale; out.fps = 1000 / medDt;
    out._s = s; out._frames = frames; out._valid = valid;
    if (scale < 1.2) return out;

    var peakVal = 0;
    for (i = 1; i < n; i++) if (s[i] > peakVal) peakVal = s[i];
    var denom = Math.max(0.001, peakVal - floor);
    var act = new Float64Array(n);
    for (i = 0; i < n; i++) act[i] = clamp((s[i] - floor) / denom, 0, 1);
    var ENTER = opts.enter === undefined ? 0.16 : opts.enter;
    var EXIT = opts.exit === undefined ? 0.07 : opts.exit;

    // 1) activity regions (hysteresis, tolerant exit so a plateau stays one region)
    var bursts = [];
    i = 1;
    while (i < n) {
      if (valid[i] && act[i] >= ENTER) {
        var a0 = i;
        while (a0 > 1 && valid[a0 - 1] && act[a0 - 1] > EXIT) a0--;
        var b0 = i;
        while (b0 + 1 < n && (!valid[b0 + 1] || act[b0 + 1] > EXIT)) b0++;
        bursts.push({ a: a0, b: b0 });
        i = b0 + 1;
      } else i++;
    }
    if (!bursts.length) return out;

    // split bursts at genuinely quiet frames (raw motion ~0) so two quick consecutive
    // turns separated by only one or two still frames count as separate moves
    (function splitQuiet() {
      var outB = [];
      for (var q0 = 0; q0 < bursts.length; q0++) {
        var B0 = bursts[q0];
        var cuts = [];
        for (var k0 = B0.a; k0 <= B0.b; k0++) {
          var rawN = clamp((raw[k0] - floor) / denom, 0, 1);
          if (rawN < 0.10 && k0 > B0.a && k0 < B0.b) {
            if (cuts.length && cuts[cuts.length - 1][1] === k0 - 1) cuts[cuts.length - 1][1] = k0;
            else cuts.push([k0, k0]);
          }
        }
        if (!cuts.length) { outB.push(B0); continue; }
        var curA = B0.a;
        for (var ci = 0; ci < cuts.length; ci++) {
          var c0 = cuts[ci][0], c1 = cuts[ci][1];
          var mid = (c0 + c1) >> 1;
          var pkL = 0, pkR = 0;
          for (var kk = curA; kk < mid; kk++) if (act[kk] > pkL) pkL = act[kk];
          for (kk = mid + 1; kk <= B0.b; kk++) if (act[kk] > pkR) pkR = act[kk];
          if (pkL > 0.40 && pkR > 0.40) {
            if (mid - 1 >= curA) outB.push({ a: curA, b: mid - 1 });
            curA = mid + 1;
          }
        }
        if (curA <= B0.b) outB.push({ a: curA, b: B0.b });
      }
      bursts = outB;
    })();

    function wcentroid(a, b) {
      var sw = 0, st = 0;
      for (var j = a; j <= b; j++) { var w = Math.max(0, act[j] - 0.04); sw += w; st += w * frames[j].t; }
      if (sw <= 0) return (frames[a].t + frames[b].t) / 2;
      return st / sw;
    }

    // 2) peaks per burst, merged when the valley between them is not a real pause
    var segs = []; // {a, b, rep, amp}
    for (q = 0; q < bursts.length; q++) {
      var B = bursts[q];
      var cand = [];
      for (k = B.a; k <= B.b; k++) {
        var lv = k > B.a ? s[k - 1] : -Infinity, rv = k < B.b ? s[k + 1] : -Infinity;
        if (act[k] >= 0.33 && s[k] >= lv && s[k] > rv) cand.push(k);
      }
      if (!cand.length) {
        var mk = B.a; for (k = B.a; k <= B.b; k++) if (s[k] > s[mk]) mk = k;
        cand = [mk];
      }
      var minSep = Math.max(50, Math.min(P.minSep, 70));
      var sel = [];
      for (k = 0; k < cand.length; k++) {
        if (sel.length && frames[cand[k]].t - frames[sel[sel.length - 1]].t < minSep) {
          if (s[cand[k]] > s[sel[sel.length - 1]]) sel[sel.length - 1] = cand[k];
        } else sel.push(cand[k]);
      }
      var mergedP = [];
      for (k = 0; k < sel.length; k++) {
        var pk = sel[k];
        if (mergedP.length) {
          var pp = mergedP[mergedP.length - 1];
          var mn = Infinity, at = pp;
          for (var j = pp + 1; j < pk; j++) if (act[j] < mn) { mn = act[j]; at = j; }
          if (mn > 0.44 * Math.min(act[pp], act[pk])) {
            // no real pause: same move plateau
            if (s[pk] > s[pp]) mergedP[mergedP.length - 1] = pk;
            continue;
          }
        }
        mergedP.push(pk);
      }
      // boundaries between peaks = deepest valley between them
      var bnds = [];
      for (k = 0; k < mergedP.length - 1; k++) {
        var p1 = mergedP[k], p2 = mergedP[k + 1], mn2 = Infinity, at2 = Math.round((p1 + p2) / 2);
        for (var jj = p1 + 1; jj < p2; jj++) if (act[jj] < mn2) { mn2 = act[jj]; at2 = jj; }
        bnds.push(at2);
      }
      for (k = 0; k < mergedP.length; k++) {
        var sa = k === 0 ? B.a : Math.round((bnds[k - 1] + mergedP[k - 1]) / 2) + Math.floor((mergedP[k] - bnds[k - 1]) / 2);
        var sb = k === mergedP.length - 1 ? B.b : Math.round((bnds[k] + mergedP[k + 1]) / 2) + Math.floor((mergedP[k] - bnds[k]) / 2);
        // simpler: segment spans from middle of left valley to middle of right valley
        sa = k === 0 ? B.a : Math.round((bnds[k - 1] + mergedP[k]) / 2);
        sb = k === mergedP.length - 1 ? B.b : Math.round((mergedP[k] + bnds[k]) / 2);
        if (sb < sa) sb = sa;
        segs.push({ a: sa, b: sb, rep: mergedP[k], amp: s[mergedP[k]] });
      }
    }

    // 3) long segments (continuous fast turning) → split by prominence peaks or unit period
    var durs = segs.map(function (sg) { return frames[sg.b].t - frames[sg.a].t + medDt; });
    var dsorted = durs.slice().sort(function (a, b) { return a - b; });
    var unit = quantileSorted(dsorted, 0.5);
    var shortD = dsorted.filter(function (v) { return v <= (dsorted[0] || 100) * 1.9; });
    if (shortD.length >= 1 && shortD.length < dsorted.length) unit = quantileSorted(shortD, 0.5);
    unit = clamp(unit, 75, 400);
    var events = [];
    for (q = 0; q < segs.length; q++) {
      var sg = segs[q];
      var len = frames[sg.b].t - frames[sg.a].t + medDt;
      var maxLen = Math.max(520, unit * 2.15);
      if (len <= maxLen) {
        events.push({ t: wcentroid(sg.a, sg.b), amp: sg.amp });
        continue;
      }
      // find prominent local maxima within the segment
      var cand2 = [];
      for (k = sg.a + 1; k < sg.b; k++) {
        if (act[k] >= 0.3 && s[k] >= s[k - 1] && s[k] > s[k + 1]) cand2.push(k);
      }
      var peaks = [];
      var minSep2 = Math.max(52, P.minSep * 0.8);
      for (k = 0; k < cand2.length; k++) {
        var pk3 = cand2[k];
        var lv2 = act[pk3], j1 = pk3 - 1;
        while (j1 >= sg.a && act[j1] < act[pk3]) { if (act[j1] < lv2) lv2 = act[j1]; j1--; }
        var rv2 = act[pk3], j2 = pk3 + 1;
        while (j2 <= sg.b && act[j2] < act[pk3]) { if (act[j2] < rv2) rv2 = act[j2]; j2++; }
        if (act[pk3] - Math.max(lv2, rv2) < 0.12) continue;
        if (peaks.length && frames[pk3].t - frames[peaks[peaks.length - 1]].t < minSep2) {
          if (s[pk3] > s[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = pk3;
        } else peaks.push(pk3);
      }
      // merge peaks that belong to one plateau of this segment
      var mp2 = [];
      for (k = 0; k < peaks.length; k++) {
        var pk4 = peaks[k];
        if (mp2.length) {
          var pp2 = mp2[mp2.length - 1], mn3 = Infinity;
          for (var j3 = pp2 + 1; j3 < pk4; j3++) if (act[j3] < mn3) mn3 = act[j3];
          if (mn3 > 0.44 * Math.min(act[pp2], act[pk4])) {
            if (s[pk4] > s[pp2]) mp2[mp2.length - 1] = pk4;
            continue;
          }
        }
        mp2.push(pk4);
      }
      if (mp2.length <= 1) {
        var parts = Math.max(2, Math.round(len / unit));
        for (k = 0; k < parts; k++) {
          var aa = sg.a + Math.floor((sg.b - sg.a + 1) * k / parts);
          var bb = sg.a + Math.floor((sg.b - sg.a + 1) * (k + 1) / parts) - 1;
          events.push({ t: wcentroid(aa, Math.max(aa, bb)), amp: sg.amp });
        }
        continue;
      }
      // boundaries between peaks
      var pb = [];
      for (k = 0; k < mp2.length - 1; k++) {
        var q1 = mp2[k], q2 = mp2[k + 1], mn4 = Infinity, at4 = q1;
        for (var j4 = q1 + 1; j4 < q2; j4++) if (act[j4] < mn4) { mn4 = act[j4]; at4 = j4; }
        pb.push(at4);
      }
      var sub = [];
      for (k = 0; k < mp2.length; k++) {
        var xa = k === 0 ? sg.a : Math.round((pb[k - 1] + mp2[k]) / 2);
        var xb = k === mp2.length - 1 ? sg.b : Math.round((mp2[k] + pb[k]) / 2);
        if (xb < xa) xb = xa;
        sub.push({ a: xa, b: xb, amp: s[mp2[k]] });
      }
      // uniform split for still-too-long sub segments
      for (k = 0; k < sub.length; k++) {
        var sb2 = sub[k];
        var l2 = frames[sb2.b].t - frames[sb2.a].t + medDt;
        var p2 = l2 > Math.max(420, unit * 1.8) ? Math.max(2, Math.round(l2 / unit)) : 1;
        for (var e = 0; e < p2; e++) {
          var ea = sb2.a + Math.floor((sb2.b - sb2.a + 1) * e / p2);
          var eb = sb2.a + Math.floor((sb2.b - sb2.a + 1) * (e + 1) / p2) - 1;
          events.push({ t: wcentroid(ea, Math.max(ea, eb)), amp: sb2.amp });
        }
      }
    }
    events.sort(function (a, b) { return a.t - b.t; });
    if (events.length >= 3) {
      // drop micro-spikes caused by box/crop jitter (far weaker than any real turn)
      var topAmp = 0;
      for (i = 0; i < events.length; i++) if (events[i].amp > topAmp) topAmp = events[i].amp;
      var keepEv = [];
      for (i = 0; i < events.length; i++) if (events[i].amp >= 0.20 * topAmp) keepEv.push(events[i]);
      if (keepEv.length) events = keepEv;
    }
    if (!events.length) return out;

    var startMs = Math.max(0, events[0].t - medDt);
    var endMs = Math.min(frames[n - 1].t, events[events.length - 1].t + medDt);
    var durationMs = Math.max(1, endMs - startMs);
    var count = events.length;
    var maxTps = 0, maxAt = 0, bi = 0;
    for (i = 0; i < count; i++) {
      if (bi < i) bi = i;
      while (bi + 1 < count && events[bi + 1].t - events[i].t < 1000) bi++;
      var cnt = bi - i + 1;
      if (cnt > maxTps) { maxTps = cnt; maxAt = events[i].t - startMs; }
    }
    var avgTps = count / (durationMs / 1000);
    var pauseGap = opts.pauseMs || P.pauseMs;
    var activeGaps = [];
    for (k = 1; k < count; k++) {
      var g = events[k].t - events[k - 1].t;
      if (g <= pauseGap) activeGaps.push(g);
    }
    activeGaps.sort(function (a, b) { return a - b; });
    var baseGap = activeGaps.length ? quantileSorted(activeGaps, 0.5) : 80;
    baseGap = clamp(baseGap, 45, 140);
    var spans = [], totalMs = 0, longestMs = 0;
    for (k = 1; k < count; k++) {
      var gap = events[k].t - events[k - 1].t;
      if (gap > pauseGap + baseGap * 0.5) {
        var ms = gap - baseGap;
        spans.push({ from: events[k - 1].t - startMs + baseGap * 0.5, to: events[k].t - startMs - baseGap * 0.5, ms: ms, afterMove: k });
        totalMs += ms; if (ms > longestMs) longestMs = ms;
      }
    }
    var normMoves = events.map(function (m) { return { t: Math.round(m.t - startMs), amp: Math.round(m.amp * 100) / 100 }; });
    out.count = count;
    out.moves = normMoves;
    out.startMs = startMs; out.endMs = endMs; out.durationMs = durationMs;
    out.avgTps = avgTps; out.maxTps = maxTps; out.maxAt = maxAt;
    out.pauses = { totalMs: totalMs, longestMs: longestMs, count: spans.length, spans: spans };
    out.bursts = bursts.map(function (bb) { return { from: frames[bb.a].t - startMs, to: frames[bb.b].t - startMs }; });
    out.curve = buildCurve(normMoves, durationMs, opts.curveStepMs || 100);
    return out;
  }

  /**
   * Recompute the solve statistics (count / TPS / pauses / curve) from an absolute event list.
   * Used after the offline recognition folds an over-split motion burst back into one turn.
   * events: [{t: absolute ms, amp}], opts: {startMs, endMs, sensitivity, pauseMs, curveStepMs}
   */
  function summarizeEvents(events, opts) {
    opts = opts || {};
    var P = SENSITIVITY[opts.sensitivity] || SENSITIVITY.normal;
    var count = events ? events.length : 0;
    if (!count) return null;
    var startMs = opts.startMs != null ? Math.max(0, opts.startMs) : events[0].t;
    var endMs = opts.endMs != null ? opts.endMs : events[count - 1].t;
    if (endMs <= startMs) endMs = startMs + 1;
    var durationMs = endMs - startMs;
    var i, k;
    var maxTps = 0, maxAt = 0, bi = 0;
    for (i = 0; i < count; i++) {
      if (bi < i) bi = i;
      while (bi + 1 < count && events[bi + 1].t - events[i].t < 1000) bi++;
      var cnt = bi - i + 1;
      if (cnt > maxTps) { maxTps = cnt; maxAt = events[i].t - startMs; }
    }
    var avgTps = count / (durationMs / 1000);
    var pauseGap = opts.pauseMs || P.pauseMs;
    var activeGaps = [];
    for (k = 1; k < count; k++) {
      var g = events[k].t - events[k - 1].t;
      if (g <= pauseGap) activeGaps.push(g);
    }
    activeGaps.sort(function (a, b) { return a - b; });
    var baseGap = activeGaps.length ? quantileSorted(activeGaps, 0.5) : 80;
    baseGap = clamp(baseGap, 45, 140);
    var spans = [], totalMs = 0, longestMs = 0;
    for (k = 1; k < count; k++) {
      var gap = events[k].t - events[k - 1].t;
      if (gap > pauseGap + baseGap * 0.5) {
        var ms = gap - baseGap;
        spans.push({ from: events[k - 1].t - startMs + baseGap * 0.5, to: events[k].t - startMs - baseGap * 0.5, ms: ms, afterMove: k });
        totalMs += ms; if (ms > longestMs) longestMs = ms;
      }
    }
    var normMoves = events.map(function (m) { return { t: Math.round(m.t - startMs), amp: Math.round((m.amp || 0) * 100) / 100 }; });
    return {
      count: count, moves: normMoves, startMs: startMs, endMs: endMs, durationMs: durationMs,
      avgTps: avgTps, maxTps: maxTps, maxAt: maxAt,
      pauses: { totalMs: totalMs, longestMs: longestMs, count: spans.length, spans: spans },
      curve: buildCurve(normMoves, durationMs, opts.curveStepMs || 100)
    };
  }

  /* ------------------------------------------------------------------ *
   *  v3: colour-based move recognition (offline, on recorded frames)
   *  Frames: [{t, w, h, rgb: Uint8Array(w*h*3)}]
   *  For each motion window we compare the colour-cluster layout at the
   *  start and end of the window: a face turn rotates that face's colour
   *  cluster around the face centre (signed angle = CW / CCW), a whole
   *  cube rotation translates every cluster together.
   *  Every window is recognised three times with different sub-window
   *  sampling + colour tolerance and the majority vote is kept.
   * ------------------------------------------------------------------ */

  var COLOR_REFS = [
    [235, 238, 236], // 0 U 白
    [196, 32, 44],   // 1 R 红
    [28, 150, 82],   // 2 F 绿
    [242, 208, 48],  // 3 D 黄
    [240, 124, 34],  // 4 L 橙
    [36, 92, 198]    // 5 B 蓝
  ];
  var COLOR_FACE = ['U', 'R', 'F', 'D', 'L', 'B'];

  function classifyPixel(r, g, b, tol) {
    var max = Math.max(r, g, b), min = Math.min(r, g, b);
    if (max < 50) return -1;
    var sat = max - min;
    if (sat < 58 && min > 108) return 0; // white / light grey sticker
    if (sat < 40) return -1;
    var best = -1, bd = 1e9;
    for (var i = 1; i < 6; i++) {
      var ref = COLOR_REFS[i];
      var dr = r - ref[0], dg = g - ref[1], db = b - ref[2];
      var d = dr * dr + dg * dg + db * db;
      if (d < bd) { bd = d; best = i; }
    }
    if (bd > tol * tol) return -1;
    return best;
  }

  function labelMap(frame, tol) {
    var n = frame.w * frame.h, rgb = frame.rgb;
    var out = new Int8Array(n);
    for (var i = 0, p = 0; i < n; i++, p += 3) out[i] = classifyPixel(rgb[p], rgb[p + 1], rgb[p + 2], tol);
    return out;
  }

  function clusterStats(map, w, h) {
    var stats = [];
    for (var c = 0; c < 6; c++) stats.push({ n: 0, sx: 0, sy: 0, sumCos: 0, sumSin: 0, pts: [] });
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var c2 = map[y * w + x];
        if (c2 < 0) continue;
        var st = stats[c2];
        st.n++; st.sx += x; st.sy += y;
        st.pts.push(x, y);
      }
    }
    for (c = 0; c < 6; c++) {
      var q = stats[c];
      if (!q.n) continue;
      q.cx = q.sx / q.n; q.cy = q.sy / q.n;
      var sc = 0, ss = 0;
      for (var k = 0; k < q.pts.length; k += 2) {
        var a = Math.atan2(q.pts[k + 1] - q.cy, q.pts[k] - q.cx);
        sc += Math.cos(a); ss += Math.sin(a);
      }
      q.meanAng = Math.atan2(ss, sc);
      q.amp = Math.sqrt(sc * sc + ss * ss) / q.n; // 0..1 concentration (uniform ring ~ 0)
      q.shiftX = 0; q.shiftY = 0;
    }
    return stats;
  }

  function wrapAngle(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }

  // ---- cube outline / face quad estimation from the sticker colour mask ----

  function largestComponent(map, w, h) {
    var n = w * h, seen = new Uint8Array(n), best = null, bestN = 0;
    var stack = new Int32Array(n);
    for (var i = 0; i < n; i++) {
      if (seen[i] || map[i] < 0) continue;
      var sp = 0; stack[sp++] = i; seen[i] = 1;
      var comp = [];
      while (sp) {
        var p = stack[--sp]; comp.push(p);
        var x = p % w, y = (p / w) | 0;
        if (x > 0 && !seen[p - 1] && map[p - 1] >= 0) { seen[p - 1] = 1; stack[sp++] = p - 1; }
        if (x < w - 1 && !seen[p + 1] && map[p + 1] >= 0) { seen[p + 1] = 1; stack[sp++] = p + 1; }
        if (y > 0 && !seen[p - w] && map[p - w] >= 0) { seen[p - w] = 1; stack[sp++] = p - w; }
        if (y < h - 1 && !seen[p + w] && map[p + w] >= 0) { seen[p + w] = 1; stack[sp++] = p + w; }
      }
      if (comp.length > bestN) { bestN = comp.length; best = comp; }
    }
    return { pixels: best || [], n: bestN };
  }

  function convexHull(pts) {
    // pts: flat [x0,y0,x1,y1...]
    var arr = [];
    for (var i = 0; i < pts.length; i += 2) arr.push([pts[i], pts[i + 1]]);
    arr.sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    function cross(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }
    var lower = [];
    for (i = 0; i < arr.length; i++) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], arr[i]) <= 0) lower.pop();
      lower.push(arr[i]);
    }
    var upper = [];
    for (i = arr.length - 1; i >= 0; i--) {
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], arr[i]) <= 0) upper.pop();
      upper.push(arr[i]);
    }
    upper.pop(); lower.pop();
    return lower.concat(upper);
  }

  var QDBG = {};
  function findCubeQuads(map, w, h) {
    var i;
    // sticker cells are separated by dark seams, so bridge small gaps with a dilation
    // before taking the largest connected component, then use only real sticker pixels for the hull
    var R = Math.max(2, Math.round(Math.min(w, h) * 0.032));
    var dil = new Int8Array(w * h).fill(-1);
    for (var yi = 0; yi < h; yi++) {
      for (var xi = 0; xi < w; xi++) {
        var idx = yi * w + xi;
        if (map[idx] < 0) continue;
        var y0 = Math.max(0, yi - R), y1 = Math.min(h - 1, yi + R);
        var x0 = Math.max(0, xi - R), x1 = Math.min(w - 1, xi + R);
        for (var yy = y0; yy <= y1; yy++) {
          for (var xx = x0; xx <= x1; xx++) dil[yy * w + xx] = 0;
        }
      }
    }
    var comp = largestComponent(dil, w, h);
    QDBG.comp = comp.n; QDBG.hull = 0; QDBG.pts = 0;
    if (comp.n < w * h * 0.03) { QDBG.why = 'comp' ; return null; }
    var pts2 = [];
    for (var ci = 0; ci < comp.pixels.length; ci++) {
      var cp = comp.pixels[ci];
      if (map[cp] < 0) continue;
      pts2.push(cp % w, (cp / w) | 0);
    }
    if (pts2.length < 24) return null;
    var cellGuess = Math.max(6, Math.min(w, h) * 0.16);
    QDBG.pts = pts2.length / 2;
    var hull = convexHull(pts2);
    QDBG.pts = pts2.length / 2;
    QDBG.hull = hull.length;
    if (hull.length < 6) { QDBG.why = 'hull'; return null; }
    // simplify hull to 6 corner candidates: merge close staircase points, then drop vertices
    // whose removal loses the least triangle area
    var verts = [], hidx = [];
    for (var hi0 = 0; hi0 < hull.length; hi0++) { verts.push([hull[hi0][0], hull[hi0][1]]); hidx.push(hi0); }
    var mergeD = Math.max(1.2, Math.min(w, h) * 0.012);
    var merged = true;
    while (merged && verts.length > 6) {
      merged = false;
      for (var mi = 0; mi < verts.length; mi++) {
        var ni = (mi + 1) % verts.length;
        var a1 = verts[mi], b1 = verts[ni];
        var ddx = b1[0] - a1[0], ddy = b1[1] - a1[1];
        if (ddx * ddx + ddy * ddy < mergeD * mergeD) {
          verts[mi] = [(a1[0] + b1[0]) / 2, (a1[1] + b1[1]) / 2];
          verts.splice(ni, 1); hidx.splice(ni, 1);
          merged = true;
          break;
        }
      }
    }
    while (verts.length > 6) {
      var m0 = verts.length, dropI = 0, minArea = Infinity;
      for (var i0 = 0; i0 < m0; i0++) {
        var pa = verts[(i0 - 1 + m0) % m0], pb = verts[i0], pc = verts[(i0 + 1) % m0];
        var tri = Math.abs((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]));
        if (tri < minArea) { minArea = tri; dropI = i0; }
      }
      verts.splice(dropI, 1); hidx.splice(dropI, 1);
    }
    QDBG.rough = verts.map(function (v) { return [Math.round(v[0] * 10) / 10, Math.round(v[1] * 10) / 10]; });
    QDBG.hidx = hidx.slice();
    // refine the 6 rough corners: least-squares fit each hull edge and intersect neighbouring
    // edges, which recovers sub-pixel corner positions from the staircase boundary
    (function refineCorners() {
      var HL = hull.length;
      function fitLine(P) {
        if (P.length < 2) return null;
        var n = P.length, mx = 0, my = 0, k;
        for (k = 0; k < n; k++) { mx += P[k][0]; my += P[k][1]; }
        mx /= n; my /= n;
        var sxx = 0, sxy = 0, syy = 0;
        for (k = 0; k < n; k++) {
          var dx = P[k][0] - mx, dy = P[k][1] - my;
          sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        if (sxx + syy < 1e-6) return null;
        var th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
        return { x: mx, y: my, dx: Math.cos(th), dy: Math.sin(th) };
      }
      function inter(L1, L2) {
        var den = L1.dx * L2.dy - L1.dy * L2.dx;
        if (Math.abs(den) < 1e-6) return null;
        var t = ((L2.x - L1.x) * L2.dy - (L2.y - L1.y) * L2.dx) / den;
        return [L1.x + t * L1.dx, L1.y + t * L1.dy];
      }
      // collect hull points for each rough edge by distance to the edge segment (robust even
      // when a rough corner is a few pixels off and the index ranges would overlap neighbours)
      var lines = [];
      for (var e = 0; e < 6; e++) {
        var vA = verts[e], vB = verts[(e + 1) % 6];
        var ex = vB[0] - vA[0], ey = vB[1] - vA[1];
        var el2 = ex * ex + ey * ey || 1;
        var P = [], Pwide = [];
        for (var hj = 0; hj < HL; hj++) {
          var hp = hull[hj];
          var tt = ((hp[0] - vA[0]) * ex + (hp[1] - vA[1]) * ey) / el2;
          if (tt < -0.06 || tt > 1.06) continue;
          var qx = vA[0] + tt * ex, qy = vA[1] + tt * ey;
          var dist = Math.sqrt((hp[0] - qx) * (hp[0] - qx) + (hp[1] - qy) * (hp[1] - qy));
          if (dist <= 3.0) P.push(hp);
          else if (dist <= 4.5) Pwide.push(hp);
        }
        if (P.length < 3) P = P.concat(Pwide);
        lines.push(P.length >= 3 ? fitLine(P) : null);
      }
      var refined = [];
      QDBG.rlines = lines.map(function (L) { return L ? [Math.round(L.x * 10) / 10, Math.round(L.y * 10) / 10, Math.round(L.dx * 100) / 100, Math.round(L.dy * 100) / 100] : null; });
      for (var c = 0; c < 6; c++) {
        var L1 = lines[(c + 5) % 6], L2 = lines[c];
        var pt = (L1 && L2) ? inter(L1, L2) : null;
        if (pt && Math.abs(pt[0] - verts[c][0]) < cellGuess && Math.abs(pt[1] - verts[c][1]) < cellGuess) refined.push(pt);
        else refined.push(verts[c]);
      }
      verts = refined;
    })();
    // reject degenerate hexagons (nearly-collinear "corners")
    for (i = 0; i < verts.length; i++) {
      var qa = verts[(i - 1 + verts.length) % verts.length], qb = verts[i], qc = verts[(i + 1) % verts.length];
      var ux = qb[0] - qa[0], uy = qb[1] - qa[1], vx = qc[0] - qb[0], vy = qc[1] - qb[1];
      var lu = Math.sqrt(ux * ux + uy * uy) || 1, lv = Math.sqrt(vx * vx + vy * vy) || 1;
      if (Math.abs(ux * vy - uy * vx) / (lu * lv) < 0.25) { QDBG.why = 'degen'; QDBG.verts = verts; return null; }
    }
    // ensure consistent orientation in image coordinates
    var area2 = 0;
    for (i = 0; i < 6; i++) {
      var p = verts[i], q = verts[(i + 1) % 6];
      area2 += p[0] * q[1] - q[0] * p[1];
    }
    if (area2 < 0) verts.reverse();
    function lineInter(p1, p2, p3, p4) {
      var d = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0]);
      if (Math.abs(d) < 1e-9) return null;
      var a = p1[0] * p2[1] - p1[1] * p2[0], b = p3[0] * p4[1] - p3[1] * p4[0];
      return [(a * (p3[0] - p4[0]) - (p1[0] - p2[0]) * b) / d, (a * (p3[1] - p4[1]) - (p1[1] - p2[1]) * b) / d];
    }
    // Interior vertex O: search near the hexagon centroid for the point + partition parity
    // whose three quads best line up with the 3x3 sticker grid (each cell centre uniform).
    var c0x = 0, c0y = 0;
    for (i = 0; i < 6; i++) { c0x += verts[i][0]; c0y += verts[i][1]; }
    c0x /= 6; c0y /= 6;
    function makeQuads2(off, Ox, Oy) {
      var qs = [];
      for (var kk = 0; kk < 3; kk++) {
        var v0 = verts[(2 * kk + off) % 6], v1 = verts[(2 * kk + 1 + off) % 6], v2 = verts[(2 * kk + 2 + off) % 6];
        var ax = v0[0] - Ox, ay = v0[1] - Oy, bx = v2[0] - Ox, by = v2[1] - Oy;
        qs.push({ ox: Ox, oy: Oy, ax: ax, ay: ay, bx: bx, by: by, cxp: v1[0], cyp: v1[1], a: (2 * kk + off) % 6, b: (2 * kk + 2 + off) % 6, det: ax * by - ay * bx });
      }
      return qs;
    }
    var cellDU = [-0.04, 0, 0.04, 0, 0];
    var cellDV = [0, -0.04, 0, 0.04, 0];
    function gridScore(qs) {
      var sc = 0;
      for (var kk = 0; kk < 3; kk++) {
        var Q = qs[kk];
        for (var r = 0; r < 3; r++) {
          for (var c = 0; c < 3; c++) {
            var bu = (c + 0.5) / 3, bv = (r + 0.5) / 3;
            var votes = [0, 0, 0, 0, 0, 0], tot = 0;
            for (var si = 0; si < 5; si++) {
              var cp = quadPoint(Q, bu + cellDU[si], bv + cellDV[si]);
              var x = Math.round(cp[0]), y = Math.round(cp[1]);
              if (x < 0 || y < 0 || x >= w || y >= h) continue;
              tot++;
              var lab = map[y * w + x];
              if (lab >= 0) votes[lab]++;
            }
            if (!tot) continue;
            var mx = 0;
            for (var c2 = 0; c2 < 6; c2++) if (votes[c2] > mx) mx = votes[c2];
            sc += mx / 5;
          }
        }
      }
      return sc;
    }
    var bestSc = -1, bestOff = 0, bestO = [c0x, c0y], bestQs = null;
    // perspective pushes the real centre vertex somewhat beyond the affine estimate, but only
    // by a fraction of a sticker cell - keep the search tight so a wrong face pairing cannot
    // "overfit" by sliding O far away
    var edgeSum = 0;
    for (i = 0; i < 6; i++) {
      var eA = verts[i], eB = verts[(i + 1) % 6];
      edgeSum += Math.sqrt((eA[0] - eB[0]) * (eA[0] - eB[0]) + (eA[1] - eB[1]) * (eA[1] - eB[1]));
    }
    var cellSize = edgeSum / 6 / 3;
    var OSR = Math.max(4, Math.round(cellSize * 0.95));
    QDBG.offScores = {};
    for (var off = 0; off < 2; off++) {
      // affine-consistent O for this parity (perspective shifts the real O a bit further out,
      // so search a wide neighbourhood coarse-to-fine with the grid consistency score)
      var Ox = 0, Oy = 0;
      for (var kk = 0; kk < 3; kk++) {
        var a = verts[(2 * kk + off) % 6], m = verts[(2 * kk + 1 + off) % 6], b = verts[(2 * kk + 2 + off) % 6];
        Ox += a[0] + b[0] - m[0]; Oy += a[1] + b[1] - m[1];
      }
      Ox /= 3; Oy /= 3;
      var cBest = -1, cBx = 0, cBy = 0;
      for (var dy = -OSR; dy <= OSR; dy += 2) {
        for (var dx = -OSR; dx <= OSR; dx += 2) {
          if (dx * dx + dy * dy > OSR * OSR) continue;
          var sc3 = gridScore(makeQuads2(off, Ox + dx, Oy + dy));
          if (sc3 > cBest) { cBest = sc3; cBx = dx; cBy = dy; }
        }
      }
      QDBG.offScores[off] = { coarse: cBest, dx: cBx, dy: cBy, Ox: Ox, Oy: Oy };
      for (var fy = cBy - 2; fy <= cBy + 2; fy++) {
        for (var fx = cBx - 2; fx <= cBx + 2; fx++) {
          if (fx * fx + fy * fy > OSR * OSR) continue;
          var qs3 = makeQuads2(off, Ox + fx, Oy + fy);
          var sc4 = gridScore(qs3);
          if (sc4 > bestSc) { bestSc = sc4; bestOff = off; bestO = [Ox + fx, Oy + fy]; bestQs = qs3; }
        }
      }
    }
    QDBG.best = { sc: bestSc, off: bestOff, O: bestO };
    var ordered = [];
    for (i = 0; i < 6; i++) ordered.push(verts[(i + bestOff) % 6]);
    // rotate by 2 until the top face (middle vertex has the smallest y) is quad 0
    for (var rot = 0; rot < 2; rot++) {
      if (ordered[1][1] <= ordered[3][1] && ordered[1][1] <= ordered[5][1]) break;
      ordered.push(ordered.shift()); ordered.push(ordered.shift());
    }
    verts = ordered;
    var ox = bestO[0], oy = bestO[1];
    var quads = [];
    for (var k = 0; k < 3; k++) {
      var v0 = verts[k * 2], v1 = verts[k * 2 + 1], v2 = verts[(k * 2 + 2) % 6];
      var ax = v0[0] - ox, ay = v0[1] - oy, bx = v2[0] - ox, by = v2[1] - oy;
      quads.push({
        ox: ox, oy: oy, ax: ax, ay: ay, bx: bx, by: by, cxp: v1[0], cyp: v1[1],
        a: k * 2, b: (k * 2 + 2) % 6,
        det: ax * by - ay * bx
      });
    }
    // quads[i].a is the hull vertex at its u axis, quads[i].b at its v axis
    return { O: [ox, oy], verts: verts, quads: quads };
  }

  // projective point on quad (O, O+a, far, O+b) in (u, v) in [0,1]^2 (homography keeps
  // sticker cells aligned even under the strong perspective of a close camera)
  function quadPoint(quad, u, v) {
    var x0 = quad.ox, y0 = quad.oy, x1 = quad.ox + quad.ax, y1 = quad.oy + quad.ay;
    var x2 = quad.cxp, y2 = quad.cyp, x3 = quad.ox + quad.bx, y3 = quad.oy + quad.by;
    var dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
    var dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
    var den = dx1 * dy2 - dx2 * dy1;
    if (Math.abs(den) < 1e-9) {
      var w00 = (1 - u) * (1 - v), w10 = u * (1 - v), w11 = u * v, w01 = (1 - u) * v;
      return [w00 * x0 + w10 * x1 + w11 * x2 + w01 * x3, w00 * y0 + w10 * y1 + w11 * y2 + w01 * y3];
    }
    var g = (dx3 * dy2 - dx2 * dy3) / den;
    var h = (dx1 * dy3 - dx3 * dy1) / den;
    var a = x1 - x0 + g * x1, b = x3 - x0 + h * x3;
    var d = y1 - y0 + g * y1, e = y3 - y0 + h * y3;
    var w = g * u + h * v + 1;
    return [(a * u + b * v + x0) / w, (d * u + e * v + y0) / w];
  }
  var GRID = 11;
  function sampleQuad(map, w, h, quad) {
    var out = new Int8Array(GRID * GRID);
    for (var j = 0; j < GRID; j++) {
      for (var i = 0; i < GRID; i++) {
        var p = quadPoint(quad, (i + 0.5) / GRID, (j + 0.5) / GRID);
        var x = Math.round(p[0]), y = Math.round(p[1]);
        if (x < 0 || y < 0 || x >= w || y >= h) { out[j * GRID + i] = -1; continue; }
        out[j * GRID + i] = map[y * w + x];
      }
    }
    return out;
  }
  function gridAt(grid, u, v) {
    if (u < 0 || u >= 1 || v < 0 || v >= 1) return -1;
    var i = Math.floor(u * GRID), j = Math.floor(v * GRID);
    if (i < 0) i = 0; if (i >= GRID) i = GRID - 1;
    if (j < 0) j = 0; if (j >= GRID) j = GRID - 1;
    return grid[j * GRID + i];
  }
  // content match: does rotating gridS visually clockwise by phiDeg reproduce gridE ?
  function matchRotated(gridS, gridE, det, phiDeg) {
    var phi = phiDeg * Math.PI / 180 * (det > 0 ? 1 : -1);
    var cs = Math.cos(-phi), sn = Math.sin(-phi); // sample source = inverse rotation
    var match = 0, total = 0;
    for (var j = 0; j < GRID; j++) {
      for (var i = 0; i < GRID; i++) {
        var e = gridE[j * GRID + i];
        if (e < 0) continue;
        var du = (i + 0.5) / GRID - 0.5, dv = (j + 0.5) / GRID - 0.5;
        var su = 0.5 + du * cs - dv * sn, sv = 0.5 + du * sn + dv * cs;
        var s = gridAt(gridS, su, sv);
        if (s < 0) continue;
        total++;
        if (s === e) match++;
      }
    }
    return total ? match / total : 0;
  }
  function stripColors(map, w, h, quad, edge) {
    // edge 'v0': along O->a (v = 0.06, u from 0.12..0.88); 'u0': along O->b (u = 0.06, v from 0.12..0.88)
    var out = [];
    for (var k = 0; k < 10; k++) {
      var t = 0.12 + 0.76 * k / 9;
      var sp = quadPoint(quad, edge === 'v0' ? t : 0.06, edge === 'v0' ? 0.06 : t);
      var x = Math.round(sp[0]), y = Math.round(sp[1]);
      out.push((x >= 0 && y >= 0 && x < w && y < h) ? map[y * w + x] : -1);
    }
    return out;
  }
  function stripMatch(a, b, reverse) {
    var m = 0, tot = 0;
    for (var i = 0; i < a.length; i++) {
      var j = reverse ? a.length - 1 - i : i;
      if (a[i] < 0 || b[j] < 0) continue;
      tot++;
      if (a[i] === b[j]) m++;
    }
    return tot >= 4 ? m / tot : -1;
  }
  // which strip of quad j is adjacent to quad i ?
  function stripOfNeighbor(quads, i, j) {
    // shared ray: quad i's a == quad j's b  → strip of j along O->b_j = 'u0'
    //              quad i's b == quad j's a  → strip of j along O->a_j = 'v0'
    if (quads[i].a === quads[j].b) return 'u0';
    if (quads[i].b === quads[j].a) return 'v0';
    return null;
  }
  var STRIP_SIGN = 1; // calibrated: transfer B→A corresponds to visual +90 when 1

  // One recognition pass on frames i0..i1 (inclusive).
  // The pixels whose sticker colour changed between the start and the end of the move window form
  // the "changed region".  Turning a visible face changes a whole face-sized chunk which equals
  // that face's content rotated by 90° / 180° around its centre; turning a hidden face only
  // changes thin strips along the silhouette (no face-sized chunk).
  var LAST_PASS = {};
  var VIS_TOKENS = ['U', "U'", 'U2', 'R', "R'", 'R2', 'F', "F'", 'F2', 'D', "D'", 'D2', 'L', "L'", 'L2', 'B', "B'", 'B2',
    'M', "M'", 'M2', 'E', "E'", 'E2', 'S', "S'", 'S2',
    'x', "x'", 'x2', 'y', "y'", 'y2', 'z', "z'", 'z2'];
  var FACE_TOKENS = ['U', "U'", 'U2', 'R', "R'", 'R2', 'F', "F'", 'F2', 'D', "D'", 'D2', 'L', "L'", 'L2', 'B', "B'", 'B2'];
  // For each candidate token: where each of the 27 visible facelets (U,R,F positions, row-major)
  // comes from after the token; -1 when the source lies on a hidden face (D/L/B).
  var VIS_PERM = {
    "U": [6,3,0,7,4,1,8,5,2,-1,-1,-1,12,13,14,15,16,17,9,10,11,21,22,23,24,25,26],
    "U'": [2,5,8,1,4,7,0,3,6,18,19,20,12,13,14,15,16,17,-1,-1,-1,21,22,23,24,25,26],
    "U2": [8,7,6,5,4,3,2,1,0,-1,-1,-1,12,13,14,15,16,17,-1,-1,-1,21,22,23,24,25,26],
    "R": [0,1,20,3,4,23,6,7,26,15,12,9,16,13,10,17,14,11,18,19,-1,21,22,-1,24,25,-1],
    "R'": [0,1,-1,3,4,-1,6,7,-1,11,14,17,10,13,16,9,12,15,18,19,2,21,22,5,24,25,8],
    "R2": [0,1,-1,3,4,-1,6,7,-1,17,16,15,14,13,12,11,10,9,18,19,-1,21,22,-1,24,25,-1],
    "F": [0,1,2,3,4,5,-1,-1,-1,6,10,11,7,13,14,8,16,17,24,21,18,25,22,19,26,23,20],
    "F'": [0,1,2,3,4,5,9,12,15,-1,10,11,-1,13,14,-1,16,17,20,23,26,19,22,25,18,21,24],
    "F2": [0,1,2,3,4,5,-1,-1,-1,-1,10,11,-1,13,14,-1,16,17,26,25,24,23,22,21,20,19,18],
    "D": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,24,25,26,18,19,20,21,22,23,-1,-1,-1],
    "D'": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,-1,-1,-1,18,19,20,21,22,23,15,16,17],
    "D2": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,-1,-1,-1,18,19,20,21,22,23,-1,-1,-1],
    "L": [-1,1,2,-1,4,5,-1,7,8,9,10,11,12,13,14,15,16,17,0,19,20,3,22,23,6,25,26],
    "L'": [18,1,2,21,4,5,24,7,8,9,10,11,12,13,14,15,16,17,-1,19,20,-1,22,23,-1,25,26],
    "L2": [-1,1,2,-1,4,5,-1,7,8,9,10,11,12,13,14,15,16,17,-1,19,20,-1,22,23,-1,25,26],
    "B": [11,14,17,3,4,5,6,7,8,9,10,-1,12,13,-1,15,16,-1,18,19,20,21,22,23,24,25,26],
    "B'": [-1,-1,-1,3,4,5,6,7,8,9,10,0,12,13,1,15,16,2,18,19,20,21,22,23,24,25,26],
    "B2": [-1,-1,-1,3,4,5,6,7,8,9,10,-1,12,13,-1,15,16,-1,18,19,20,21,22,23,24,25,26],
    "x": [18,19,20,21,22,23,24,25,26,15,12,9,16,13,10,17,14,11,-1,-1,-1,-1,-1,-1,-1,-1,-1],
    "x'": [-1,-1,-1,-1,-1,-1,-1,-1,-1,11,14,17,10,13,16,9,12,15,0,1,2,3,4,5,6,7,8],
    "x2": [-1,-1,-1,-1,-1,-1,-1,-1,-1,17,16,15,14,13,12,11,10,9,-1,-1,-1,-1,-1,-1,-1,-1,-1],
    "y": [6,3,0,7,4,1,8,5,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,9,10,11,12,13,14,15,16,17],
    "y'": [2,5,8,1,4,7,0,3,6,18,19,20,21,22,23,24,25,26,-1,-1,-1,-1,-1,-1,-1,-1,-1],
    "y2": [8,7,6,5,4,3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
    "z": [-1,-1,-1,-1,-1,-1,-1,-1,-1,6,3,0,7,4,1,8,5,2,24,21,18,25,22,19,26,23,20],
    "z'": [11,14,17,10,13,16,9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,20,23,26,19,22,25,18,21,24],
    "z2": [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,26,25,24,23,22,21,20,19,18],
    "M": [0,-1,2,3,-1,5,6,-1,8,9,10,11,12,13,14,15,16,17,18,1,20,21,4,23,24,7,26],
    "M'": [0,19,2,3,22,5,6,25,8,9,10,11,12,13,14,15,16,17,18,-1,20,21,-1,23,24,-1,26],
    "M2": [0,-1,2,3,-1,5,6,-1,8,9,10,11,12,13,14,15,16,17,18,-1,20,21,-1,23,24,-1,26],
    "E": [0,1,2,3,4,5,6,7,8,9,10,11,21,22,23,15,16,17,18,19,20,-1,-1,-1,24,25,26],
    "E'": [0,1,2,3,4,5,6,7,8,9,10,11,-1,-1,-1,15,16,17,18,19,20,12,13,14,24,25,26],
    "E2": [0,1,2,3,4,5,6,7,8,9,10,11,-1,-1,-1,15,16,17,18,19,20,-1,-1,-1,24,25,26],
    "S": [0,1,2,-1,-1,-1,6,7,8,9,3,11,12,4,14,15,5,17,18,19,20,21,22,23,24,25,26],
    "S'": [0,1,2,10,13,16,6,7,8,9,-1,11,12,-1,14,15,-1,17,18,19,20,21,22,23,24,25,26],
    "S2": [0,1,2,-1,-1,-1,6,7,8,9,-1,11,12,-1,14,15,-1,17,18,19,20,21,22,23,24,25,26]
  };

  // Read the 3 visible faces (U top quad, R right quad, F left quad) as 27 facelet labels
  // in the standard cube facelet order. Cell orientations were calibrated against renders.
  function readView(map, w, h, qres, jit, tol) {
    var out = new Int8Array(27);
    var offs = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];
    function cell(Q, u, v) {
      var votes = [0, 0, 0, 0, 0, 0], tot = 0;
      for (var k = 0; k < 5; k++) {
        var p = quadPoint(Q, u + offs[k][0] * jit, v + offs[k][1] * jit);
        var x = Math.round(p[0]), y = Math.round(p[1]);
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        var l = map[y * w + x];
        if (l >= 0) { votes[l]++; tot++; }
      }
      if (!tot) return -1;
      var mx = 0, mi = -1;
      for (var c = 0; c < 6; c++) if (votes[c] > mx) { mx = votes[c]; mi = c; }
      return mx * 2 >= tot ? mi : -1;
    }
    for (var r = 0; r < 3; r++) {
      for (var c = 0; c < 3; c++) {
        out[r * 3 + c] = cell(qres.quads[0], (2 - c + 0.5) / 3, (2 - r + 0.5) / 3);          // U position
        out[9 + r * 3 + c] = cell(qres.quads[1], (c + 0.5) / 3, (r + 0.5) / 3);              // R position
        out[18 + r * 3 + c] = cell(qres.quads[2], (r + 0.5) / 3, (2 - c + 0.5) / 3);         // F position
      }
    }
    return out;
  }

  function scoreToken(tok, before, after) {
    var perm = VIS_PERM[tok], match = 0, known = 0, moved = 0, movedOk = 0;
    var unk = 0, unkChanged = 0;
    for (var i = 0; i < 27; i++) {
      var s = perm[i];
      if (s >= 0) {
        if (before[s] < 0 || after[i] < 0) continue;
        known++;
        var eq = before[s] === after[i];
        if (eq) match++;
        if (s !== i) { moved++; if (eq) movedOk++; }
      } else if (before[i] >= 0 && after[i] >= 0) {
        // hidden source: the cell should change (soft evidence only)
        unk++;
        if (before[i] !== after[i]) unkChanged++;
      }
    }
    var UWEIGHT = 0.45;
    var denom = known + UWEIGHT * unk;
    var score = denom ? (match + UWEIGHT * unkChanged) / denom : 0;
    var changed = 0;
    for (var j = 0; j < 27; j++) { if (before[j] >= 0 && after[j] >= 0 && before[j] !== after[j]) changed++; }
    return { token: tok, score: score, known: known, match: match, moved: moved, movedOk: movedOk, unk: unk, unkChanged: unkChanged, changed: changed };
  }

  /**
   * Recognise the move performed in one before/after frame pair.
   * Returns { token, kind, conf, best, second, grids } or token=null when uncertain.
   */
  function classifyPair(getMap, beforeIdx, afterIdx, w, h, quadsB, quadsA, opt) {
    opt = opt || {};
    var jit = opt.jit == null ? 0.04 : opt.jit;
    var tol = opt.tol == null ? 110 : opt.tol;
    var mapB = getMap(beforeIdx, tol), mapA = getMap(afterIdx, tol);
    var gB = readView(mapB, w, h, quadsB, jit);
    var gA = readView(mapA, w, h, quadsA, jit);
    var scored = [];
    for (var i = 0; i < VIS_TOKENS.length; i++) scored.push(scoreToken(VIS_TOKENS[i], gB, gA));
    scored.sort(function (a, b) { return b.score - a.score || b.known - a.known; });
    var best = scored[0], second = scored[1] || { score: 0 };
    var isRot = best.token[0] === 'x' || best.token[0] === 'y' || best.token[0] === 'z';
    var kind = isRot ? 'rot' : 'face';
    var minScore = opt.minScore == null ? 0.86 : opt.minScore;
    var minKnown = opt.minKnown == null ? 16 : opt.minKnown;
    var margin = best.score - second.score;
    var accept = best.score >= minScore && best.known >= minKnown && (margin >= 0.08 || best.score >= 0.97);
    return {
      token: accept ? best.token : null, kind: accept ? kind : 'none', conf: best.score,
      best: best, second: second, margin: margin, known: best.known,
      gridBefore: gB, gridAfter: gA
    };
  }

  // old single-pass entry kept for debug/compat: runs on the given [ia, ib) window
  function recognizePass(frames, i0, i1, opt) {
    opt = opt || {};
    var w = frames[0].w, h = frames[0].h;
    var mapA = labelMap(frames[i0], opt.tol || 110), mapB = labelMap(frames[Math.max(i0, i1 - 1)], opt.tol || 110);
    var qA = findCubeQuads(mapA, w, h), qB = findCubeQuads(mapB, w, h);
    if (!qA || !qB) return { token: null, kind: 'none', conf: 0 };
    var maps = { 0: mapA, 1: mapB };
    var r = classifyPair(function (idx, tol) { return maps[idx]; }, 0, 1, w, h, qA, qB, opt);
    LAST_PASS = r;
    return { token: r.token, kind: r.kind, conf: r.conf, best: r.best, second: r.second };
  }

  function frameGray(f, gw, gh) {
    var w = f.w, h = f.h, rgb = f.rgb, out = new Float32Array(gw * gh);
    for (var gy = 0; gy < gh; gy++) {
      var y0 = Math.floor(gy * h / gh), y1 = Math.max(y0 + 1, Math.floor((gy + 1) * h / gh));
      for (var gx = 0; gx < gw; gx++) {
        var x0 = Math.floor(gx * w / gw), x1 = Math.max(x0 + 1, Math.floor((gx + 1) * w / gw));
        var s = 0, n = 0;
        for (var y = y0; y < y1; y++) {
          for (var x = x0; x < x1; x++) {
            var p = (y * w + x) * 3;
            s += rgb[p] * 0.299 + rgb[p + 1] * 0.587 + rgb[p + 2] * 0.114; n++;
          }
        }
        out[gy * gw + gx] = n ? s / n : 0;
      }
    }
    return out;
  }

  /**
   * First phase of move recognition: build the motion-energy profile, find the static
   * "before/after" frames around each move window and cache label maps / quads.
   * The expensive per-move colour reading is done later via recognizeMoveAt() so the app
   * can spread it over several turns and show progress.
   */
  function prepareRecognition(frames, moves, durationMs, opts) {
    opts = opts || {};
    if (!frames || !frames.length || !moves || !moves.length) return null;
    var n = frames.length, w = frames[0].w, h = frames[0].h;
    var t0 = frames[0].t, t1 = frames[n - 1].t;
    var G = 24, thumbs = new Array(n), energy = new Float32Array(n);
    for (var i = 0; i < n; i++) thumbs[i] = frameGray(frames[i], G, G);
    var emax = 0.0001;
    for (i = 1; i < n; i++) {
      var d = 0, a = thumbs[i], b = thumbs[i - 1];
      for (var k = 0; k < G * G; k++) d += Math.abs(a[k] - b[k]);
      energy[i] = d / (G * G);
      if (energy[i] > emax) emax = energy[i];
    }
    energy[0] = energy.length > 1 ? energy[1] : 0;
    var sortedEnergy = Array.prototype.slice.call(energy, 1).sort(function (a, b) { return a - b; });
    var q20 = sortedEnergy[Math.floor(sortedEnergy.length * 0.2)] || 0;
    var q90 = sortedEnergy[Math.floor(sortedEnergy.length * 0.9)] || 0;
    var thr = Math.max(0.45, Math.min(q20 + 0.22 * (q90 - q20), q90 * 0.5));
    // quiet[j]: frame j is stable relative to its neighbours (motion before AND after it is low)
    var quiet = new Float32Array(n);
    for (i = 0; i < n; i++) quiet[i] = Math.max(energy[i], i + 1 < n ? energy[i + 1] : energy[i]);
    function idxAt(t) {
      if (t <= t0) return 0;
      if (t >= t1) return n - 1;
      var lo = 0, hi = n - 1;
      while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (frames[mid].t <= t) lo = mid; else hi = mid; }
      return lo;
    }
    var period = 380;
    if (moves.length > 1) {
      var gaps = [];
      for (i = 1; i < moves.length; i++) { var g = moves[i].t - moves[i - 1].t; if (g > 30 && g < 900) gaps.push(g); }
      if (gaps.length) { gaps.sort(function (a, b) { return a - b; }); period = gaps[Math.floor(gaps.length / 2)]; }
    }
    // the move time is a centroid; the true pause sits ~0.2-0.5 period before / after it
    period = Math.max(150, Math.min(700, period));
    var win = Math.max(90, Math.min(520, period * 1.0));
    var qRef = 0;
    {
      var qs = Array.prototype.slice.call(quiet, 1).sort(function (a, b) { return a - b; });
      qRef = Math.max(0.5, qs[Math.floor(qs.length * 0.9)] || 1);
    }
    // pick the quietest (most stable) frame in a window on one side of the move centroid,
    // preferring frames closer to the centroid so we land in the pause right next to the move
    function findQuiet(tCenter, dir) {
      var target = tCenter + dir * Math.min(win * 0.45, 140);
      var ta = dir < 0 ? tCenter - win : tCenter + 8;
      var tb = dir < 0 ? tCenter - 8 : tCenter + win;
      var j0 = idxAt(ta), j1 = idxAt(tb);
      if (j1 < j0) { j1 = j0; }
      var best = -1, bestCost = Infinity;
      for (var j = j0; j <= j1; j++) {
        if (j < 0 || j >= n) continue;
        var cost = quiet[j] + 0.010 * Math.abs(frames[j].t - target);
        if (cost < bestCost) { bestCost = cost; best = j; }
      }
      if (best < 0) best = clamp(idxAt(tCenter + dir * 20), 0, n - 1);
      return best;
    }
    function findStaticBack(t) { return findQuiet(t, -1); }
    function findStaticFwd(t) { return findQuiet(t, 1); }
    var isStatic = new Uint8Array(n);
    for (i = 0; i < n; i++) isStatic[i] = quiet[i] <= Math.max(thr, qRef * 0.5) ? 1 : 0;
    var ctx = {
      frames: frames, moves: moves, n: n, w: w, h: h, thr: thr, emax: emax,
      isStatic: isStatic, idxAt: idxAt, mapCache: {}, quadCache: {},
      passDefs: [
        { jit: 0.035, tol: 105 },
        { jit: 0.060, tol: 115 },
        { jit: 0.020, tol: 100 }
      ]
    };
    ctx.getMap = function (fi, tol) {
      var key = fi + ':' + tol;
      if (!ctx.mapCache[key]) {
        var f = frames[fi], map = new Int8Array(f.w * f.h), rgb = f.rgb;
        for (var q = 0, p3 = 0; q < map.length; q++, p3 += 3) map[q] = classifyPixel(rgb[p3], rgb[p3 + 1], rgb[p3 + 2], tol);
        ctx.mapCache[key] = map;
      }
      return ctx.mapCache[key];
    };
    ctx.getQuads = function (fi, tol) {
      var key = fi + ':' + tol;
      if (!(key in ctx.quadCache)) ctx.quadCache[key] = findCubeQuads(ctx.getMap(fi, tol), w, h);
      return ctx.quadCache[key];
    };
    ctx.quadsNear = function (fi, dir) {
      var q = ctx.getQuads(fi, 110);
      if (q) return { q: q, fi: fi };
      for (var step = 1; step <= 5; step++) {
        var fj = fi + dir * step;
        if (fj < 0 || fj >= n) break;
        q = ctx.getQuads(fj, 110);
        if (q) return { q: q, fi: fj };
      }
      return null;
    };
    // ---- state-snapshot candidates: group frames whose decoded 3-face view is stable ----
    // (frame-difference energy alone fails on 2-frame pauses: both boundary frames are "loud",
    //  while mid-turn frames read as garbage views; a stable decoded view is the real signal.)
    ctx.views = {};
    ctx.getView = function (fi) {
      if (fi in ctx.views) return ctx.views[fi];
      var r = null;
      var q = ctx.getQuads(fi, 110);
      if (q) {
        var map = ctx.getMap(fi, 110);
        var v = readViewRobust(map, w, h, q);
        var s = '', known = 0;
        for (var k = 0; k < 27; k++) {
          var l = v[k];
          s += l < 0 ? '?' : COLOR_FACE[l];
          if (l >= 0) known++;
        }
        if (known >= 22) r = { fi: fi, q: q, s: s, known: known };
      }
      ctx.views[fi] = r;
      return r;
    };
    function viewSame(a, b) {
      for (var k = 0; k < 27; k++) if (a.charAt(k) !== b.charAt(k)) return false;
      return true;
    }
    // Group every frame with a readable 3-face view into runs of identical views (state snapshots).
    // Computed once over the whole recording so that a snapshot is never cut in half at a window
    // edge (the same state often spans the pause and a couple of duplicated frames around it).
    function allStateGroups() {
      if (ctx._groups) return ctx._groups;
      var list = [];
      for (var j = 0; j < n; j++) {
        var v = ctx.getView(j);
        if (v) list.push(v);
      }
      var groups = [];
      for (var a = 0; a < list.length; a++) {
        var cur = groups.length ? groups[groups.length - 1] : null;
        if (cur && list[a].fi - cur.end <= 5 && viewSame(cur.s, list[a].s)) {
          cur.fis.push(list[a].fi);
          cur.end = list[a].fi;
        } else {
          groups.push({ start: list[a].fi, end: list[a].fi, fis: [list[a].fi], s: list[a].s });
        }
      }
      for (a = 0; a < groups.length; a++) {
        var g = groups[a];
        // pick a frame that is pixel-identical to a neighbour (true static state),
        // tie-break towards the middle of the group
        var mid = g.fis.length >> 1, bi = 0, bq = Infinity, pure = 0;
        for (var m = 0; m < g.fis.length; m++) {
          var fj = g.fis[m];
          var st = Math.min(energy[fj], fj + 1 < n ? energy[fj + 1] : energy[fj]);
          if (m > 0 && energy[fj] < 0.2) pure++;
          var q2 = st + 1e-4 * Math.abs(m - mid);
          if (q2 < bq) { bq = q2; bi = m; }
        }
        g.pick = g.fis[bi];
        g.t = frames[g.pick].t;
        g.t0 = frames[g.start].t;
        g.t1 = frames[g.end].t;
        g.size = g.fis.length;
        g.pure = pure;
        g.clean = g.s.indexOf('?') < 0;
        g.q = ctx.getQuads(g.pick, 110);
      }
      ctx._groups = groups;
      return groups;
    }
    function stateGroups(lo, hi) {
      var all = allStateGroups(), out = [];
      for (var a = 0; a < all.length; a++) {
        if (all[a].t1 > lo && all[a].t0 < hi) out.push(all[a]);
      }
      return out;
    }
    function candidateGroups(lo, hi, center) {
      var gs = stateGroups(lo, hi);
      var good = [];
      for (var a = 0; a < gs.length; a++) if (gs[a].size >= 2 && gs[a].clean) good.push(gs[a]);
      if (!good.length) for (a = 0; a < gs.length; a++) if (gs[a].size >= 2) good.push(gs[a]);
      if (!good.length) good = gs;
      good.sort(function (a, b) { return Math.abs(a.t - center) - Math.abs(b.t - center); });
      return good.slice(0, 4);
    }
    function pairEval(gb, ga) {
      var r = classifyPair(ctx.getMap, gb.pick, ga.pick, w, h, gb.q, ga.q, ctx.passDefs[0]);
      var q = 0;
      if (r && r.best) {
        q = r.best.score + 0.8 * Math.max(0, Math.min(0.35, r.margin));
        if (r.best.changed < 5 || r.best.changed > 26) q -= 0.2;
        q += 0.01 * Math.min(6, Math.min(gb.size, ga.size));
      }
      return { q: q, r: r };
    }
    ctx.windows = [];
    var reach = Math.max(win, Math.min(period * 1.0, 620));
    for (i = 0; i < moves.length; i++) {
      var center = moves[i].t;
      var prevC = i > 0 ? moves[i - 1].t : center - reach;
      var nextC = i + 1 < moves.length ? moves[i + 1].t : center + reach;
      var loB = Math.max(center - reach, prevC - 20);
      var hiA = Math.min(center + reach, nextC + 20);
      var gB = candidateGroups(loB, center - 4, center);
      var gA = candidateGroups(center + 4, hiA, center);
      if (!gB.length || !gA.length) {
        // the tight window can fall entirely inside the motion of a neighbouring turn; widen it
        // so a readable snapshot on each side is still found (over-split events resolve to the
        // same pair as the real turn and are merged later)
        if (!gB.length) gB = candidateGroups(Math.max(center - reach * 2.2, prevC - reach * 0.8), center + reach * 0.4, center);
        if (!gA.length) gA = candidateGroups(center - reach * 0.4, Math.min(center + reach * 2.2, nextC + reach * 0.8), center);
      }
      var pairs = [];
      for (var x = 0; x < gB.length; x++) {
        for (var y = 0; y < gA.length; y++) {
          var gb = gB[x], ga = gA[y];
          if (ga.t - gb.t < 8) continue;
          var ev = pairEval(gb, ga);
          pairs.push({ before: gb.pick, after: ga.pick, q: ev.q, token: ev.r.token, score: ev.r.best ? ev.r.best.score : 0 });
        }
      }
      pairs.sort(function (a, b) { return b.q - a.q; });
      var first = pairs.length ? pairs[0] : null;
      ctx.windows.push({
        before: first ? first.before : findStaticBack(center),
        after: first ? first.after : findStaticFwd(center),
        pairs: pairs
      });
    }
    return ctx;
  }

  /**
   * Second phase: recognise one move (ctx.windows[i]) by reading the 3 visible faces on the
   * static before/after frames three times with slightly different sampling and majority-voting.
   */
  function recognizeMoveAt(ctx, i, debug) {
    var w = ctx.w, h = ctx.h;
    var win = ctx.windows[i];
    if (!win) return { token: null, conf: 0, kind: 'none', agree: 0, votes: [], before: 0, after: 0, changed: 0 };
    var pairs = (win.pairs && win.pairs.length) ? win.pairs : [{ before: win.before, after: win.after }];
    var chosen = null, chosenPair = null, pairCands = [];
    for (var pi = 0; pi < pairs.length; pi++) {
      var qb = ctx.quadsNear(pairs[pi].before, -1), qa = ctx.quadsNear(pairs[pi].after, 1);
      if (!qb || !qa) continue;
      var votes = [];
      for (var p = 0; p < ctx.passDefs.length; p++) {
        var r = classifyPair(ctx.getMap, qb.fi, qa.fi, w, h, qb.q, qa.q, ctx.passDefs[p]);
        votes.push({ token: r.token, kind: r.kind, conf: r.conf, best: r.best ? r.best.token : null, bestScore: r.best ? r.best.score : 0, second: r.second ? r.second.token : null, secondScore: r.second ? r.second.score : 0, margin: r.margin, changed: r.best ? r.best.changed : 0 });
      }
      var tally = {};
      for (p = 0; p < votes.length; p++) {
        var tk = votes[p].token || '?';
        if (!tally[tk]) tally[tk] = { n: 0, sum: 0, kind: votes[p].kind };
        tally[tk].n++; tally[tk].sum += votes[p].bestScore || 0;
      }
      var bestTok = '?', bestN = 0, bestSum = 0, bestKind = 'none';
      Object.keys(tally).forEach(function (key) {
        if (key === '?') return;
        var tv = tally[key];
        if (tv.n > bestN || (tv.n === bestN && tv.sum > bestSum)) { bestTok = key; bestN = tv.n; bestSum = tv.sum; bestKind = tv.kind; }
      });
      var token = bestN >= 2 ? bestTok : null;
      var conf = bestN ? Math.min(1, bestSum / 3) : 0;
      if (bestN === 1 && bestSum / 3 >= 0.97) { token = bestTok; conf = 0.6; }
      // ranked candidate tokens (best + runner-up, averaged over the 3 passes) so the
      // caller can disambiguate ties (e.g. R vs R' with only 3 visible faces) using the
      // solved-cube check over the whole sequence
      var cscores = {};
      for (p = 0; p < votes.length; p++) {
        if (votes[p].best && votes[p].best !== '?') cscores[votes[p].best] = (cscores[votes[p].best] || 0) + votes[p].bestScore;
        if (votes[p].second) cscores[votes[p].second] = (cscores[votes[p].second] || 0) + votes[p].secondScore;
      }
      var ckeys = Object.keys(cscores);
      ckeys.sort(function (a, b) { return cscores[b] - cscores[a]; });
      var cands = ckeys.slice(0, 3).map(function (k) { return { token: k, score: Math.round((cscores[k] / votes.length) * 100) / 100 }; });
      var vb0 = ctx.getView ? ctx.getView(qb.fi) : null;
      var va0 = ctx.getView ? ctx.getView(qa.fi) : null;
      var rec = {
        token: token, kind: token ? bestKind : 'none', conf: Math.round(conf * 100) / 100,
        agree: bestN, votes: votes.map(function (v) {
          return { token: v.token, kind: v.kind, conf: Math.round(v.conf * 100) / 100, best: v.best, bestScore: Math.round(v.bestScore * 100) / 100, margin: Math.round(v.margin * 100) / 100 };
        }),
        before: qb.fi, after: qa.fi, changed: votes[0].changed || 0,
        cands: cands, noop: (votes[0].changed || 0) < 4,
        vB: vb0 ? vb0.s : null, vA: va0 ? va0.s : null
      };
      if (votes[0].best && votes[0].bestScore >= 0.9) pairCands.push({ token: votes[0].best, score: Math.round(votes[0].bestScore * 100) / 100 });
      if (!chosen || (rec.token && (!chosen.token || rec.conf > chosen.conf || (rec.conf === chosen.conf && rec.agree > chosen.agree)))) {
        chosen = rec; chosenPair = { qb: qb, qa: qa };
      }
      if (chosen.token && chosen.conf >= 0.9) break;
    }
    if (!chosen) {
      return { token: null, conf: 0, kind: 'none', agree: 0, votes: [], before: win.before, after: win.after, changed: 0, cands: [] };
    }
    // merge candidate tokens across every evaluated pair (strong alternative readings are
    // evidence of genuine ambiguity, e.g. a duplicated mid-turn frame can mimic the inverse)
    var seenTok = {};
    var allC = [];
    var pairList = win.pairs || [];
    for (var pl = 0; pl < pairList.length; pl++) {
      if (pairList[pl].token && pairList[pl].score >= 0.9) pairCands.push({ token: pairList[pl].token, score: Math.round(pairList[pl].score * 100) / 100 });
    }
    var merges = (chosen.cands || []).concat(pairCands);
    for (var mc = 0; mc < merges.length; mc++) {
      var mcd = merges[mc];
      if (!mcd || !mcd.token) continue;
      if (seenTok[mcd.token] != null) { continue; }
      seenTok[mcd.token] = 1;
      allC.push(mcd);
    }
    allC.sort(function (a, b) { return b.score - a.score; });
    chosen.cands = allC.slice(0, 4);
    if (debug) {
      var dr = classifyPair(ctx.getMap, chosenPair.qb.fi, chosenPair.qa.fi, w, h, chosenPair.qb.q, chosenPair.qa.q, ctx.passDefs[0]);
      chosen.gridBefore = Array.prototype.slice.call(dr.gridBefore).join('');
      chosen.gridAfter = Array.prototype.slice.call(dr.gridAfter).join('');
    }
    return chosen;
  }

  /**
   * Recognise the turn between two arbitrary state snapshots (frames), with the same
   * three-pass majority vote as recognizeMoveAt. Used when two motion events are found to be
   * one turn split in half (or a turn whose boundary frame was picked mid-turn).
   */
  function recognizeSpan(ctx, fiBefore, fiAfter) {
    var w = ctx.w, h = ctx.h;
    var qb = ctx.quadsNear(fiBefore, -1), qa = ctx.quadsNear(fiAfter, 1);
    if (!qb || !qa) return null;
    var votes = [];
    for (var p = 0; p < ctx.passDefs.length; p++) {
      var r = classifyPair(ctx.getMap, qb.fi, qa.fi, w, h, qb.q, qa.q, ctx.passDefs[p]);
      votes.push({ token: r.token, kind: r.kind, conf: r.conf, best: r.best ? r.best.token : null, bestScore: r.best ? r.best.score : 0, second: r.second ? r.second.token : null, secondScore: r.second ? r.second.score : 0, margin: r.margin, changed: r.best ? r.best.changed : 0 });
    }
    var tally = {};
    for (p = 0; p < votes.length; p++) {
      var tk = votes[p].token || '?';
      if (!tally[tk]) tally[tk] = { n: 0, sum: 0, kind: votes[p].kind };
      tally[tk].n++; tally[tk].sum += votes[p].bestScore || 0;
    }
    var bestTok = '?', bestN = 0, bestSum = 0, bestKind = 'none';
    Object.keys(tally).forEach(function (key) {
      if (key === '?') return;
      var tv = tally[key];
      if (tv.n > bestN || (tv.n === bestN && tv.sum > bestSum)) { bestTok = key; bestN = tv.n; bestSum = tv.sum; bestKind = tv.kind; }
    });
    var token = bestN >= 2 ? bestTok : null;
    var conf = bestN ? Math.min(1, bestSum / 3) : 0;
    if (bestN === 1 && bestSum / 3 >= 0.97) { token = bestTok; conf = 0.6; }
    var cscores = {};
    for (p = 0; p < votes.length; p++) {
      if (votes[p].best && votes[p].best !== '?') cscores[votes[p].best] = (cscores[votes[p].best] || 0) + votes[p].bestScore;
      if (votes[p].second) cscores[votes[p].second] = (cscores[votes[p].second] || 0) + votes[p].secondScore;
    }
    var ckeys = Object.keys(cscores);
    ckeys.sort(function (a, b) { return cscores[b] - cscores[a]; });
    var cands = ckeys.slice(0, 4).map(function (k) { return { token: k, score: Math.round((cscores[k] / votes.length) * 100) / 100 }; });
    var vb0 = ctx.getView ? ctx.getView(qb.fi) : null;
    var va0 = ctx.getView ? ctx.getView(qa.fi) : null;
    return {
      token: token, kind: token ? bestKind : 'none', conf: Math.round(conf * 100) / 100,
      agree: bestN, votes: votes.map(function (v) {
        return { token: v.token, kind: v.kind, conf: Math.round(v.conf * 100) / 100, best: v.best, bestScore: Math.round(v.bestScore * 100) / 100, margin: Math.round(v.margin * 100) / 100 };
      }),
      before: qb.fi, after: qa.fi, changed: votes[0].changed || 0,
      cands: cands, noop: (votes[0].changed || 0) < 4,
      vB: vb0 ? vb0.s : null, vA: va0 ? va0.s : null
    };
  }

  /**
   * Convenience wrapper: recognise every move window synchronously.
   */
  function recognizeMoves(frames, moves, durationMs, opts) {
    opts = opts || {};
    var out = [];
    var ctx = prepareRecognition(frames, moves, durationMs, opts);
    if (!ctx) return out;
    for (var i = 0; i < moves.length; i++) out.push(recognizeMoveAt(ctx, i, opts.debug));
    LAST_PASS = { moves: out, staticThr: ctx.thr, energyMax: ctx.emax };
    return out;
  }

  // majority over three sampling jitters (each cell already uses a 5-point vote)
  function readViewRobust(map, w, h, qres) {
    var jits = [0.020, 0.035, 0.060];
    var reads = [];
    for (var k = 0; k < 3; k++) reads.push(readView(map, w, h, qres, jits[k]));
    var out = new Int8Array(27);
    for (var i = 0; i < 27; i++) {
      var a = reads[0][i], b = reads[1][i], c = reads[2][i];
      var lab = -1;
      if (a >= 0 && a === b) lab = a;
      else if (a >= 0 && a === c) lab = a;
      else if (b >= 0 && b === c) lab = b;
      out[i] = lab;
    }
    return out;
  }
  /* ------------------------------------------------------------------ *
   *  v3: hand-on-table gesture metrics
   *  rgba: ImageData of a small (24x24 ish) snapshot of the full camera frame.
   * ------------------------------------------------------------------ */

  function isSkinColor(r, g, b) {
    if (r < 78 || g < 32 || b < 14) return false;
    if (r <= g || r <= b) return false;
    var max = r, min = Math.min(g, b);
    var sat = (max - min) / max;
    // reject saturated orange/red/yellow cube stickers: skin has moderate saturation
    if (sat > 0.72 || sat < 0.06) return false;
    if (b > 0.86 * r) return false;
    if (r > 248 && g > 235 && b > 225) return false;
    var rgbOk = (r - g >= 14 && r - b >= 24 && g - b >= 8);
    // YCbCr rule covers a wider range of skin tones and lighting than the RGB rule alone;
    // cr >= 136 rejects warm-white / grey cube stickers that would otherwise bridge the hand
    // and the face into a single skin blob
    var y = 0.299 * r + 0.587 * g + 0.114 * b;
    var cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    var cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    var yccOk = (y >= 65 && cb >= 76 && cb <= 132 && cr >= 136 && cr <= 182);
    return rgbOk || yccOk;
  }

  /**
   * Locate a hand resting flat on the table in the lower half of the camera frame.
   * Uses 4-connected skin-colour blobs, excludes the cube's own bounding box (so orange /
   * red stickers are never mistaken for skin), and rejects a roundish blob in the upper
   * middle of the frame (the user's face).
   * rgba: ImageData of a small (32x24) thumbnail of the full camera frame.
   * cubeBox: optional {x0,y0,x1,y1} normalised cube bounding box in the same (unmirrored) frame.
   */
  function handStats(rgba, w, h, cubeBox) {
    var N = w * h;
    var zx0 = Math.floor(w * 0.10), zx1 = Math.ceil(w * 0.90);
    var zy0 = Math.floor(h * 0.36), zy1 = h;
    var ty1 = Math.max(1, Math.floor(h * 0.20));
    var bx0 = Math.floor(w * 0.06), bx1 = Math.ceil(w * 0.94);
    var by0 = Math.floor(h * 0.68), by1 = h;
    var ex = cubeBox ? {
      x0: cubeBox.x0 - 0.025, y0: cubeBox.y0 - 0.025,
      x1: cubeBox.x1 + 0.025, y1: cubeBox.y1 + 0.025
    } : null;
    var mask = new Uint8Array(N);
    var zone = 0, zoneSkin = 0, top = 0, topSkin = 0, all = 0, allSkin = 0;
    var bot = 0, botSkin = 0;
    for (var y = 0; y < h; y++) {
      var ny = (y + 0.5) / h;
      for (var x = 0; x < w; x++) {
        var nx = (x + 0.5) / w;
        var p = (y * w + x) * 4;
        all++;
        if (y < ty1) top++;
        if (x >= zx0 && x < zx1 && y >= zy0) zone++;
        if (x >= bx0 && x < bx1 && y >= by0) bot++;
        var inCube = ex && nx >= ex.x0 && nx <= ex.x1 && ny >= ex.y0 && ny <= ex.y1;
        if (inCube) continue;
        var skin = isSkinColor(rgba[p], rgba[p + 1], rgba[p + 2]);
        if (skin) {
          allSkin++;
          mask[y * w + x] = 1;
          if (y < ty1) topSkin++;
          if (x >= zx0 && x < zx1 && y >= zy0) zoneSkin++;
          if (x >= bx0 && x < bx1 && y >= by0) botSkin++;
        }
      }
    }
    // connected components of the skin mask
    var seen = new Uint8Array(N), stack = new Int32Array(N), comps = [];
    var minPix = Math.max(4, Math.round(N * 0.006));
    for (var i = 0; i < N; i++) {
      if (!mask[i] || seen[i]) continue;
      var sp = 0, cnt = 0, sx = 0, sy = 0, minx = w, maxx = 0, miny = h, maxy = 0;
      stack[sp++] = i; seen[i] = 1;
      while (sp) {
        var idx = stack[--sp], yy = (idx / w) | 0, xx = idx - yy * w;
        cnt++; sx += xx; sy += yy;
        if (xx < minx) minx = xx;
        if (xx > maxx) maxx = xx;
        if (yy < miny) miny = yy;
        if (yy > maxy) maxy = yy;
        if (xx > 0 && mask[idx - 1] && !seen[idx - 1]) { seen[idx - 1] = 1; stack[sp++] = idx - 1; }
        if (xx + 1 < w && mask[idx + 1] && !seen[idx + 1]) { seen[idx + 1] = 1; stack[sp++] = idx + 1; }
        if (yy > 0 && mask[idx - w] && !seen[idx - w]) { seen[idx - w] = 1; stack[sp++] = idx - w; }
        if (yy + 1 < h && mask[idx + w] && !seen[idx + w]) { seen[idx + w] = 1; stack[sp++] = idx + w; }
      }
      if (cnt < minPix) continue;
      var c = {
        cnt: cnt, area: cnt / N,
        x0: minx / w, y0: miny / h, x1: (maxx + 1) / w, y1: (maxy + 1) / h,
        cx: (sx / cnt + 0.5) / w, cy: (sy / cnt + 0.5) / h
      };
      c.bw = c.x1 - c.x0; c.bh = c.y1 - c.y0;
      c.ratio = c.bw / Math.max(0.01, c.bh);
      comps.push(c);
    }
    // A tall blob that bridges the face and a hand at a narrow waist should be split:
    // otherwise the combined blob looks roundish and is discarded as a face.
    var split = [];
    for (var k = 0; k < comps.length; k++) {
      var cc = comps[k];
      if (cc.bh < 0.40 || cc.y0 > 0.48 || cc.y1 < 0.68) { split.push(cc); continue; }
      var ry0 = Math.max(0, Math.floor(cc.y0 * h)), ry1 = Math.min(h - 1, Math.ceil(cc.y1 * h));
      var rx0 = Math.max(0, Math.floor(cc.x0 * w)), rx1 = Math.min(w - 1, Math.ceil(cc.x1 * w));
      var counts = {};
      for (var yy = ry0; yy <= ry1; yy++) {
        var n = 0;
        for (var xx = rx0; xx <= rx1; xx++) if (mask[yy * w + xx]) n++;
        counts[yy] = n;
      }
      var upMax = 0, loMax = 0;
      for (yy = ry0; yy <= ry1; yy++) {
        if (yy < Math.floor(h * 0.50)) upMax = Math.max(upMax, counts[yy]);
        if (yy >= Math.floor(h * 0.55)) loMax = Math.max(loMax, counts[yy]);
      }
      var cutY = -1, cutN = Infinity;
      for (yy = Math.floor(h * 0.36); yy <= Math.floor(h * 0.64); yy++) {
        if (counts[yy] == null) continue;
        if (counts[yy] <= 0.72 * Math.min(upMax, loMax) && counts[yy] < cutN) { cutY = yy; cutN = counts[yy]; }
      }
      if (cutY < 0) { split.push(cc); continue; }
      function subComp(ya, yb) {
        var sxx = 0, syy = 0, cnt2 = 0, x0b = w, x1b = 0, y0b = h, y1b = 0;
        for (var y2 = ya; y2 <= yb; y2++) for (var x2 = rx0; x2 <= rx1; x2++) {
          if (!mask[y2 * w + x2]) continue;
          cnt2++; sxx += x2; syy += y2;
          if (x2 < x0b) x0b = x2; if (x2 > x1b) x1b = x2;
          if (y2 < y0b) y0b = y2; if (y2 > y1b) y1b = y2;
        }
        if (cnt2 < minPix) return null;
        var c3 = {
          cnt: cnt2, area: cnt2 / N,
          x0: x0b / w, y0: y0b / h, x1: (x1b + 1) / w, y1: (y1b + 1) / h,
          cx: (sxx / cnt2 + 0.5) / w, cy: (syy / cnt2 + 0.5) / h
        };
        c3.bw = c3.x1 - c3.x0; c3.bh = c3.y1 - c3.y0;
        c3.ratio = c3.bw / Math.max(0.01, c3.bh);
        return c3;
      }
      var up = subComp(ry0, cutY - 1), lo = subComp(cutY + 1, ry1);
      if (up && lo) { split.push(up); split.push(lo); }
      else split.push(cc);
    }
    comps = split;
    var bestHand = null, bestFace = null;
    for (var k = 0; k < comps.length; k++) {
      var c2 = comps[k];
      // a face / upper-body skin blob sits in the upper-middle of the frame, is roughly
      // square or taller than wide, and does not extend down to the bottom of the frame
      var upper = c2.cy < 0.62 && c2.y1 < 0.86;
      var roundish = c2.ratio < 1.4 && c2.ratio > 0.45;
      if (upper && roundish && c2.area >= 0.018) {
        if (!bestFace || c2.area > bestFace.area) bestFace = c2;
        continue;
      }
      // a hand flat on the table sits in the lower frame and is wide / low
      var lower = c2.cy >= 0.57 && c2.y1 >= 0.76;
      var flat = c2.ratio >= 1.1 || c2.y1 >= 0.90 || (c2.y0 >= 0.62 && c2.area >= 0.015);
      if (lower && flat && c2.area >= 0.010) {
        var sc = c2.area + 0.25 * (c2.y1 - 0.70) + 0.08 * Math.min(2, c2.ratio);
        c2._score = sc;
        if (!bestHand || sc > bestHand._score) bestHand = c2;
      }
    }
    return {
      cov: allSkin / Math.max(1, all),
      zone: zoneSkin / Math.max(1, zone),
      top: topSkin / Math.max(1, top),
      bottom: botSkin / Math.max(1, bot),
      hand: !!bestHand,
      face: !!bestFace,
      box: bestHand ? { x0: bestHand.x0, y0: bestHand.y0, x1: bestHand.x1, y1: bestHand.y1, area: bestHand.area, ratio: bestHand.ratio } : null,
      faceBox: bestFace ? { x0: bestFace.x0, y0: bestFace.y0, x1: bestFace.x1, y1: bestFace.y1 } : null
    };
  }

  var api = {
    CubeFinder: CubeFinder,
    analyzeSolve: analyzeSolve,
    buildCurve: buildCurve,
    motionScore: motionScore,
    SENSITIVITY: SENSITIVITY,
    clamp: clamp,
    recognizeMoves: recognizeMoves,
    prepareRecognition: prepareRecognition,
    recognizeMoveAt: recognizeMoveAt,
    recognizeSpan: recognizeSpan,
    segmentMoves: segmentMoves,
    summarizeEvents: summarizeEvents,
    recognizePass: recognizePass,
    classifyPixel: classifyPixel,
    handStats: handStats,
    isSkinColor: isSkinColor,
    COLOR_FACE: COLOR_FACE,
    readView: readView,
    _dbg: { qdbg: function(){return QDBG;}, lastPass: function () { return LAST_PASS; }, convexHull: convexHull, largestComponent: largestComponent, findCubeQuads: findCubeQuads, labelMap: labelMap, quadPoint: quadPoint }
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.CubeVision = api;
})(typeof window !== 'undefined' ? window : globalThis);
