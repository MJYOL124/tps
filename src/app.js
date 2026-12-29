/*
 * CubeTPS v3 — application layer
 * Hand-gesture timer -> record solve video -> offline frame-by-frame move recognition (3 passes per move)
 * -> CFOP / Roux step split with OLL / PLL case lookup, scramble + net, 3D replay -> review.
 * Everything stays on the device (IndexedDB + localStorage). No network calls besides loading the app assets.
 */
(function () {
  'use strict';

  var V = window.CubeVision;
  var clamp = V.clamp;

  function $(id) { return document.getElementById(id); }

  var IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
  var SENS_NAME = { low: '稳健', normal: '标准', high: '灵敏' };
  var SIDE = 64;
  var NPIX = SIDE * SIDE;
  var RING_MAX = 96;
  var RGB_SIDE = 96;              // colour frames used for offline move recognition
  var REC_MAX_FRAMES = 2700;      // ~60 s @ 45 fps
  var GESTURE_HOLD_MS = 3000;     // hand flat on the table this long, then lifted -> start
  // Palm inference runs four 192x192 passes on one wasm thread and can take 1-3 s per
  // detection on phones. Keep enough history that the confirmation does not expire
  // between two consecutive detections on slow devices.
  var HAND_HISTORY_MS = 5000;

  var el = {
    viewTimer: $('viewTimer'), viewReview: $('viewReview'), viewSettings: $('viewSettings'),
    stage: $('stage'), video: $('video'), overlay: $('overlay'),
    lockPill: $('lockPill'), lockText: $('lockText'), torchBtn: $('torchBtn'), hudInfoBtn: $('hudInfoBtn'),
    timerBlock: $('timerBlock'), timerState: $('timerState'), timerMain: $('timerMain'), recLine: $('recLine'), recText: $('recText'),
    flipBtn: $('flipBtn'), solveBtn: $('solveBtn'), solveBtnText: $('solveBtnText'),
    startScreen: $('startScreen'), startTitle: $('startTitle'), startDesc: $('startDesc'), startBtn: $('startBtn'),
    startBtnText: $('startBtnText'), startMessage: $('startMessage'),
    resultSheet: $('resultSheet'), resultAnalyzing: $('resultAnalyzing'), resultBody: $('resultBody'),
    resultClose: $('resultClose'), resultTime: $('resultTime'), resultSummary: $('resultSummary'),
    resultMoves: $('resultMoves'), resultAvg: $('resultAvg'), resultMax: $('resultMax'), resultPause: $('resultPause'),
    resultNote: $('resultNote'), resultAgain: $('resultAgain'), resultDetailBtn: $('resultDetailBtn'),
    resultActions: $('resultAgain') ? $('resultAgain').parentElement : null,
    cube3dCard: $('cube3dCard'), cube3dCanvas: $('cube3d'), cube3dPlay: $('cube3dPlay'), cube3dInfo: $('cube3dInfo'), cube3dSub: $('cube3dSub'),
    detailStepsCard: $('detailStepsCard'), detailMethod: $('detailMethod'), detailAnalyze: $('detailAnalyze'),
    detailFailedNote: $('detailFailedNote'), detailAlg: $('detailAlg'), detailSteps: $('detailSteps'),
    detailScrambleCard: $('detailScrambleCard'), detailScrambleNet: $('detailScrambleNet'), detailScrambleAlg: $('detailScrambleAlg'),
    reviewListPage: $('reviewListPage'), reviewSub: $('reviewSub'), reviewClearBtn: $('reviewClearBtn'),
    reviewList: $('reviewList'), reviewEmpty: $('reviewEmpty'), emptyGoTimer: $('emptyGoTimer'),
    reviewDetailPage: $('reviewDetailPage'), detailBack: $('detailBack'), detailSub: $('detailSub'), detailDelete: $('detailDelete'),
    detailBody: $('detailBody'), detailVideoWrap: $('detailVideoWrap'), detailVideo: $('detailVideo'), videoMissing: $('videoMissing'),
    speedRow: $('speedRow'), speedSeg: $('speedSeg'), detailStats: $('detailStats'),
    dTime: $('dTime'), dMoves: $('dMoves'), dAvg: $('dAvg'), dMax: $('dMax'), dPause: $('dPause'), dPauseMax: $('dPauseMax'),
    dCurveMax: $('dCurveMax'), detailChart: $('detailChart'), detailTimeline: $('detailTimeline'),
    timelineNote: $('timelineNote'), detailFoot: $('detailFoot'),
    setFacing: $('setFacing'), setFps: $('setFps'), setAutoStart: $('setAutoStart'), setAutoEnd: $('setAutoEnd'),
    setSens: $('setSens'), setRecordsInfo: $('setRecordsInfo'), setClearRecords: $('setClearRecords'), setGuide: $('setGuide'),
    tabbar: $('tabbar'), toast: $('toast'),
    infoDialog: $('infoDialog'), infoClose: $('infoClose')
  };

  /* ------------------------------------------------------------------ *
   *  Settings (localStorage)
   * ------------------------------------------------------------------ */

  var STORE_SETTINGS = 'cubetps.settings.v3';
  var DEFAULT_SETTINGS = { facing: 'user', fps: 45, sensitivity: 'normal' };

  function loadSettings() {
    var s = { facing: DEFAULT_SETTINGS.facing, fps: DEFAULT_SETTINGS.fps, sensitivity: DEFAULT_SETTINGS.sensitivity };
    try {
      var o = JSON.parse(localStorage.getItem(STORE_SETTINGS) || 'null');
      if (o && typeof o === 'object') {
        if (o.facing === 'user' || o.facing === 'environment') s.facing = o.facing;
        if (o.fps === 30 || o.fps === 45 || o.fps === 60) s.fps = o.fps;
        if (o.sensitivity === 'low' || o.sensitivity === 'normal' || o.sensitivity === 'high') s.sensitivity = o.sensitivity;
      }
    } catch (e) { /* ignore */ }
    return s;
  }
  function saveSettings() {
    try { localStorage.setItem(STORE_SETTINGS, JSON.stringify(settings)); } catch (e) { /* ignore */ }
  }
  var settings = loadSettings();

  /* ------------------------------------------------------------------ *
   *  Small utilities
   * ------------------------------------------------------------------ */

  function pad2(n) { return n < 10 ? '0' + n : '' + n; }
  function formatSec(ms) { return (Math.max(0, ms) / 1000).toFixed(2); }
  function formatDateTime(ts) {
    var d = new Date(ts);
    return d.getFullYear() + '/' + pad2(d.getMonth() + 1) + '/' + pad2(d.getDate()) + ' ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes());
  }
  function formatShortDate(ts) {
    var d = new Date(ts), now = new Date();
    if (d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate()) {
      return '今天 ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes());
    }
    return (d.getMonth() + 1) + '月' + d.getDate() + '日 ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes());
  }
  function quantileSorted(sorted, q) {
    if (!sorted.length) return 0;
    var pos = (sorted.length - 1) * q;
    var lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function numCmp(a, b) { return a - b; }
  function roundRectPath(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    if (r < 0) r = 0;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  var toastTimer = 0;
  function showToast(text, duration) {
    if (!el.toast) return;
    el.toast.textContent = text;
    el.toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { el.toast.classList.remove('show'); }, duration || 1600);
  }

  /* ------------------------------------------------------------------ *
   *  Finder + state
   * ------------------------------------------------------------------ */

  function canUseWorker() {
    return typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined' && typeof createImageBitmap !== 'undefined';
  }

  var finder = new V.CubeFinder({ mode: canUseWorker() ? 'worker' : 'local' });
  var palm = null;

  var state = {
    cameraReady: false,
    starting: false,
    switching: false,
    camGen: 0,
    stream: null,
    track: null,
    _onEnded: null,
    facing: settings.facing,
    mirror: settings.facing === 'user',
    actualFps: settings.fps,
    torchAvailable: false,
    torchOn: false,
    devices: [],
    currentDeviceId: '',
    vw: 0,
    vh: 0,
    modelState: 'idle',
    modelError: '',
    modelRetries: 0,
    locked: false,
    tab: 'timer',
    phase: 'idle',
    runStartT: 0,
    finishElapsed: 0,
    sheetOpen: false,
    loopGen: 0,
    running: false,
    autoTried: false,
    recFrames: [],
    handReady: false,
    palmReady: false,
    skinFallback: false
  };
  var gesture = { present: false, since: 0, ready: false, backSince: 0, awaySince: 0, lastStats: null, lastOn: false, box: null, hist: [], votes: [], missStreak: 0, lastDetectT: 0 };
  var faceBoxes = [], faceAt = 0, faceBmpCanvas = null, faceBmpCtx = null;

  var overlaySize = { w: 0, h: 0, dpr: 1 };
  var overlayRaf = 0, vfcId = 0, sampleRaf = 0;
  var detectTimer = 0, detectToken = 0, modelRetryTimer = 0;
  var handTimer = 0, handToken = 0;
  var lastOverlayTs = 0, lastFallbackFrame = -1, lastFallbackTs = 0;
  var statusKey = '';
  var armState = { btn: null, timer: 0, orig: '' };

  /* ------------------------------------------------------------------ *
   *  IndexedDB (review records + videos) with in-memory fallback
   * ------------------------------------------------------------------ */

  var DB_NAME = 'cubetps.v2', DB_VER = 1;
  var dbPromise = null;
  var memSolves = new Map();
  var memVideos = new Map();
  var recordCount = 0;

  function openDB() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise(function (resolve, reject) {
      if (typeof indexedDB === 'undefined') { reject(new Error('no indexeddb')); return; }
      var req;
      try { req = indexedDB.open(DB_NAME, DB_VER); } catch (e) { reject(e); return; }
      req.onupgradeneeded = function () {
        var db = req.result;
        if (!db.objectStoreNames.contains('solves')) db.createObjectStore('solves', { keyPath: 'id' });
        if (!db.objectStoreNames.contains('videos')) db.createObjectStore('videos', { keyPath: 'id' });
      };
      req.onsuccess = function () { resolve(req.result); };
      req.onerror = function () { reject(req.error || new Error('idb open failed')); };
      req.onblocked = function () { reject(new Error('idb blocked')); };
    });
    dbPromise.catch(function () { dbPromise = null; });
    return dbPromise;
  }

  function txDone(tx) {
    return new Promise(function (resolve, reject) {
      tx.oncomplete = function () { resolve(true); };
      tx.onerror = function () { reject(tx.error || new Error('tx error')); };
      tx.onabort = function () { reject(tx.error || new Error('tx abort')); };
    });
  }

  async function idbPut(store, value) {
    var db = await openDB();
    var tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).put(value);
    await txDone(tx);
  }

  async function dbPutSolve(rec) {
    memSolves.set(rec.id, rec);
    try { await idbPut('solves', rec); return true; }
    catch (e) { console.warn('[CubeTPS] save record to memory only', e); return false; }
  }

  async function dbPutVideo(id, blob) {
    memVideos.set(id, { id: id, blob: blob });
    try { await idbPut('videos', { id: id, blob: blob }); return true; }
    catch (e) { console.warn('[CubeTPS] save video to memory only', e); return false; }
  }

  async function dbGetAllSolves() {
    try {
      var db = await openDB();
      return await new Promise(function (resolve, reject) {
        var tx = db.transaction('solves', 'readonly');
        var req = tx.objectStore('solves').getAll();
        req.onsuccess = function () { resolve(req.result || []); };
        req.onerror = function () { reject(req.error || new Error('getAll failed')); };
      });
    } catch (e) {
      return Array.from(memSolves.values());
    }
  }

  async function dbGetVideo(id) {
    try {
      var db = await openDB();
      return await new Promise(function (resolve, reject) {
        var tx = db.transaction('videos', 'readonly');
        var req = tx.objectStore('videos').get(id);
        req.onsuccess = function () { resolve(req.result || null); };
        req.onerror = function () { reject(req.error || new Error('get video failed')); };
      });
    } catch (e) {
      return memVideos.get(id) || null;
    }
  }

  async function dbDeleteSolve(id) {
    memSolves.delete(id);
    memVideos.delete(id);
    try {
      var db = await openDB();
      var tx = db.transaction(['solves', 'videos'], 'readwrite');
      tx.objectStore('solves').delete(id);
      tx.objectStore('videos').delete(id);
      await txDone(tx);
    } catch (e) { console.warn('[CubeTPS] delete failed', e); }
  }

  async function dbClearAll() {
    memSolves.clear();
    memVideos.clear();
    try {
      var db = await openDB();
      var tx = db.transaction(['solves', 'videos'], 'readwrite');
      tx.objectStore('solves').clear();
      tx.objectStore('videos').clear();
      await txDone(tx);
    } catch (e) { console.warn('[CubeTPS] clear failed', e); }
  }

  function updateRecordsInfo(count) {
    if (typeof count === 'number') recordCount = count;
    if (!el.setRecordsInfo) return;
    el.setRecordsInfo.textContent = recordCount > 0 ? ('本机保存 ' + recordCount + ' 条记录') : '本机还没有记录';
  }

  async function refreshRecordsCount() {
    var list = await dbGetAllSolves();
    updateRecordsInfo(list.length);
    return recordCount;
  }

  /* ------------------------------------------------------------------ *
   *  Start screen helpers
   * ------------------------------------------------------------------ */

  function resetStartCopy() {
    el.startTitle.textContent = '把魔方带进镜头';
    el.startDesc.textContent = '开启摄像头录下复原，停手后逐帧分析步数与 TPS。';
  }
  function setStartButton(mode, text) {
    el.startBtn.classList.toggle('is-loading', mode === 'loading');
    el.startBtn.classList.toggle('is-error', mode === 'error');
    if (text) el.startBtnText.textContent = text;
  }
  function setStartMessage(text, info) {
    if (!text) { el.startMessage.hidden = true; el.startMessage.textContent = ''; return; }
    el.startMessage.hidden = false;
    el.startMessage.textContent = text;
    el.startMessage.classList.toggle('is-info', !!info);
    requestAnimationFrame(function () {
      if (el.startScreen.scrollHeight > el.startScreen.clientHeight + 2) el.startScreen.scrollTop = el.startScreen.scrollHeight;
    });
  }
  function showStartScreen() { el.startScreen.classList.remove('is-hidden'); }
  function hideStartScreen() { el.startScreen.classList.add('is-hidden'); }

  /* ------------------------------------------------------------------ *
   *  Status pill / phase copy / timer display
   * ------------------------------------------------------------------ */

  function updateStatus() {
    var st = 'off', text = '摄像头未开启';
    if (state.starting) { st = 'loading'; text = '正在开启摄像头…'; }
    else if (state.cameraReady) {
      if (state.modelState === 'ready') {
        if (state.locked) {
          st = (finder.track && finder.track.misses > 0) ? 'hold' : 'lock';
          text = st === 'hold' ? '追踪保持中' : '魔方已锁定';
        } else { st = 'search'; text = '寻找魔方…'; }
      } else if (state.modelState === 'error') { st = 'error'; text = '视觉模型加载失败'; }
      else { st = 'model'; text = '正在加载视觉模型…'; }
    }
    var key = st + '|' + text;
    if (key === statusKey) return;
    statusKey = key;
    el.lockPill.dataset.state = st;
    el.lockText.textContent = text;
  }

  function recTextForPhase(p) {
    var fps = Math.round(state.actualFps || settings.fps);
    var side = state.facing === 'user' ? '前置' : '后置';
    if (p === 'armed') return '准备录制 · ' + fps + ' fps · ' + side;
    if (p === 'running') return '录制中 · ' + fps + ' fps · ' + side + ' · 结束后离线识别招式';
    if (p === 'finishing') return '整理录像中 · 请稍候';
    return fps + ' fps · ' + side + ' · 手势计时 · 录像识别';
  }

  function applyPhaseCopy() {
    var p = state.phase;
    var st = '';
    if (p === 'idle') {
      if (state.handReady) st = '手已放稳 ' + Math.round(GESTURE_HOLD_MS / 1000) + ' 秒了 · 抬起手开始计时';
      else if (!state.palmReady && !state.skinFallback) st = '正在加载手部识别模型…';
      else if (state.skinFallback) st = '手部模型不可用 · 已切换肤色识别（精度较低）';
      else st = '手平放在桌面 ' + Math.round(GESTURE_HOLD_MS / 1000) + ' 秒后抬起，开始计时';
    } else if (p === 'armed') st = '已就绪 · 抬起手开始计时';
    else if (p === 'running') st = '计时中 · 手放回桌面结束';
    else st = '正在整理录像并识别招式…';
    el.timerState.textContent = st;
    el.recText.textContent = recTextForPhase(p);
  }

  function setPhase(p) {
    state.phase = p;
    el.viewTimer.dataset.phase = p;
    applyPhaseCopy();
    el.flipBtn.disabled = (p !== 'idle') || !state.cameraReady;
    updateTimerDisplay();
  }

  function updateTimerDisplay() {
    var text;
    if (state.phase === 'running') text = (Math.max(0, performance.now() - state.runStartT) / 1000).toFixed(2);
    else if (state.phase === 'finishing') text = (state.finishElapsed / 1000).toFixed(2);
    else text = '0.00';
    if (el.timerMain.textContent !== text) el.timerMain.textContent = text;
  }

  /* ------------------------------------------------------------------ *
   *  Model loading
   * ------------------------------------------------------------------ */

  function ensureDetection() {
    if (state.running && state.cameraReady && state.modelState === 'ready' && state.tab === 'timer') {
      startDetectionLoop(state.loopGen);
    }
    updateStatus();
  }

  // Load the dedicated palm detector (real hand vs background / face) on the same
  // ONNX Runtime / worker as the cube corner networks.
  async function loadPalm() {
    if (window.__CUBE_NO_PALM) return;
    if (palm && palm.loaded) return;
    try {
      var base = new URL('./models/', location.href).href;
      var wasmPaths = new URL('./vendor/', location.href).href;
      palm = new CubePalm.PalmDetector(finder);
      await palm.load({ base: base, wasmPaths: wasmPaths, ort: window.ort });
      state.palmReady = true;
      state.skinFallback = false;
      if (state.phase === 'idle') applyPhaseCopy();
      if (state.running && state.cameraReady && state.tab === 'timer') startHandLoop(state.loopGen);
    } catch (err) {
      state.palmReady = false;
      state.skinFallback = true;
      if (state.phase === 'idle') applyPhaseCopy();
      console.warn('[CubeTPS] palm model load failed, using skin fallback', err);
    }
  }

  var handCanvas = null, handCtx = null;
  var HAND_TILE = 192;

  // Four 192x192 RGB tiles: the camera frame rotated by 0/90/180/270 degrees.
  // Rotating makes palm detection robust to any hand orientation.
  function grabHandTiles() {
    if (!handCtx) {
      handCanvas = document.createElement('canvas');
      handCanvas.width = HAND_TILE; handCanvas.height = HAND_TILE;
      handCtx = handCanvas.getContext('2d', { willReadFrequently: true });
    }
    var S = HAND_TILE, vw = state.vw, vh = state.vh;
    var r = Math.min(S / vw, S / vh);
    var tiles = [];
    for (var k = 0; k < 4; k++) {
      handCtx.setTransform(1, 0, 0, 1, 0, 0);
      handCtx.fillStyle = '#000';
      handCtx.fillRect(0, 0, S, S);
      handCtx.setTransform(r, 0, 0, r, S / 2, S / 2);
      handCtx.rotate(k * Math.PI / 2);
      handCtx.drawImage(el.video, -vw / 2, -vh / 2);
      handCtx.setTransform(1, 0, 0, 1, 0, 0);
      var d = handCtx.getImageData(0, 0, S, S).data;
      var arr = new Float32Array(S * S * 3);
      for (var i = 0, p = 0; i < S * S; i++, p += 4) {
        arr[i * 3] = d[p] / 255;
        arr[i * 3 + 1] = d[p + 1] / 255;
        arr[i * 3 + 2] = d[p + 2] / 255;
      }
      tiles.push(arr);
    }
    return tiles;
  }

  function applyHandStats(t, hs) {
    var has = !!(hs && hs.box);
    if (has) {
      var b = hs.box;
      var cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
      gesture.missStreak = 0;
      gesture.lastDetectT = t;
      gesture.hist.push({ t: t, cx: cx, cy: cy });
      gesture.votes.push({ t: t, cx: cx, cy: cy, score: hs.score || 0 });
    } else {
      gesture.missStreak++;
    }
    while (gesture.hist.length && t - gesture.hist[0].t > HAND_HISTORY_MS) gesture.hist.shift();
    while (gesture.votes.length && t - gesture.votes[0].t > HAND_HISTORY_MS) gesture.votes.shift();

    if (has) {
      var b2 = hs.box;
      var cx2 = (b2.x0 + b2.x1) / 2, cy2 = (b2.y0 + b2.y1) / 2;
      var still = false, confirmed = false;
      var ref = null;
      // Compare against the most recent sample that is at least 300 ms old. Picking the
      // oldest sample in the window made the result drift whenever inference was slow.
      for (var i = gesture.hist.length - 1; i >= 0; i--) {
        if (t - gesture.hist[i].t >= 300) { ref = gesture.hist[i]; break; }
      }
      if (ref && Math.hypot(cx2 - ref.cx, cy2 - ref.cy) < 0.065) still = true;
      // Real hands flicker a little at 3-5 detections per second. Confirm from the
      // recent votes near the current centre instead of requiring an unbroken streak,
      // so a single dropped frame never wipes the progress.
      var near = 0, sum = 0;
      for (i = gesture.votes.length - 1; i >= 0; i--) {
        var v = gesture.votes[i];
        if (Math.hypot(v.cx - cx2, v.cy - cy2) < 0.075) { near++; sum += v.score; }
      }
      if (near >= 2 && (sum / near) >= 0.36) confirmed = true;
      if ((hs.score || 0) >= 0.75 && near >= 2) confirmed = true;
      hs.still = still;
      hs.confirmed = confirmed;
      gesture.lastStats = hs;
      if (gesture.box) {
        gesture.box.x0 += (b2.x0 - gesture.box.x0) * 0.4;
        gesture.box.y0 += (b2.y0 - gesture.box.y0) * 0.4;
        gesture.box.x1 += (b2.x1 - gesture.box.x1) * 0.4;
        gesture.box.y1 += (b2.y1 - gesture.box.y1) * 0.4;
      } else gesture.box = { x0: b2.x0, y0: b2.y0, x1: b2.x1, y1: b2.y1 };
    } else if (gesture.missStreak >= 2) {
      // Two consecutive misses: the hand has really left. Keep recent votes/hist so
      // the hand coming back confirms immediately at the same spot.
      gesture.lastStats = null;
      gesture.box = null;
    }
  }

  function grabFrameBitmap() {
    if (typeof createImageBitmap !== 'function' || !el.video || el.video.readyState < 2) return Promise.resolve(null);
    try {
      var res = createImageBitmap(el.video);
      if (res && res.catch) {
        return res.catch(function () {
          try {
            if (!faceBmpCtx) {
              faceBmpCanvas = document.createElement('canvas');
              faceBmpCanvas.width = 640; faceBmpCanvas.height = 640;
              faceBmpCtx = faceBmpCanvas.getContext('2d');
            }
            faceBmpCtx.drawImage(el.video, 0, 0, 640, 640);
            return createImageBitmap(faceBmpCanvas);
          } catch (e) { return null; }
        });
      }
      return Promise.resolve(res);
    } catch (e) { return Promise.resolve(null); }
  }

  function startHandLoop(gen) {
    var token = ++handToken;
    clearTimeout(handTimer);
    if (!state.palmReady || !palm) return;
    (function tick() {
      if (token !== handToken || gen !== state.loopGen || !state.running || !state.cameraReady ||
          !state.palmReady || state.skinFallback || state.tab !== 'timer' || !palm) return;
      var t0 = performance.now();
      var canRun = el.video.readyState >= 2 && state.vw && state.vh && state.phase !== 'finishing';
      var job = canRun ? Promise.resolve().then(function () {
        var tiles = grabHandTiles();
        return palm.detect(tiles).then(function (res) {
          if (token !== handToken || gen !== state.loopGen) return;
          var cands = (res && res.cands) || [];
          if (!cands.length) { applyHandStats(t0, null); return; }
          // Decode before running the face model: raw anchor rows are almost always
          // non-empty, and running a 640x640 face pass when there is no hand candidate
          // (or when the palm detection is already very confident) wastes most of the
          // inference budget and slows both holding and lifting the hand.
          var preliminary = CubePalm.decodePalmCands(cands, state.vw, state.vh, 0.28);
          if (!preliminary) { applyHandStats(t0, null); return; }
          var needFace = palm.facesReady && (preliminary.score || 0) < 0.78 &&
            (performance.now() - faceAt > 600);
          var fp = needFace ? grabFrameBitmap().then(function (bmp) {
            if (!bmp) return [];
            return palm.detectFaces(bmp);
          }).then(function (faces) {
            faceBoxes = faces || [];
            faceAt = performance.now();
          }).catch(function () { faceAt = performance.now(); }) : Promise.resolve();
          return fp.then(function () {
            if (token !== handToken || gen !== state.loopGen) return;
            var hs = CubePalm.decodePalmCands(cands, state.vw, state.vh, 0.28, faceBoxes);
            applyHandStats(t0, hs);
          });
        });
      }) : Promise.resolve();
      job.catch(function (err) { console.warn('[CubeTPS] hand detect failed', err); }).then(function () {
        if (token !== handToken || gen !== state.loopGen || !state.running) return;
        handTimer = setTimeout(tick, 50);
      });
    })();
  }

  function pauseHandLoop() {
    handToken++;
    clearTimeout(handTimer);
    handTimer = 0;
  }

  async function loadModels() {
    if (state.modelState === 'loading' || state.modelState === 'ready') return;
    state.modelState = 'loading';
    state.modelError = '';
    updateStatus();
    clearTimeout(modelRetryTimer);
    try {
      var base = new URL('./models/', location.href).href;
      var wasmPaths = new URL('./vendor/', location.href).href;
      if (finder.mode === 'worker') {
        await finder.load({
          base: base,
          wasmPaths: wasmPaths,
          workerUrl: new URL('./vision-worker.js', location.href).href,
          runtimeUrl: new URL('./vendor/ort.wasm.min.js', location.href).href
        });
      } else {
        if (!window.ort) throw new Error('视觉运行时未加载');
        await finder.load({ mode: 'local', ort: window.ort, base: base, wasmPaths: wasmPaths });
      }
      state.modelState = 'ready';
      state.modelRetries = 0;
      updateStatus();
      ensureDetection();
      loadPalm();
      if (state.cameraReady) hideStartScreen();
    } catch (err) {
      console.warn('[CubeTPS] model load failed', err);
      state.modelState = 'error';
      state.modelError = (err && err.message) || '模型加载失败';
      updateStatus();
      if (state.cameraReady) showToast('视觉模型加载失败，正在重试…', 2800);
      state.modelRetries++;
      if (state.modelRetries <= 2) {
        modelRetryTimer = setTimeout(function () {
          if (state.modelState === 'error') loadModels();
        }, 4000 * state.modelRetries);
      }
    }
  }

  /* ------------------------------------------------------------------ *
   *  Camera lifecycle
   * ------------------------------------------------------------------ */

  function cameraErrorInfo(err) {
    var name = err && err.name;
    if (name === 'InsecureContext' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return {
        name: 'insecure', title: '无法调用摄像头',
        desc: '浏览器只允许 HTTPS 页面（或 localhost）使用摄像头。',
        msg: '请通过以 https:// 开头的链接打开本页面；如果你在微信等应用内打开，请点右上角选择「在浏览器中打开」。'
      };
    }
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return {
        name: 'denied', title: '需要摄像头权限',
        desc: '允许浏览器使用摄像头后，才能录下复原并分析。',
        msg: '权限被拒绝或授权弹窗被关闭。点击下方按钮重试；如果仍失败，请在浏览器地址栏的网站设置中把「摄像头」改为允许（iPhone：设置 → Safari 浏览器 → 摄像头）。'
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return {
        name: 'notfound', title: '没有找到摄像头',
        desc: '请确认这台设备有可用的摄像头。',
        msg: '未检测到摄像头设备。连接或启用摄像头后再试一次。'
      };
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return {
        name: 'busy', title: '摄像头暂时不可用',
        desc: '摄像头可能正被其他应用占用。',
        msg: '请关闭正在使用摄像头的应用（相机、会议软件或其他浏览器标签页），然后重试。'
      };
    }
    if (name === 'TimeoutError') {
      return {
        name: 'timeout', title: '摄像头启动超时',
        desc: '摄像头没有在预期时间内返回画面。',
        msg: '请检查设备状态，或关闭其他占用摄像头的应用后重试。'
      };
    }
    return {
      name: 'unknown', title: '摄像头开启失败',
      desc: '未能启动摄像头，请稍后重试。',
      msg: '错误信息：' + ((err && err.message) || name || '未知错误')
    };
  }

  function discardRecording() {
    if (activeRec) {
      var obj = activeRec;
      activeRec = null;
      try { if (obj.mr && obj.mr.state !== 'inactive') obj.mr.stop(); } catch (e) { /* ignore */ }
    }
    state.recFrames = [];
  }

  function handleCameraError(err) {
    state.starting = false;
    state.switching = false;
    state.cameraReady = false;
    discardRecording();
    stopLoops();
    stopStreamInternal();
    finder.reset();
    state.locked = false;
    resetSamplingState();
    if (state.phase !== 'idle') setPhase('idle');
    updateActionButtons();
    var info = cameraErrorInfo(err);
    resetStartCopy();
    el.startTitle.textContent = info.title;
    el.startDesc.textContent = info.desc;
    setStartMessage(info.msg, false);
    if (info.name === 'insecure') {
      setStartButton('error', '无法开启');
      el.startBtn.hidden = true;
    } else {
      setStartButton('error', '重新尝试');
      el.startBtn.hidden = false;
    }
    showStartScreen();
    updateStatus();
  }

  function stopStreamInternal() {
    if (state.track && state._onEnded) {
      try { state.track.removeEventListener('ended', state._onEnded); } catch (e) { /* ignore */ }
    }
    state._onEnded = null;
    if (state.track) {
      try { state.track.onended = null; } catch (e) { /* ignore */ }
    }
    if (state.stream) {
      state.stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) { /* ignore */ } });
    }
    state.stream = null;
    state.track = null;
    state.cameraReady = false;
    state.torchAvailable = false;
    state.torchOn = false;
    if (el.torchBtn) { el.torchBtn.classList.remove('is-on'); el.torchBtn.hidden = true; }
    el.flipBtn.hidden = true;
    try { el.video.pause(); } catch (e) { /* ignore */ }
    el.video.srcObject = null;
    el.stage.classList.remove('camera-on', 'mirror');
  }

  function waitForVideo(gen) {
    return new Promise(function (resolve, reject) {
      var t0 = performance.now();
      (function check() {
        if (gen !== state.camGen) return resolve(false);
        if (el.video.readyState >= 2 && el.video.videoWidth > 0 && el.video.videoHeight > 0) return resolve(true);
        if (performance.now() - t0 > 6000) return reject({ name: 'TimeoutError' });
        setTimeout(check, 35);
      })();
    });
  }

  function applyTrackSettings(track, settingsObj, opts) {
    var detected = settingsObj && settingsObj.facingMode;
    var wanted = opts && opts.facing;
    if (detected === 'user' || detected === 'environment') state.facing = detected;
    else if (wanted === 'user' || wanted === 'environment') state.facing = wanted;
    else if (opts && (opts.flipFrom === 'user' || opts.flipFrom === 'environment')) state.facing = opts.flipFrom === 'user' ? 'environment' : 'user';
    else state.facing = 'user';
    state.mirror = state.facing === 'user';
    if (settingsObj && settingsObj.deviceId) state.currentDeviceId = settingsObj.deviceId;
    var caps = null;
    try { caps = track.getCapabilities ? track.getCapabilities() : null; } catch (e) { caps = null; }
    state.torchAvailable = !!(caps && caps.torch);
    var fr = settingsObj && settingsObj.frameRate;
    if (typeof fr === 'number' && fr > 0) state.actualFps = Math.round(fr);
    else state.actualFps = settings.fps;
  }

  function bindTrackEnded(track) {
    state._onEnded = function () {
      if (state.track !== track) return;
      if (!track || track.readyState !== 'ended') return;
      onCameraLost();
    };
    try { track.addEventListener('ended', state._onEnded); } catch (e) { /* ignore */ }
  }

  function onCameraLost() {
    if (state.starting) return;
    state.camGen++;
    state.switching = false;
    state.cameraReady = false;
    discardRecording();
    stopLoops();
    stopStreamInternal();
    finder.reset();
    state.locked = false;
    resetSamplingState();
    if (state.phase !== 'idle') setPhase('idle');
    clearOverlayCanvas();
    updateActionButtons();
    resetStartCopy();
    el.startTitle.textContent = '摄像头已断开';
    el.startDesc.textContent = '摄像头连接中断，可能被系统或其他应用收回。';
    setStartButton('error', '重新连接');
    setStartMessage('点击下方按钮重新开启摄像头；如果多次失败，请检查浏览器的摄像头权限。', false);
    showStartScreen();
    updateStatus();
  }

  function updateActionButtons() {
    el.flipBtn.hidden = !state.cameraReady;
    el.flipBtn.disabled = (state.phase !== 'idle') || !state.cameraReady;
    if (el.torchBtn) el.torchBtn.hidden = !(state.cameraReady && state.torchAvailable);
    el.startBtn.hidden = false;
  }

  async function startCamera(opts) {
    opts = opts || {};
    if (state.starting) return false;
    if (state.phase !== 'idle') return false;
    var wasReady = state.cameraReady;
    state.starting = true;
    if (opts.isSwitch) state.switching = true;
    if (wasReady) {
      updateStatus();
    } else {
      resetStartCopy();
      setStartMessage('', false);
      setStartButton('loading', '正在开启摄像头…');
      showStartScreen();
    }
    var gen = ++state.camGen;
    stopLoops();
    stopStreamInternal();
    state.locked = false;
    resetSamplingState();
    var requestedFacing = opts.facing || settings.facing || 'user';
    var wantFps = settings.fps || 60;

    try {
      if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw { name: 'InsecureContext' };
      }
      var baseVideo = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: wantFps } };
      var constraints;
      if (opts.deviceId) {
        constraints = { audio: false, video: Object.assign({ deviceId: { exact: opts.deviceId } }, baseVideo) };
      } else {
        constraints = { audio: false, video: Object.assign({ facingMode: { ideal: requestedFacing } }, baseVideo) };
      }
      var stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        var n = err && err.name;
        if (!opts.deviceId && !opts.noFallback && (n === 'OverconstrainedError' || n === 'NotFoundError' || n === 'TypeError')) {
          stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
        } else {
          throw err;
        }
      }
      if (gen !== state.camGen) {
        stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) { /* ignore */ } });
        return false;
      }
      var track = stream.getVideoTracks()[0];
      if (!track) {
        stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) { /* ignore */ } });
        throw { name: 'NotFoundError' };
      }
      state.stream = stream;
      state.track = track;
      el.video.srcObject = stream;
      try { await el.video.play(); } catch (e) { /* muted autoplay; ignore */ }
      var ok = await waitForVideo(gen);
      if (!ok || gen !== state.camGen) {
        if (gen === state.camGen) stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) { /* ignore */ } });
        return false;
      }
      try { await track.applyConstraints({ frameRate: { ideal: wantFps } }); } catch (e) { /* not supported; ignore */ }
      var ts = {};
      try { ts = track.getSettings ? track.getSettings() : {}; } catch (e) { ts = {}; }
      applyTrackSettings(track, ts, opts);
      try {
        var all = await navigator.mediaDevices.enumerateDevices();
        state.devices = all.filter(function (d) { return d.kind === 'videoinput'; });
      } catch (e) { state.devices = state.currentDeviceId ? [{ kind: 'videoinput', deviceId: state.currentDeviceId }] : []; }
      if (state.devices.length === 0) state.devices = [{ kind: 'videoinput', deviceId: state.currentDeviceId || '' }];

      state.vw = el.video.videoWidth;
      state.vh = el.video.videoHeight;
      state.cameraReady = true;
      state.starting = false;
      state.switching = false;
      el.stage.classList.add('camera-on');
      el.stage.classList.toggle('mirror', state.mirror);
      finder.reset();
      resetSamplingState();
      bindTrackEnded(track);
      overlaySize.w = 0;
      resizeOverlay();
      hideStartScreen();
      updateActionButtons();
      updateStatus();
      applyPhaseCopy();
      startLoops();
      return true;
    } catch (err) {
      if (gen !== state.camGen) return false;
      handleCameraError(err);
      return false;
    }
  }

  function attemptAutoStart() {
    if (state.autoTried) return;
    state.autoTried = true;
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      handleCameraError({ name: 'InsecureContext' });
      return;
    }
    startCamera({ facing: settings.facing });
  }

  async function flipCamera() {
    if (state.starting || !state.cameraReady) return;
    if (state.phase !== 'idle') { showToast('正在录制，先结束本次复原'); return; }
    var inputs = state.devices.filter(function (d) { return d.kind === 'videoinput'; });
    if (inputs.length < 2) {
      showToast('未发现其他摄像头');
      return;
    }
    var prev = { deviceId: state.currentDeviceId, facing: state.facing };
    var curIdx = -1;
    for (var i = 0; i < inputs.length; i++) {
      if (inputs[i].deviceId === prev.deviceId) { curIdx = i; break; }
    }
    var next = inputs[(curIdx + 1) % inputs.length];
    var ok = await startCamera({ deviceId: next.deviceId, flipFrom: prev.facing, isSwitch: true });
    if (!ok) {
      showToast('切换失败，正在恢复原摄像头…', 1600);
      var restored = await startCamera(prev.deviceId ? { deviceId: prev.deviceId, facing: prev.facing } : { facing: prev.facing });
      if (restored) {
        hideStartScreen();
        showToast('已恢复原摄像头');
      }
    } else {
      showToast(state.facing === 'user' ? '已切换到前置摄像头' : '已切换到后置摄像头', 1300);
    }
  }

  async function toggleTorch() {
    if (!state.track || !state.torchAvailable) return;
    var next = !state.torchOn;
    try {
      await state.track.applyConstraints({ advanced: [{ torch: next }] });
      state.torchOn = next;
      if (el.torchBtn) el.torchBtn.classList.toggle('is-on', next);
      showToast(next ? '补光灯已开启' : '补光灯已关闭', 1200);
    } catch (e) {
      state.torchAvailable = false;
      if (el.torchBtn) el.torchBtn.hidden = true;
      showToast('当前设备不支持调节补光灯');
    }
  }

  /* ------------------------------------------------------------------ *
   *  Detection loop
   * ------------------------------------------------------------------ */

  function applyDetection(res) {
    var wasLocked = state.locked;
    state.locked = !!res.locked;
    if (wasLocked && !res.locked) {
      // keep sampling on the last known box for a short while (getSampleRect handles expiry)
    }
    updateStatus();
  }

  function startDetectionLoop(gen) {
    var token = ++detectToken;
    clearTimeout(detectTimer);
    startHandLoop(gen);
    var workerMode = finder.mode === 'worker';
    (function tick() {
      if (token !== detectToken || gen !== state.loopGen || !state.running || !state.cameraReady || state.tab !== 'timer') return;
      var t0 = performance.now();
      var run = state.modelState === 'ready' && el.video.readyState >= 2;
      var p = run ? finder.detectOnce(el.video, t0).then(function (res) {
        if (token !== detectToken || gen !== state.loopGen || !state.running) return;
        applyDetection(res);
      }).catch(function (err) {
        if (token !== detectToken || gen !== state.loopGen) return;
        console.warn('[CubeTPS] detect failed', err);
        if (state.modelState !== 'error') {
          state.modelState = 'error';
          state.modelError = (err && err.message) || '推理失败';
          updateStatus();
          showToast('识别线程异常：' + state.modelError, 3200);
        }
      }) : Promise.resolve();
      p.then(function () {
        if (token !== detectToken || gen !== state.loopGen || !state.running || state.tab !== 'timer') return;
        var elapsed = performance.now() - t0;
        var target = finder.track ? (workerMode ? 90 : 420) : (workerMode ? 110 : 420);
        detectTimer = setTimeout(tick, Math.max(20, target - elapsed));
      });
    })();
  }

  function pauseDetectionLoop() {
    detectToken++;
    clearTimeout(detectTimer);
    detectTimer = 0;
    pauseHandLoop();
  }

  /* ------------------------------------------------------------------ *
   *  Frame sampling (motion + solve recording buffer)
   * ------------------------------------------------------------------ */

  var sampleCanvas = null, sampleCtx = null;
  var prevSampleData = null, prevSampleT = 0;
  var dtHist = [];
  var rawHist = [];
  var ring = [];
  var idleScores = [];
  var idleFloor = 0.9;
  var idleP90 = 1.0;
  var lastBBox = null, lastBBoxAt = 0;
  var runFloor = 0.9, runPeak = 0, lastActiveT = 0;
  var scoreLog = [];

  function resetSamplingState() {
    prevSampleData = null;
    prevSampleT = 0;
    dtHist = [];
    rawHist = [];
    ring = [];
    idleScores = [];
    idleFloor = 0.9;
    idleP90 = 1.0;
    lastBBox = null;
    lastBBoxAt = 0;
    runFloor = 0.9;
    runPeak = 0;
    lastActiveT = 0;
  }

  function medianDt() {
    if (!dtHist.length) return 33;
    var a = dtHist.slice().sort(numCmp);
    return a[a.length >> 1];
  }

  function recentRawAvg(n) {
    var sum = 0, c = 0;
    for (var i = rawHist.length - 1; i >= 0 && c < n; i--) {
      if (rawHist[i].valid) { sum += rawHist[i].raw; c++; }
    }
    return c ? sum / c : 0;
  }

  function getSampleRect(now) {
    var track = finder.track;
    if (track) { lastBBox = track.bbox; lastBBoxAt = now; }
    else if (!lastBBox || now - lastBBoxAt > 1800) return null;
    var b = lastBBox;
    var vw = state.vw, vh = state.vh;
    if (!vw || !vh) return null;
    var bw = (b.x1 - b.x0) * vw, bh = (b.y1 - b.y0) * vh;
    var padX = bw * 0.08, padY = bh * 0.08;
    var sx = Math.max(0, Math.floor(b.x0 * vw - padX));
    var sy = Math.max(0, Math.floor(b.y0 * vh - padY));
    var sw = Math.min(vw - sx, Math.ceil(bw + padX * 2));
    var sh = Math.min(vh - sy, Math.ceil(bh + padY * 2));
    if (sw < 16 || sh < 16) return null;
    return { sx: sx, sy: sy, sw: sw, sh: sh };
  }

  function appendRecFrame(t, data, rgb, hs) {
    if (state.phase !== 'armed' && state.phase !== 'running') return;
    // remember whether the hand was flat on the table in this frame, so the frames showing
    // the hand leaving / coming back can be dropped before the offline recognition
    var table = !!hs && handOnTable(hs);
    state.recFrames.push({ t: t, data: data, rgb: rgb || null, table: table });
    if (state.recFrames.length > REC_MAX_FRAMES) state.recFrames.shift();
  }

  var rgbCanvas = null, rgbCtx = null;

  function captureColorFrame(rect) {
    if (!rgbCtx) {
      rgbCanvas = document.createElement('canvas');
      rgbCanvas.width = RGB_SIDE; rgbCanvas.height = RGB_SIDE;
      rgbCtx = rgbCanvas.getContext('2d', { willReadFrequently: true });
    }
    rgbCtx.imageSmoothingEnabled = true;
    rgbCtx.imageSmoothingQuality = 'medium';
    try {
      rgbCtx.drawImage(el.video, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, RGB_SIDE, RGB_SIDE);
      var id = rgbCtx.getImageData(0, 0, RGB_SIDE, RGB_SIDE).data;
      var rgb = new Uint8Array(RGB_SIDE * RGB_SIDE * 3);
      for (var i = 0, p = 0; i < RGB_SIDE * RGB_SIDE; i++, p += 4) {
        rgb[i * 3] = id[p]; rgb[i * 3 + 1] = id[p + 1]; rgb[i * 3 + 2] = id[p + 2];
      }
      return rgb;
    } catch (e) { return null; }
  }

  var skinCanvas = null, skinCtx = null;
  // Lower-confidence fallback used only if the palm detector cannot be loaded.
  function sampleSkinHand() {
    if (!el.video || el.video.readyState < 2 || !state.vw || !state.vh) return null;
    if (!skinCtx) {
      skinCanvas = document.createElement('canvas');
      skinCanvas.width = 32; skinCanvas.height = 24;
      skinCtx = skinCanvas.getContext('2d', { willReadFrequently: true });
    }
    try {
      skinCtx.drawImage(el.video, 0, 0, state.vw, state.vh, 0, 0, 32, 24);
      var d = skinCtx.getImageData(0, 0, 32, 24).data;
      var hs = V.handStats(d, 32, 24);
      if (hs.hand && hs.box) { hs.confirmed = true; hs.still = true; }
      gesture.lastStats = hs;
      gesture.box = hs.box ? { x0: hs.box.x0, y0: hs.box.y0, x1: hs.box.x1, y1: hs.box.y1 } : null;
      return hs;
    } catch (e) { return null; }
  }

  function sampleFrame(t) {
    if (!state.cameraReady || el.video.readyState < 2) return;
    if (state.phase === 'finishing') return;
    var rect = getSampleRect(t);
    if (!rect) { prevSampleData = null; return; }
    if (!sampleCtx) {
      sampleCanvas = document.createElement('canvas');
      sampleCanvas.width = SIDE;
      sampleCanvas.height = SIDE;
      sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });
    }
    sampleCtx.imageSmoothingEnabled = true;
    sampleCtx.imageSmoothingQuality = 'low';
    try {
      sampleCtx.drawImage(el.video, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, SIDE, SIDE);
    } catch (e) { return; }
    var rgba = sampleCtx.getImageData(0, 0, SIDE, SIDE).data;
    var data = new Uint8Array(NPIX);
    for (var i = 0, p = 0; i < NPIX; i++, p += 4) {
      data[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
    }
    var dt = prevSampleT ? t - prevSampleT : 0;
    var med = medianDt();
    var valid = !!prevSampleData && dt > 0 && dt <= Math.max(80, 3 * med);
    var raw = valid ? V.motionScore(prevSampleData, data, NPIX) : 0;
    prevSampleData = data;
    prevSampleT = t;
    if (dt > 0 && dt < 250) {
      dtHist.push(dt);
      if (dtHist.length > 31) dtHist.shift();
    }
    // colour frame kept for the offline move recognition (only while recording)
    var rgb = null;
    if (state.phase === 'armed' || state.phase === 'running') {
      rgb = captureColorFrame(rect);
      if (state.phase === 'armed') state._prevRgb = rgb;
    }
    ring.push({ t: t, data: data, rgb: rgb, raw: raw, valid: valid });
    if (ring.length > RING_MAX) ring.shift();
    rawHist.push({ t: t, raw: raw, valid: valid });
    if (rawHist.length > 6) rawHist.shift();
    scoreLog.push({ t: t, raw: raw });
    if (scoreLog.length > 900) scoreLog.shift();
    // hand stats come from the dedicated palm detector loop (or skin fallback)
    var hs = null;
    if (state.phase !== 'finishing') hs = state.skinFallback ? sampleSkinHand() : gesture.lastStats;
    onSample(t, raw, valid, data, hs, rgb);
  }

  function setHandReady(ready) {
    if (state.handReady === ready) return;
    state.handReady = ready;
    if (state.phase === 'idle') applyPhaseCopy();
  }

  function onSample(t, raw, valid, data, hs, rgb) {
    var phase = state.phase;

    if (phase === 'idle' || phase === 'armed') {
      if (valid) {
        if (idleScores.length < 12 || raw <= idleFloor + 2.5) {
          idleScores.push(raw);
          if (idleScores.length > 48) idleScores.shift();
          if (idleScores.length >= 10) {
            var idleSorted = idleScores.slice().sort(numCmp);
            idleFloor = quantileSorted(idleSorted, 0.55);
            idleP90 = quantileSorted(idleSorted, 0.9);
          } else {
            idleFloor = idleScores.reduce(function (a, b) { return a + b; }, 0) / idleScores.length;
            idleP90 = idleFloor * 1.5;
          }
        }
      }
      if (phase === 'armed') appendRecFrame(t, data, rgb, hs);
      // ---- hand-on-table gesture: flat on table >= 3 s, then lifted -> start ----
      // Always advance the gesture state machine, including when the hand disappeared
      // (hs === null). Skipping the null case meant lifting the hand never started the timer.
      updateGestureIdle(t, hs);
      return;
    }

    if (phase === 'running') {
      appendRecFrame(t, data, rgb, hs);
      if (raw > runPeak) runPeak = raw;
      var recent = recentRawAvg(4);
      var endThr = runFloor + clamp(0.18 * (runPeak - runFloor), 1.0, 3.0);
      if (recent >= endThr) lastActiveT = t;
      // hand back on the table -> stop the timer
      if (hs) {
        var onTable = handOnTable(hs);
        if (onTable) {
          if (!gesture.backSince) gesture.backSince = t;
          if (t - gesture.backSince >= 120 && t - state.runStartT >= 350) { finishSolve(false); return; }
        } else gesture.backSince = 0;
      }
      // fallback: no motion for a while (hand never came back)
      if (t - state.runStartT >= 900 && t - lastActiveT >= 2400) {
        finishSolve(true);
      }
    }
  }

  function handOnTable(hs) {
    if (state.skinFallback) return !!(hs && hs.hand && hs.box);
    // A real palm detected by the neural palm detector, resting still and not covering
    // the cube. Faces and warm backgrounds can never satisfy this condition.
    if (!hs || !hs.hand || !hs.box || !hs.still || !hs.confirmed) return false;
    var b = hs.box;
    // Weak detections in the upper half are face / ear fragments, not a hand on the desk.
    var cy = (b.y0 + b.y1) / 2;
    if (cy < 0.48 && (hs.score || 0) < 0.75) return false;
    var area = (b.x1 - b.x0) * (b.y1 - b.y0);
    if (area < 0.004) return false;
    var cb = finder.track && finder.track.bbox;
    if (cb) {
      // Only the central part of the cube counts as "being turned". The tracker's
      // bounding box can be generous, so a hand resting beside the cube must still pass.
      var ccx = (cb.x0 + cb.x1) / 2, ccy = (cb.y0 + cb.y1) / 2;
      var cw = cb.x1 - cb.x0, ch = cb.y1 - cb.y0;
      var kx0 = ccx - cw * 0.28, ky0 = ccy - ch * 0.28;
      var kx1 = ccx + cw * 0.28, ky1 = ccy + ch * 0.28;
      var ix = Math.max(0, Math.min(b.x1, kx1) - Math.max(b.x0, kx0));
      var iy = Math.max(0, Math.min(b.y1, ky1) - Math.max(b.y0, ky0));
      if (ix * iy / Math.max(1e-6, area) > 0.45) return false;
    }
    return true;
  }

  function updateGestureIdle(t, hs) {
    var on = handOnTable(hs);
    if (!on) {
      if (gesture.present) {
        // require the hand to stay away for a few frames before starting, so a single
        // dropped detection or small jitter cannot accidentally start the timer
        if (!gesture.awaySince) gesture.awaySince = t;
        if (t - gesture.awaySince >= 160) {
          var held = t - gesture.since;
          gesture.present = false;
          gesture.backSince = 0;
          gesture.awaySince = 0;
          if (held >= GESTURE_HOLD_MS && state.phase === 'idle' && !state.sheetOpen && state.modelState === 'ready') {
            setHandReady(false);
            startSolveOnset(t);
            return;
          }
          setHandReady(false);
        }
      }
      return;
    }
    gesture.awaySince = 0;
    if (!gesture.present) {
      gesture.present = true;
      gesture.since = t;
      setHandReady(false);
    } else if (!gesture.ready && t - gesture.since >= GESTURE_HOLD_MS) {
      gesture.ready = true;
      setHandReady(true);
      if (navigator.vibrate && IS_MOBILE) { try { navigator.vibrate(18); } catch (e) { /* ignore */ } }
    }
  }

  /* ------------------------------------------------------------------ *
   *  Recording (MediaRecorder on the camera stream)
   * ------------------------------------------------------------------ */

  var activeRec = null;

  function pickRecMime() {
    if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') return '';
    var list = [
      'video/mp4;codecs=avc1.42E01E',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm'
    ];
    for (var i = 0; i < list.length; i++) {
      try { if (MediaRecorder.isTypeSupported(list[i])) return list[i]; } catch (e) { /* ignore */ }
    }
    return '';
  }

  function beginRecording() {
    if (activeRec) { try { if (activeRec.mr && activeRec.mr.state !== 'inactive') activeRec.mr.stop(); } catch (e) { /* ignore */ } }
    activeRec = null;
    if (!state.stream || typeof MediaRecorder === 'undefined') return;
    try {
      var mime = pickRecMime();
      var opts = { videoBitsPerSecond: 2500000 };
      if (mime) opts.mimeType = mime;
      var mr = new MediaRecorder(state.stream, opts);
      var obj = { mr: mr, chunks: [], mime: mr.mimeType || mime || 'video/webm', startPerf: performance.now() };
      mr.ondataavailable = function (e) { if (e.data && e.data.size) obj.chunks.push(e.data); };
      mr.onerror = function (ev) { console.warn('[CubeTPS] recorder error', ev && ev.error); };
      mr.start(1000);
      obj.mime = mr.mimeType || obj.mime;
      activeRec = obj;
    } catch (err) {
      console.warn('[CubeTPS] MediaRecorder unavailable', err);
      activeRec = null;
    }
  }

  function stopRecorder(obj, keep) {
    return new Promise(function (resolve) {
      if (!obj) { resolve(null); return; }
      var mr = obj.mr;
      var done = false;
      function finish() {
        if (done) return;
        done = true;
        var blob = null;
        if (keep && obj.chunks.length) {
          try { blob = new Blob(obj.chunks, { type: obj.mime || 'video/webm' }); } catch (e) { blob = null; }
        }
        obj.chunks = [];
        resolve(blob && blob.size > 0 ? blob : null);
      }
      if (!mr || mr.state === 'inactive') { finish(); return; }
      mr.onstop = finish;
      mr.onerror = finish;
      setTimeout(finish, 2500);
      try { mr.stop(); } catch (e) { finish(); }
    });
  }

  /* ------------------------------------------------------------------ *
   *  Solve phase actions
   * ------------------------------------------------------------------ */

  function resetRecFrames() {
    state.recFrames = [];
    state.sheetOpen = false;
  }

  function armManual() {
    if (state.phase !== 'idle') return;
    if (!state.cameraReady) { showToast('请先开启摄像头'); return; }
    if (state.modelState !== 'ready') {
      showToast(state.modelState === 'error' ? '视觉模型还没加载好，正在重试…' : '视觉模型加载中，请稍候');
      return;
    }
    hideResultSheet();
    resetRecFrames();
    beginRecording();
    setPhase('armed');
  }

  function cancelArmed() {
    if (state.phase !== 'armed') return;
    var obj = activeRec;
    activeRec = null;
    if (obj) stopRecorder(obj, false);
    state.recFrames = [];
    setPhase('idle');
    showToast('已取消', 1200);
  }

  function startSolveOnset(t) {
    if (state.phase === 'idle') {
      // gesture start: begin recording now, keep the last ~0.6 s of frames as pre-roll
      var pre = [];
      for (var i = 0; i < ring.length; i++) {
        var f = ring[i];
        if (f.t >= t - 600 && f.t < t && f.rgb) pre.push({ t: f.t, data: f.data, rgb: f.rgb });
      }
      resetRecFrames();
      state.recFrames = pre;
      beginRecording();
    } else if (state.phase !== 'armed') return;
    state.sheetOpen = false;
    state.runStartT = t;
    state.runFloor = idleFloor;
    runPeak = 0;
    lastActiveT = t;
    setPhase('running');
    if (navigator.vibrate && IS_MOBILE) { try { navigator.vibrate(12); } catch (e) { /* ignore */ } }
  }

  function onSolveBtn() {
    if (state.phase === 'idle') armManual();
    else if (state.phase === 'armed') cancelArmed();
    else if (state.phase === 'running') finishSolve(false);
  }

  /* ------------------------------------------------------------------ *
   *  Finish & offline analysis
   * ------------------------------------------------------------------ */

  var lastResult = null;
  var savePromise = null;
  var analysisChain = Promise.resolve();
  var analysisActive = false;

  function yieldToUI() {
    return new Promise(function (r) { setTimeout(r, 0); });
  }

  async function finishSolve(auto) {
    if (state.phase !== 'running') return;
    var finishT = performance.now();
    state.finishElapsed = Math.max(0, finishT - state.runStartT);
    setPhase('finishing');
    el.resultAnalyzing.hidden = false;
    el.resultBody.hidden = true;
    el.resultSheet.hidden = false;
    var frames = state.recFrames;
    state.recFrames = [];
    var cut = state.runStartT - 500;
    var used = [];
    for (var i = 0; i < frames.length; i++) {
      if (frames[i].t >= cut && frames[i].rgb) used.push({ t: frames[i].t, w: RGB_SIDE, h: RGB_SIDE, data: frames[i].data, rgb: frames[i].rgb, table: !!frames[i].table });
    }
    // drop the frames at the very start / end where the hand is flat on the table
    // (hand leaving after the lift, hand coming back to stop the timer): they cover the cube
    // and would show up as a huge fake "turn" in the motion curve
    (function trimHand() {
      var a = 0, b = used.length - 1;
      while (a <= b && used[a].table) a++;
      while (b >= a && used[b].table) b--;
      if (a > 0 || b < used.length - 1) {
        if (b - a + 1 >= 12) used = used.slice(a, b + 1);
      }
    })();
    gesture.present = false; gesture.ready = false; gesture.backSince = 0; gesture.awaySince = 0; state.handReady = false;
    gesture.hist.length = 0; gesture.votes.length = 0;
    var obj = activeRec;
    activeRec = null;
    var blob = obj ? await stopRecorder(obj, true) : null;
    if (blob && !blob.size) blob = null;

    // Let the "analyzing" state paint before the CPU-heavy work
    await new Promise(function (r) { setTimeout(r, 40); });

    var res;
    try {
      res = V.segmentMoves(used, { sensitivity: settings.sensitivity });
    } catch (err) {
      console.warn('[CubeTPS] segment failed', err);
      res = V.segmentMoves([], {});
    }

    var fpsActual = state.actualFps || settings.fps;
    var rec = null;
    if (res.count > 0) {
      var leadMs = res.startMs - (obj ? obj.startPerf : finishT);
      var id = Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
      rec = {
        id: id,
        v: 3,
        createdAt: Date.now(),
        durationMs: Math.round(res.durationMs),
        count: res.count,
        avgTps: Math.round(res.avgTps * 100) / 100,
        maxTps: res.maxTps,
        maxAt: Math.round(res.maxAt),
        moves: res.moves.map(function (m) { return { t: Math.round(m.t), amp: Math.round((m.amp || 0) * 100) / 100 }; }),
        pauses: {
          totalMs: Math.round(res.pauses.totalMs),
          longestMs: Math.round(res.pauses.longestMs),
          count: res.pauses.count,
          spans: res.pauses.spans.map(function (s) {
            return { from: Math.round(s.from), to: Math.round(s.to), ms: Math.round(s.ms), afterMove: s.afterMove };
          })
        },
        curve: res.curve.map(function (p) { return { t: Math.round(p.t), v: p.v }; }),
        fps: Math.round(fpsActual),
        sensitivity: settings.sensitivity,
        leadMs: Math.round(leadMs),
        hasVideo: !!blob,
        videoMime: blob ? (blob.type || '') : '',
        status: 'analyzing',
        progress: 0,
        analysis: null,
        tokens: null,
        analyzeMs: 0,
        failReason: ''
      };
      savePromise = saveRecord(rec, blob);
      enqueueAnalysis(rec, used, res);
    }
    lastResult = { record: rec, result: res, frames: used.length };
    if (window.__CUBE_DEBUG_FRAMES) lastResult.usedFrames = used;
    showResultCard(rec, res, used.length, !!blob);
  }

  /* ---------- offline move recognition & solution analysis (async, with progress) ---------- */

  function enqueueAnalysis(rec, used, res) {
    analysisActive = true;
    analysisChain = analysisChain.then(function () { return runAnalysis(rec, used, res); }).catch(function (err) {
      console.warn('[CubeTPS] analysis crashed', err);
      rec.status = 'failed';
      rec.failReason = '分析过程出错';
      rec.progress = 1;
      finishAnalysisRecord(rec);
    });
  }

  function cacheRecord(rec) {
    for (var i = 0; i < recordsCache.length; i++) if (recordsCache[i].id === rec.id) { recordsCache[i] = rec; return true; }
    return false;
  }

  function publishProgress(rec, progress) {
    rec.progress = progress;
    cacheRecord(rec);
    if (state.tab === 'review') updateProgressDom(rec);
  }

  async function finishAnalysisRecord(rec) {
    try { await dbPutSolve(rec); } catch (e) { /* ignore */ }
    cacheRecord(rec);
    if (state.tab === 'review' && el.reviewListPage && !el.reviewListPage.hidden) {
      await refreshReview();
    }
    if (currentDetail && currentDetail.id === rec.id && !el.reviewDetailPage.hidden) {
      openDetail(rec);
    }
    var pending = recordsCache.some(function (r) { return r.status === 'analyzing'; });
    analysisActive = pending;
  }

  async function runAnalysis(rec, used, res) {
    var t0 = performance.now();
    var c0 = performance.now();
    var fps = rec.fps || 45;
    var absMoves = res.moves.map(function (m) { return { t: m.t + res.startMs, amp: m.amp }; });
    var ctx = V.prepareRecognition(used, absMoves, res.durationMs, { fps: fps });
    var recs = [];
    var n = absMoves.length;
    publishProgress(rec, 4);
    await yieldToUI();
    // test hook: lets the progress / locked-item UI be inspected in a deterministic way
    while (state._holdAnalysis) await new Promise(function (r) { setTimeout(r, 30); });
    if (ctx) {
      for (var i = 0; i < n; i++) {
        var r;
        try { r = V.recognizeMoveAt(ctx, i, false); } catch (e) { r = { token: null, conf: 0, kind: 'none', agree: 0, votes: [], changed: 0 }; }
        recs.push(r);
        rec.recognition = recs;
        publishProgress(rec, 4 + Math.round(72 * (i + 1) / n));
        await yieldToUI();
      }
    }
    // ---- assemble the recognised token sequence --------------------------------
    // A move can be ambiguous with only three visible faces (e.g. R vs R' vs R2);
    // recogniseMoveAt returns a ranked candidate list. Try the obvious reading first,
    // then search the small space of close alternatives for a sequence that solves the cube.
    var L = window.CubeLib;
    function tokenVariants(tok) {
      var m = /^([A-Za-z])(['2]?)$/.exec(tok);
      if (!m) return [tok];
      var f = m[1], out = [tok], sufs = ['', "'", '2'];
      for (var k = 0; k < sufs.length; k++) { var v = f + sufs[k]; if (out.indexOf(v) < 0) out.push(v); }
      return out;
    }
    function evalSolution(tokArr, tArr) {
      if (!L || !tokArr.length) return null;
      var method = tokArr.some(function (t) { return /^[MES]/.test(t); }) ? 'Roux' : 'CFOP';
      var a = L.analyzeSolution(tokArr, tArr, { method: method });
      if (!a) return null;
      var empty = a.steps.some(function (st) { return st.count === 0; });
      if (empty || !a.solvedOk) {
        var b = L.analyzeSolution(tokArr, tArr, { method: a.method === 'CFOP' ? 'Roux' : 'CFOP' });
        if (b) {
          var bEmpty = b.steps.some(function (st) { return st.count === 0; });
          if (!bEmpty && (b.solvedOk || !a.solvedOk)) return b;
        }
      }
      return a;
    }
    // Event list: skip no-op events (crop jitter) and fold over-split bursts back into one move.
    // Readings are compared by the decoded 3-face views, not by frame index, because the same
    // cube state is often picked on slightly different frames of the same stable stretch.
    function viewClose(a, b) {
      if (!a || !b || a.length !== b.length) return false;
      var diff = 0, known = 0;
      for (var k = 0; k < a.length; k++) {
        if (a.charAt(k) === '?') continue;
        known++;
        if (a.charAt(k) !== b.charAt(k)) diff++;
      }
      return known >= 18 && diff <= 2;
    }
    function betterRec(a, b) {
      if (!a) return true;
      if (!a.token && b.token) return true;
      if (a.token && !b.token) return false;
      return (b.conf || 0) > (a.conf || 0) + 0.05;
    }
    var evs = [];
    for (i = 0; i < recs.length; i++) {
      var rr0 = recs[i];
      if (!rr0 || rr0.noop) continue;
      var mergedDone = false;
      while (evs.length) {
        var lastEv = evs[evs.length - 1];
        var pv = lastEv.r;
        // the very same turn detected twice: both events end on the same cube state
        if (viewClose(pv.vA, rr0.vA)) {
          if (betterRec(pv, rr0)) lastEv.r = rr0;
          mergedDone = true;
          break;
        }
        // normal chain: this event starts where the previous one ended
        if (viewClose(pv.vA, rr0.vB)) {
          // if one of the two readings is unresolved the boundary snapshot may be a mid-turn
          // frame: then the two events are really a single turn split in half
          if (pv.token && rr0.token) break;
          if (!pv.vB || !rr0.vA) break;
          var sp1 = null;
          try { sp1 = V.recognizeSpan ? V.recognizeSpan(ctx, pv.before, rr0.after) : null; } catch (e5) { sp1 = null; }
          if (sp1 && sp1.token && (sp1.conf || 0) >= 0.9 && (sp1.changed || 0) >= 5) {
            sp1.noop = false;
            lastEv.r = sp1;
            mergedDone = true;
          }
          break;
        }
        // boundary snapshots disagree (mid-turn frame picked, or one turn split in half):
        // try the whole span from the previous start state to this end state as a single turn
        if (!pv.vA || !rr0.vB) break; // nothing readable to compare: keep both events
        // the previous reading is a complete turn: try the span after it as the missing turn
        var sp = null;
        try { sp = V.recognizeSpan ? V.recognizeSpan(ctx, pv.after, rr0.after) : null; } catch (e4) { sp = null; }
        if (sp && sp.token && (sp.conf || 0) >= 0.9 && (sp.changed || 0) >= 5) {
          sp.noop = false;
          evs.push({ mi: i, r: sp });
          mergedDone = true;
        } else if (!pv.token) {
          // the previous event itself was unresolved: try to read the whole span as one turn
          var sp2 = null;
          try { sp2 = V.recognizeSpan ? V.recognizeSpan(ctx, pv.before, rr0.after) : null; } catch (e6) { sp2 = null; }
          if (sp2 && sp2.token && (sp2.conf || 0) >= 0.9 && (sp2.changed || 0) >= 5) {
            sp2.noop = false;
            sp2.before = pv.before;
            lastEv.r = sp2;
            mergedDone = true;
          }
        }
        break;
      }
      if (mergedDone) continue;
      evs.push({ mi: i, r: rr0 });
    }
    // what the camera actually saw at the start / end of the solve — used to verify that the
    // recognised formula really takes the observed start cube to a solved cube
    var startView = null, endView = null;
    for (i = 0; i < evs.length; i++) {
      var vx = evs[i].r;
      if (vx.vB && !startView) startView = vx.vB;
      if (vx.vA) endView = vx.vA;
    }
    function isSolvedView(v) {
      if (!v || v.length < 27) return true; // unreadable end state: cannot disprove
      var cols = [];
      for (var f = 0; f < 3; f++) {
        var c0 = v.charAt(f * 9);
        if (c0 === '?') return true;
        for (var k = 1; k < 9; k++) if (v.charAt(f * 9 + k) !== c0) return false;
        cols.push(c0);
      }
      return cols[0] !== cols[1] && cols[1] !== cols[2] && cols[0] !== cols[2];
    }
    function viewMatchesState(v, state) {
      if (!v || !state) return true;
      var bad = 0, known = 0;
      for (var k = 0; k < 27; k++) {
        var ch = v.charAt(k);
        if (ch === '?') continue;
        known++;
        if (ch !== state.charAt(k)) bad++;
      }
      return known < 18 ? true : bad <= 1;
    }
    function solveWith(evsIn) {
      var slots = [], missing = 0, nulls = 0;
      for (var si0 = 0; si0 < evsIn.length; si0++) {
        var rr = evsIn[si0].r;
        var cc = rr.cands || [];
        var slot = { t: Math.round(absMoves[evsIn[si0].mi].t - res.startMs), token: rr.token || null, opts: null, score: 1 };
        if (!rr.token) {
          nulls++;
          if (cc.length && cc[0].score >= 0.9) {
            slot.token = cc[0].token; slot.score = cc[0].score; slot.opts = tokenVariants(cc[0].token); slot.guess = true;
          } else {
            slot.missing = true; missing++;
          }
        } else if (cc.length > 1 && cc[1].score >= 0.9 && cc[1].score >= (cc[0].score || 1) - 0.08) {
          slot.opts = tokenVariants(rr.token);
        }
        slots.push(slot);
      }
      var tokenAt = [];
      for (var ti0 = 0; ti0 < slots.length; ti0++) if (!slots[ti0].missing) tokenAt.push(ti0);
      function buildSeq(choices, indices) {
        var tk = [], tm = [];
        for (var q = 0; q < indices.length; q++) {
          var si = indices[q];
          tk.push(choices[si]); tm.push(slots[si].t);
        }
        return { tokens: tk, times: tm };
      }
      var sol = null, solved = false, failReason = '', finalTokens = null, finalTimes = null;
      if (!L) {
        failReason = '缺少公式分析模块';
      } else if (missing > 0) {
        failReason = '有 ' + nulls + ' 步没能识别出招式';
      } else {
        var baseChoices = tokenAt.map(function (si) { return slots[si].token; });
        var amb = [];
        for (var ai = 0; ai < tokenAt.length; ai++) {
          var sl = slots[tokenAt[ai]];
          if (sl.opts && sl.opts.length > 1) amb.push(ai);
        }
        // keep the search space bounded
        while (amb.length > 5) amb.pop();
        function choiceScore(indices, choices) {
          var sc = 0;
          for (var q = 0; q < indices.length; q++) {
            var sl2 = slots[indices[q]];
            var tok2 = choices[q];
            if (sl2.token === tok2) sc += (sl2.score || 1);
            else sc += tok2 === (sl2.opts && sl2.opts[1]) ? (sl2.guess ? sl2.score * 0.85 : 0.8) : (sl2.guess ? sl2.score * 0.7 : 0.7);
          }
          return sc;
        }
        var bestSol = null, bestScore = -1, bestChoices = null, bestValid = false;
        // primary reading first
        function evaluate(choices) {
          var seq = buildSeq(choices, tokenAt);
          var a = null;
          try { a = evalSolution(seq.tokens, seq.times); } catch (e) { a = null; }
          if (a && a.solvedOk) {
            var realOk = isSolvedView(endView) && viewMatchesState(startView, a.scrambleState);
            var sc = choiceScore(tokenAt, choices);
            if (realOk) {
              if (sc > bestScore) { bestScore = sc; bestSol = a; bestChoices = choices.slice(); bestValid = true; }
              return true;
            }
            if (!bestSol) { bestSol = a; bestChoices = choices.slice(); }
            return false;
          }
          if (a && !bestSol) { bestSol = a; bestChoices = choices.slice(); }
          return false;
        }
        if (evaluate(baseChoices)) {
          solved = true;
        } else {
          // enumerate alternatives for ambiguous slots (bounded product <= 81)
          var combos = 0, total = 1;
          for (var aj = 0; aj < amb.length; aj++) total *= slots[tokenAt[amb[aj]]].opts.length;
          while (total > 81 && amb.length) { amb.pop(); total = 1; for (aj = 0; aj < amb.length; aj++) total *= slots[tokenAt[amb[aj]]].opts.length; }
          (function search(depth, choices) {
            if (combos > 96) return;
            if (depth === amb.length) {
              combos++;
              evaluate(choices);
              return;
            }
            var pos = amb[depth];
            var op = slots[tokenAt[pos]].opts;
            for (var oj = 0; oj < op.length; oj++) {
              var ptr = choices.slice();
              ptr[pos] = op[oj];
              search(depth + 1, ptr);
            }
          })(0, baseChoices);
          if (bestSol && bestSol.solvedOk && bestValid) solved = true;
        }
        if (bestSol) {
          sol = bestSol;
          solved = !!(sol.solvedOk && bestValid);
          finalTokens = bestChoices;
          finalTimes = [];
          for (var fi0 = 0; fi0 < tokenAt.length; fi0++) finalTimes.push(slots[tokenAt[fi0]].t);
          if (!solved) failReason = '识别出的公式无法完整复原魔方';
        } else {
          failReason = nulls > 0 ? ('有 ' + nulls + ' 步没能识别出招式') : '没有识别出有效招式';
        }
      }
      return { sol: sol, solved: solved, failReason: failReason, finalTokens: finalTokens, finalTimes: finalTimes, evs: evsIn, slots: slots, missing: missing, nulls: nulls, tokenAt: tokenAt };
    }
    var attempt = solveWith(evs);
    // an event that yields no readable turn at all is most likely noise (a split burst tail or
    // crop jitter): if dropping such events leaves a formula that solves the cube seen on
    // camera, adopt that reading
    if (!attempt.solved && attempt.missing > 0) {
      var keptEvs = [];
      for (i = 0; i < evs.length; i++) if (!attempt.slots[i].missing) keptEvs.push(evs[i]);
      if (keptEvs.length && keptEvs.length < evs.length) {
        var retry = solveWith(keptEvs);
        if (retry.solved) { attempt = retry; evs = keptEvs; }
      }
    }
    var sol = attempt.sol, solved = attempt.solved, failReason = attempt.failReason;
    var finalTokens = attempt.finalTokens, finalTimes = attempt.finalTimes;
    var slots = attempt.slots, tokenAt = attempt.tokenAt;
    var missing = attempt.missing, nulls = attempt.nulls;
    // recount the move count / TPS when noise events were merged away
    if (evs.length && evs.length < absMoves.length && V.summarizeEvents) {
      try {
        var evAbs = evs.map(function (e) { return { t: absMoves[e.mi].t, amp: absMoves[e.mi].amp }; });
        var medDt = 1000 / fps;
        var lastT = (used && used.length) ? used[used.length - 1].t : evAbs[evAbs.length - 1].t + medDt;
        var stSum = V.summarizeEvents(evAbs, {
          startMs: Math.max(0, evAbs[0].t - medDt),
          endMs: Math.min(lastT, evAbs[evAbs.length - 1].t + medDt),
          sensitivity: rec.sensitivity, curveStepMs: 100, pauseMs: res.pauseMs
        });
        if (stSum) applyTimingToRecord(rec, stSum);
      } catch (e2) { /* keep the original timing numbers */ }
    }
    var tokens = [], times = [], rots = 0;
    if (solved && finalTokens) {
      tokens = finalTokens.slice();
      times = finalTimes.slice();
      for (i = 0; i < tokens.length; i++) if (/^[xyz]/.test(tokens[i])) rots++;
    } else if (!missing) {
      // keep whatever was read so the detail page can still show a (non-solving) formula
      for (i = 0; i < tokenAt.length; i++) {
        tokens.push(slots[tokenAt[i]].token);
        times.push(slots[tokenAt[i]].t);
        if (/^[xyz]/.test(tokens[tokens.length - 1])) rots++;
      }
    } else {
      for (i = 0; i < tokenAt.length; i++) {
        tokens.push(slots[tokenAt[i]].token);
        times.push(slots[tokenAt[i]].t);
      }
    }
    rec.tokens = tokens.slice();
    if (solved) rec.resolvedTokens = tokens.slice();
    rec.tokenConf = recs.map(function (x) { return x.conf || 0; });
    rec.status = solved ? 'done' : 'failed';
    rec.failReason = solved ? '' : (failReason || '追踪失败');
    if (sol) {
      rec.analysis = {
        method: sol.method,
        bottomFace: sol.bottomFace || null,
        solvedOk: solved,
        hasRotation: !!sol.hasRotation,
        steps: sol.steps,
        scrambleTokens: sol.scrambleTokens,
        scrambleState: sol.scrambleState,
        ollCases: sol.ollCases || [],
        pllCases: sol.pllCases || [],
        tokens: tokens,
        tokenTimes: times,
        timed: sol.timed,
        rotations: rots
      };
    } else {
      rec.analysis = null;
    }
    rec.analyzeMs = Math.round(performance.now() - t0);
    rec.recognizeMs = rec.analyzeMs;
    rec.progress = 1;
    await finishAnalysisRecord(rec);
  }

  async function saveRecord(rec, blob) {
    try {
      await dbPutSolve(rec);
      if (blob) await dbPutVideo(rec.id, blob);
    } catch (e) { console.warn('[CubeTPS] save failed', e); }
    await refreshRecordsCount();
  }

  function setResultNote(text) {
    if (text) { el.resultNote.textContent = text; el.resultNote.hidden = false; }
    else { el.resultNote.textContent = ''; el.resultNote.hidden = true; }
  }

  function fillResultNumbers(rec) {
    el.resultTime.textContent = formatSec(rec.durationMs);
    el.resultSummary.textContent = rec.count + ' 步 · 平均 ' + rec.avgTps.toFixed(1) + ' TPS';
    el.resultMoves.textContent = String(rec.count);
    el.resultAvg.textContent = rec.avgTps.toFixed(1);
    el.resultMax.textContent = String(rec.maxTps);
    el.resultPause.textContent = formatSec(rec.pauses.totalMs);
  }

  // after the recognition merges an over-split motion event, the move count / TPS are recounted
  function applyTimingToRecord(rec, st) {
    rec.count = st.count;
    rec.durationMs = Math.round(st.durationMs);
    rec.avgTps = Math.round(st.avgTps * 100) / 100;
    rec.maxTps = st.maxTps;
    rec.maxAt = Math.round(st.maxAt);
    rec.moves = st.moves.map(function (m) { return { t: Math.round(m.t), amp: Math.round((m.amp || 0) * 100) / 100 }; });
    rec.pauses = {
      totalMs: Math.round(st.pauses.totalMs), longestMs: Math.round(st.pauses.longestMs), count: st.pauses.count,
      spans: st.pauses.spans.map(function (sp) { return { from: Math.round(sp.from), to: Math.round(sp.to), ms: Math.round(sp.ms), afterMove: sp.afterMove }; })
    };
    rec.curve = st.curve.map(function (pt) { return { t: Math.round(pt.t), v: pt.v }; });
    if (lastResult && lastResult.record === rec) {
      var rr = lastResult.result;
      rr.count = st.count; rr.moves = st.moves; rr.durationMs = st.durationMs; rr.startMs = st.startMs; rr.endMs = st.endMs;
      rr.avgTps = st.avgTps; rr.maxTps = st.maxTps; rr.maxAt = st.maxAt; rr.pauses = st.pauses; rr.curve = st.curve;
      if (state.sheetOpen && !el.resultBody.hidden) fillResultNumbers(rec);
    }
  }

  function showResultCard(rec, res, frameCount, hasBlob) {
    el.resultAnalyzing.hidden = true;
    el.resultBody.hidden = false;
    el.resultSheet.hidden = false;
    state.sheetOpen = true;
    var notes = [];
    if (rec) {
      fillResultNumbers(rec);
      el.resultDetailBtn.hidden = false;
      if (el.resultActions) el.resultActions.style.gridTemplateColumns = '';
      if (rec.status === 'analyzing') notes.push('正在离线逐帧识别招式与公式分步，完成后可在「复盘」点开查看。');
      if (rec.fps && rec.fps < 40) notes.push('本次采集约 ' + rec.fps + ' 帧/秒；手速快时可在设置里改回 45 帧或更高。');
      if (!rec.hasVideo) notes.push('这次没有录到可用视频，仅保存了分析数据。');
      setResultNote(notes.join(' '));
    } else {
      el.resultTime.textContent = formatSec(state.finishElapsed);
      el.resultSummary.textContent = '未识别到转动';
      el.resultMoves.textContent = '0';
      el.resultAvg.textContent = '0.0';
      el.resultMax.textContent = '0';
      el.resultPause.textContent = '0.00';
      el.resultDetailBtn.hidden = true;
      if (el.resultActions) el.resultActions.style.gridTemplateColumns = '1fr';
      if (frameCount < 12) notes.push('没有采集到足够的画面帧：请确认魔方已锁定在画面内（顶部提示「魔方已锁定」）再试一次。');
      else notes.push('没有识别到明确的转动：让每次 90° 转动更干脆一些，或到设置里把灵敏度调为「灵敏」。');
      if (!hasBlob) notes.push('这次也没有录到可用视频。');
      setResultNote(notes.join(' '));
    }
    setPhase('idle');
  }

  function hideResultSheet() {
    el.resultSheet.hidden = true;
    el.resultAnalyzing.hidden = false;
    el.resultBody.hidden = true;
  }

  function dismissResult() {
    hideResultSheet();
    state.sheetOpen = false;
    updateTimerDisplay();
  }

  async function openResultDetail() {
    var rec = lastResult && lastResult.record;
    if (!rec) return;
    try { if (savePromise) await savePromise; } catch (e) { /* ignore */ }
    dismissResult();
    switchTab('review');
    await refreshReview();
    var found = null;
    for (var i = 0; i < recordsCache.length; i++) if (recordsCache[i].id === rec.id) { found = recordsCache[i]; break; }
    var target = found || rec;
    if (target.status === 'analyzing') {
      showToast('招式识别还在进行中，列表中可看到进度，完成后才能点开', 1800);
      return;
    }
    openDetail(target);
  }

  /* ------------------------------------------------------------------ *
   *  Review list + detail
   * ------------------------------------------------------------------ */

  var recordsCache = [];
  var currentDetail = null;
  var detailVideoUrl = null;
  var detailRaf = 0;
  var detailCurMs = -1;
  var detailSeq = 0;
  var currentSpeed = 1;
  var skippedLead = false;

  async function refreshReview() {
    recordsCache = await dbGetAllSolves();
    recordsCache.sort(function (a, b) { return b.createdAt - a.createdAt; });
    renderReviewList();
  }

  function renderReviewList() {
    var list = el.reviewList;
    list.innerHTML = '';
    var n = recordsCache.length;
    el.reviewEmpty.hidden = n > 0;
    el.reviewClearBtn.hidden = n === 0;
    el.reviewSub.textContent = n > 0 ? ('共 ' + n + ' 条记录 · 点开可看回放与逐帧分析') : '每次复原的录像与逐帧分析结果';
    for (var i = 0; i < n; i++) list.appendChild(buildSolveItem(recordsCache[i]));
    updateRecordsInfo(n);
  }

  function solveStatusOf(r) {
    if (r.status === 'analyzing') return 'analyzing';
    if (r.status === 'failed') return 'failed';
    if (r.status === 'done') return 'done';
    return 'legacy'; // v2 records: stats only
  }

  function recMethodName(r) {
    return (r.analysis && r.analysis.method) ? r.analysis.method : '';
  }

  function buildSolveItem(r) {
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'solve-item';
    btn.dataset.id = r.id;
    var st = solveStatusOf(r);
    if (st === 'analyzing') btn.classList.add('is-analyzing');
    if (st === 'failed') btn.classList.add('is-failed');
    var avg = (r.avgTps || 0).toFixed(1);
    var pauseTxt = (r.pauses && r.pauses.totalMs > 0) ? ('停顿 ' + formatSec(r.pauses.totalMs) + ' s') : '无停顿';
    var pct = Math.max(0, Math.min(100, Math.round((r.progress || 0) * 100)));
    var statusHtml = '';
    if (st === 'analyzing') {
      statusHtml = '<span class="solve-status is-progress">' +
        '<span class="prog"><i style="width:' + pct + '%"></i></span>' +
        '<span class="prog-txt">识别中 ' + pct + '%</span>' +
        '</span>';
    } else if (st === 'failed') {
      statusHtml = '<span class="solve-status">' +
        '<span class="badge badge-fail">追踪失败</span>' +
        '<span class="badge-sub">' + (r.failReason || '公式未能完整复原') + '</span>' +
        '</span>';
    } else if (st === 'done') {
      var formula = (r.tokens || []).join(' ');
      var shortF = formula.length > 46 ? formula.slice(0, 46) + '…' : formula;
      var stepsTxt = '';
      if (r.analysis && r.analysis.steps) {
        stepsTxt = r.analysis.steps.map(function (x) { return x.name + ' ' + x.count; }).join(' · ');
      }
      statusHtml = '<span class="solve-status">' +
        '<span class="badge badge-ok">' + recMethodName(r) + ' 分步</span>' +
        '<span class="badge-sub">' + escapeHtml(stepsTxt) + '</span>' +
        '<span class="formula-mini">' + escapeHtml(shortF) + '</span>' +
        '</span>';
    } else {
      statusHtml = '<span class="solve-status"><span class="badge-sub">旧版记录（仅 TPS 统计）</span></span>';
    }
    var sideTxt = st === 'analyzing' ? '识别中' : (r.hasVideo ? '回放' : '详情');
    btn.innerHTML =
      '<span class="solve-main">' +
        '<span class="solve-row">' +
          '<span class="solve-time">' + formatSec(r.durationMs) + '<small>s</small></span>' +
          '<span class="solve-side">' +
            '<span>' + formatShortDate(r.createdAt) + '</span>' +
            '<span class="solve-play">' + (st === 'analyzing' ? '' : '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5v13l11-6.5-11-6.5Z"/></svg>') + sideTxt + '</span>' +
          '</span>' +
        '</span>' +
        '<span class="solve-meta">' +
          '<span>' + r.count + ' 步</span>' +
          '<span>平均 <b>' + avg + '</b> TPS</span>' +
          '<span>最高 <b>' + (r.maxTps || 0) + '</b> TPS</span>' +
          '<span>' + pauseTxt + '</span>' +
        '</span>' +
        statusHtml +
      '</span>';
    return btn;
  }

  function escapeHtml(t) {
    return String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function updateProgressDom(rec) {
    var item = el.reviewList.querySelector('.solve-item[data-id="' + rec.id + '"]');
    if (!item) return;
    var pct = Math.max(0, Math.min(100, Math.round((rec.progress || 0) * 100)));
    var fill = item.querySelector('.prog i');
    if (fill) fill.style.width = pct + '%';
    var txt = item.querySelector('.prog-txt');
    if (txt) txt.textContent = '识别中 ' + pct + '%';
  }

  function buildTimelineNote(rec) {
    var moves = rec.moves || [];
    var parts = ['共 ' + rec.count + ' 步'];
    if (moves.length > 1) {
      var avgGap = (moves[moves.length - 1].t - moves[0].t) / (moves.length - 1);
      parts.push('相邻两步平均间隔 ' + Math.round(avgGap) + ' ms');
    }
    if (rec.pauses && rec.pauses.count > 0 && rec.pauses.spans.length) {
      var best = rec.pauses.spans[0];
      for (var i = 1; i < rec.pauses.spans.length; i++) if (rec.pauses.spans[i].ms > best.ms) best = rec.pauses.spans[i];
      parts.push('最长停顿 ' + formatSec(best.ms) + ' s（第 ' + best.afterMove + ' 步之后）');
    } else {
      parts.push('全程没有明显停顿');
    }
    var tip = (rec.tokens && rec.tokens.length) ? '时间线上每一步对应识别出的招式：' + rec.tokens.join(' ') : '时间线上每一根竖线对应一步。';
    return parts.join(' · ') + '。' + tip;
  }

  /* ---------- v3 detail: steps / scramble / 3D replay ---------- */

  var replay = null;        // { timed:[{m,t}], states:[], rots:[], durationMs, tokenTimes:[] }
  var replayRaf = 0;
  var replayPlaying = false;
  var replayCurMs = 0;

  function stopReplayRaf() {
    if (replayRaf) { cancelAnimationFrame(replayRaf); replayRaf = 0; }
  }

  function buildReplay(rec) {
    var an = rec.analysis;
    if (!an || !an.solvedOk || !window.CubeLib || !window.Cube3D) return null;
    var L = window.CubeLib;
    var timed = an.timed || [];
    var states = [an.scrambleState];
    var rots = [window.Cube3D.IDENT];
    var times = [];
    for (var i = 0; i < timed.length; i++) {
      var st = states[states.length - 1];
      var perm = L.MOVE_PERM[timed[i].m];
      states.push(perm ? L.applyPerm(st, perm) : st);
      rots.push(window.Cube3D.rotFromTokens(timed.map(function (x) { return x.m; }), i + 1));
      times.push(Math.round(timed[i].t));
    }
    return { timed: timed, states: states, rots: rots, times: times, durationMs: Math.max(1, rec.durationMs) };
  }

  function replayIndexAt(ms) {
    if (!replay) return 0;
    var idx = 0;
    for (var i = 0; i < replay.times.length; i++) { if (replay.times[i] <= ms) idx = i + 1; else break; }
    return idx;
  }

  function drawReplay() {
    if (!replay || !el.cube3dCanvas) return;
    var pc = prepCanvas(el.cube3dCanvas);
    if (!pc) return;
    var idx = replayIndexAt(replayCurMs);
    var state = replay.states[idx] || replay.states[0];
    var rot = replay.rots[idx] || window.Cube3D.IDENT;
    window.Cube3D.draw(pc.ctx, state, { w: pc.w, h: pc.h, rot: rot, scale: 0.88 });
    var info = '初始打乱状态';
    if (idx > 0) {
      var td = replay.timed[idx - 1];
      info = '第 ' + idx + ' / ' + replay.timed.length + ' 步 · ' + td.m + ' · ' + formatSec(td.t) + ' s';
      if (idx === replay.timed.length) info += ' · 复原完成';
    }
    el.cube3dInfo.textContent = info;
  }

  function playReplay() {
    if (!replay) return;
    if (replayCurMs >= replay.durationMs - 30) replayCurMs = 0;
    replayPlaying = true;
    if (el.cube3dPlay) el.cube3dPlay.textContent = '❚❚ 暂停';
    var last = performance.now();
    (function tick() {
      if (!replayPlaying || !replay) { replayRaf = 0; return; }
      var now = performance.now();
      replayCurMs = Math.min(replay.durationMs, replayCurMs + (now - last) * (currentSpeed || 1));
      last = now;
      drawReplay();
      if (replayCurMs >= replay.durationMs) {
        replayPlaying = false;
        if (el.cube3dPlay) el.cube3dPlay.textContent = '▶ 重播';
        replayRaf = 0;
        return;
      }
      replayRaf = requestAnimationFrame(tick);
    })();
  }

  function pauseReplay() {
    replayPlaying = false;
    stopReplayRaf();
    if (el.cube3dPlay) el.cube3dPlay.textContent = '▶ 播放';
  }

  function toggleReplay() {
    if (!replay) return;
    if (replayPlaying) pauseReplay(); else playReplay();
  }

  function caseChips(cases) {
    if (!cases || !cases.length) return '';
    return cases.map(function (c) {
      return '<span class="case-chip"><b>' + escapeHtml(c.name) + '</b><code>' + escapeHtml(c.alg || '') + '</code></span>';
    }).join('');
  }

  function renderAnalysisDetail(rec) {
    var an = rec.analysis;
    var st = solveStatusOf(rec);
    // --- failure note ---
    if (el.detailFailedNote) {
      if (st === 'failed') {
        el.detailFailedNote.hidden = false;
        el.detailFailedNote.textContent = '追踪失败：' + (rec.failReason || '识别出的公式无法完整复原魔方') + '。下面仍显示本次的 TPS 等数据；能识别出的招式与公式仅供参考。';
      } else {
        el.detailFailedNote.hidden = true;
        el.detailFailedNote.textContent = '';
      }
    }
    // --- steps + formula card ---
    var hasFormula = !!(an && an.tokens && an.tokens.length) || !!(rec.tokens && rec.tokens.length);
    if (el.detailStepsCard) el.detailStepsCard.hidden = !(hasFormula || st === 'failed');
    if (el.detailMethod) el.detailMethod.textContent = an ? (an.method + ' 分步' + (an.hasRotation ? ' · 含转体' : '')) : (st === 'failed' ? '公式未确认' : '');
    if (el.detailAnalyze) el.detailAnalyze.textContent = '识别耗时 ' + ((rec.analyzeMs || 0) / 1000).toFixed(1) + ' s';
    var toks = (an && an.tokens) ? an.tokens : (rec.tokens || []).filter(Boolean);
    if (el.detailAlg) {
      var algLabel = (st === 'failed' || !(an && an.solvedOk)) ? '识别出的招式（未确认复原）' : '复原公式';
      el.detailAlg.innerHTML = toks.length
        ? '<span class="alg-label">' + algLabel + '</span><code>' + escapeHtml(toks.join(' ')) + '</code>'
        : '<span class="alg-label">未能识别出完整公式</span>';
    }
    if (el.detailSteps) {
      if (an && an.solvedOk && an.steps) {
        el.detailSteps.innerHTML = an.steps.map(function (sp, i) {
          var chips = sp.cases && sp.cases.length ? '<div class="step-cases">' + caseChips(sp.cases) + '</div>' : '';
          var pauseNote = sp.pauseMs > 30 ? '<span class="step-pause">含停顿 ' + formatSec(sp.pauseMs) + ' s</span>' : '';
          return '<div class="step-card">' +
            '<div class="step-head">' +
              '<span class="step-idx">' + (i + 1) + '</span>' +
              '<span class="step-name"><b>' + escapeHtml(sp.name) + '</b><small>' + escapeHtml(sp.sub || '') + '</small></span>' +
              '<span class="step-stats"><span>' + sp.count + ' 步</span><span>用时 ' + formatSec(sp.durMs) + ' s</span>' + pauseNote + '</span>' +
            '</div>' +
            (sp.alg ? '<div class="step-alg"><code>' + escapeHtml(sp.alg) + '</code></div>' : '') +
            chips +
          '</div>';
        }).join('');
      } else if (toks.length) {
        el.detailSteps.innerHTML = '<p class="steps-hint">' + (st === 'failed' ? '由于公式与复原结果不一致，未做 CFOP / Roux 分步。' : '') + '</p>';
      } else {
        el.detailSteps.innerHTML = '<p class="steps-hint">没有识别出招式的记录，仅保留 TPS 等统计数据。</p>';
      }
    }
    // --- scramble + net ---
    var showScramble = !!(an && an.solvedOk && an.scrambleTokens && an.scrambleTokens.length);
    if (el.detailScrambleCard) el.detailScrambleCard.hidden = !showScramble;
    if (showScramble) {
      if (el.detailScrambleAlg) el.detailScrambleAlg.innerHTML = '<span class="alg-label">打乱公式</span><code>' + escapeHtml(an.scrambleTokens.join(' ')) + '</code>';
      if (el.detailScrambleNet) {
        try {
          el.detailScrambleNet.innerHTML = window.CubeLib.netSVG(an.scrambleState, { cell: 13, gap: 1.6 });
        } catch (e) { el.detailScrambleNet.innerHTML = ''; }
      }
    }
    // --- 3D replay card ---
    replay = buildReplay(rec);
    if (el.cube3dCard) el.cube3dCard.hidden = !replay;
    if (replay) {
      replayCurMs = 0;
      replayPlaying = false;
      if (el.cube3dPlay) el.cube3dPlay.textContent = '▶ 播放';
      if (el.cube3dSub) el.cube3dSub.textContent = '从打乱状态逐步还原 · 共 ' + replay.timed.length + ' 步';
      requestAnimationFrame(function () { drawReplay(); });
    }
  }

  async function openDetail(rec) {
    if (!rec) return;
    if (rec.status === 'analyzing') {
      showToast('招式识别还在进行中，完成后才能点开查看', 1400);
      return;
    }
    currentDetail = rec;
    detailCurMs = -1;
    detailSeq++;
    stopReplayRaf();
    replay = null;
    replayPlaying = false;
    el.reviewListPage.hidden = true;
    el.reviewDetailPage.hidden = false;
    el.viewReview.scrollTop = 0;
    el.detailSub.textContent = formatDateTime(rec.createdAt) + ' · ' + SENS_NAME[rec.sensitivity || 'normal'] + ' · ' + (rec.fps || 45) + 'fps';
    el.dTime.textContent = formatSec(rec.durationMs);
    el.dMoves.textContent = String(rec.count);
    el.dAvg.textContent = (rec.avgTps || 0).toFixed(1);
    el.dMax.textContent = String(rec.maxTps || 0);
    el.dPause.textContent = formatSec(rec.pauses ? rec.pauses.totalMs : 0);
    el.dPauseMax.textContent = formatSec(rec.pauses ? rec.pauses.longestMs : 0);
    el.dCurveMax.textContent = '峰值 ' + (rec.maxTps || 0) + ' TPS';
    el.timelineNote.textContent = buildTimelineNote(rec);
    el.detailFoot.textContent = '离线逐帧识别（每步 3 遍投票）· 采集 ' + (rec.fps || 45) + ' fps · 灵敏度「' + SENS_NAME[rec.sensitivity || 'normal'] + '」 · 录像与数据仅保存在本机';
    renderAnalysisDetail(rec);
    currentSpeed = 1;
    updateSpeedUI();
    loadDetailVideo(rec);
    requestAnimationFrame(function () {
      drawDetailChart();
      drawDetailTimeline();
      drawReplay();
    });
  }

  function closeDetail() {
    detailSeq++;
    pauseReplay();
    replay = null;
    stopDetailVideo();
    currentDetail = null;
    diskCloseDetailPages();
  }
  function diskCloseDetailPages() {
    if (el.reviewDetailPage) el.reviewDetailPage.hidden = true;
    if (el.reviewListPage) el.reviewListPage.hidden = false;
    el.viewReview.scrollTop = 0;
  }

  function showVideoMissing() {
    el.detailVideoWrap.hidden = true;
    el.speedRow.hidden = true;
    el.videoMissing.hidden = false;
  }

  function stopDetailVideo() {
    stopDetailRaf();
    try { el.detailVideo.pause(); } catch (e) { /* ignore */ }
    el.detailVideo.removeAttribute('src');
    try { el.detailVideo.load(); } catch (e) { /* ignore */ }
    if (detailVideoUrl) {
      try { URL.revokeObjectURL(detailVideoUrl); } catch (e) { /* ignore */ }
      detailVideoUrl = null;
    }
  }

  async function loadDetailVideo(rec) {
    var seq = ++detailSeq;
    stopDetailVideo();
    detailCurMs = -1;
    if (!rec || !rec.hasVideo) { showVideoMissing(); return; }
    var v = null;
    try { v = await dbGetVideo(rec.id); } catch (e) { v = null; }
    if (seq !== detailSeq || currentDetail !== rec) return;
    if (!v || !v.blob) { showVideoMissing(); return; }
    detailVideoUrl = URL.createObjectURL(v.blob);
    el.detailVideoWrap.hidden = false;
    el.speedRow.hidden = false;
    el.videoMissing.hidden = true;
    el.detailVideo.src = detailVideoUrl;
    skippedLead = false;
    try { el.detailVideo.playbackRate = currentSpeed; } catch (e) { /* ignore */ }
    try { el.detailVideo.load(); } catch (e) { /* ignore */ }
  }

  function updateSpeedUI() {
    if (!el.speedSeg) return;
    var btns = el.speedSeg.querySelectorAll('button[data-speed]');
    for (var i = 0; i < btns.length; i++) {
      var on = Math.abs(parseFloat(btns[i].dataset.speed) - currentSpeed) < 0.001;
      btns[i].classList.toggle('active', on);
      btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  function setSpeed(speed, announce) {
    currentSpeed = speed;
    updateSpeedUI();
    if (el.detailVideo) {
      try { el.detailVideo.playbackRate = speed; } catch (e) { /* ignore */ }
    }
    if (announce) showToast('回放速度 ' + speed + '×', 1000);
  }

  function stopDetailRaf() {
    if (detailRaf) { cancelAnimationFrame(detailRaf); detailRaf = 0; }
  }

  function startDetailRaf() {
    if (detailRaf) return;
    (function tick() {
      updateDetailCursor(false);
      if (currentDetail && !el.detailVideo.paused && !el.detailVideo.ended) detailRaf = requestAnimationFrame(tick);
      else detailRaf = 0;
    })();
  }

  function updateDetailCursor(force) {
    if (!currentDetail) return;
    var cur = -1;
    if (!el.detailVideoWrap.hidden) {
      var ct = el.detailVideo.currentTime || 0;
      cur = clamp(ct * 1000 - (currentDetail.leadMs || 0), 0, currentDetail.durationMs);
    }
    if (!force && Math.abs(cur - detailCurMs) < 8) return;
    detailCurMs = cur;
    drawDetailTimeline();
  }

  /* ---------- detail canvases ---------- */

  function prepCanvas(canvas) {
    var rect = canvas.getBoundingClientRect();
    var w = Math.round(rect.width), h = Math.round(rect.height);
    if (w < 20 || h < 12) return null;
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function drawDetailChart() {
    if (!currentDetail) return;
    var c = prepCanvas(el.detailChart);
    if (!c) return;
    var ctx = c.ctx, w = c.w, h = c.h;
    var rec = currentDetail;
    var curve = rec.curve || [];
    var dur = Math.max(1, rec.durationMs);
    var padL = 26, padR = 10, padT = 12, padB = 20;
    var pw = w - padL - padR, ph = h - padT - padB;
    var yMax = Math.max(4, Math.ceil(((rec.maxTps || 1) * 1.15) / 2) * 2);

    function X(t) { return padL + clamp(t / dur, 0, 1) * pw; }
    function Y(v) { return padT + ph - clamp(v / yMax, 0, 1) * ph; }

    ctx.font = '10px "Space Grotesk", "PingFang SC", system-ui, sans-serif';
    ctx.lineWidth = 1;
    ctx.textBaseline = 'middle';
    var ticks = [0, yMax / 2, yMax];
    for (var i = 0; i < ticks.length; i++) {
      var gy = Math.round(Y(ticks[i])) + 0.5;
      ctx.strokeStyle = i === 0 ? 'rgba(255,255,255,0.11)' : 'rgba(255,255,255,0.055)';
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pw, gy);
      ctx.stroke();
      ctx.fillStyle = 'rgba(188,205,194,0.55)';
      ctx.textAlign = 'right';
      ctx.fillText(String(ticks[i]), padL - 6, gy);
    }

    var durSec = dur / 1000;
    var stepSec = durSec <= 2.5 ? 0.5 : (durSec <= 6 ? 1 : (durSec <= 16 ? 2 : 5));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    for (var s = 0; s <= durSec + 0.001; s += stepSec) {
      var gx = Math.round(X(s * 1000)) + 0.5;
      if (s > 0 && s < durSec) {
        ctx.strokeStyle = 'rgba(255,255,255,0.035)';
        ctx.beginPath();
        ctx.moveTo(gx, padT);
        ctx.lineTo(gx, padT + ph);
        ctx.stroke();
      }
      var label = (Math.abs(s - Math.round(s)) < 0.01 ? Math.round(s) : s.toFixed(1)) + 's';
      ctx.fillStyle = 'rgba(170,188,177,0.5)';
      if (s === 0) { ctx.textAlign = 'left'; ctx.fillText(label, padL, h - 4); }
      else if (s > durSec - stepSec * 0.4) { ctx.textAlign = 'right'; ctx.fillText(label, padL + pw, h - 4); }
      else { ctx.textAlign = 'center'; ctx.fillText(label, gx, h - 4); }
    }

    if (curve.length < 2) {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(176,194,182,0.55)';
      ctx.font = '11px "Space Grotesk", "PingFang SC", system-ui, sans-serif';
      ctx.fillText('这条记录没有曲线数据', padL + pw / 2, padT + ph / 2);
      return;
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL - 1, padT - 4, pw + 2, ph + 6);
    ctx.clip();

    var grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
    grad.addColorStop(0, 'rgba(198,255,61,0.30)');
    grad.addColorStop(0.65, 'rgba(198,255,61,0.08)');
    grad.addColorStop(1, 'rgba(198,255,61,0)');
    ctx.beginPath();
    ctx.moveTo(X(curve[0].t), padT + ph);
    for (var k = 0; k < curve.length; k++) ctx.lineTo(X(curve[k].t), Y(curve[k].v));
    ctx.lineTo(X(curve[curve.length - 1].t), padT + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (k = 0; k < curve.length; k++) {
      if (k === 0) ctx.moveTo(X(curve[k].t), Y(curve[k].v));
      else ctx.lineTo(X(curve[k].t), Y(curve[k].v));
    }
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#c6ff3d';
    ctx.lineWidth = 2;
    ctx.shadowColor = 'rgba(198,255,61,0.55)';
    ctx.shadowBlur = 9;
    ctx.stroke();
    ctx.shadowBlur = 0;

    if (rec.maxTps >= 2) {
      var py = Math.round(Y(rec.maxTps)) + 0.5;
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = 'rgba(198,255,61,0.28)';
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '600 9.5px "Space Grotesk", ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = 'rgba(198,255,61,0.82)';
      var ly = py - 5 < padT + 9 ? py + 12 : py - 5;
      ctx.fillText('PEAK ' + rec.maxTps, padL + pw - 2, ly);
      var mx = X(clamp(rec.maxAt || 0, 0, dur));
      ctx.beginPath();
      ctx.arc(mx, Y(rec.maxTps), 5.5, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(198,255,61,0.2)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(mx, Y(rec.maxTps), 3, 0, Math.PI * 2);
      ctx.fillStyle = '#d8ff6e';
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = '#0c1212';
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawDetailTimeline() {
    if (!currentDetail) return;
    var c = prepCanvas(el.detailTimeline);
    if (!c) return;
    var ctx = c.ctx, w = c.w, h = c.h;
    var rec = currentDetail;
    var dur = Math.max(1, rec.durationMs);
    var pad = 5, pw = w - pad * 2;
    var barY = Math.round(h * 0.42), barH = 18;
    function X(t) { return pad + clamp(t / dur, 0, 1) * pw; }

    roundRectPath(ctx, pad, barY - barH / 2, pw, barH, 6);
    ctx.fillStyle = 'rgba(255,255,255,0.055)';
    ctx.fill();

    var spans = (rec.pauses && rec.pauses.spans) || [];
    for (var i = 0; i < spans.length; i++) {
      var s = spans[i];
      var x0 = X(s.from), x1 = X(s.to);
      if (x1 - x0 < 2.5) x1 = x0 + 2.5;
      var bw = Math.max(2, Math.min(x1, pad + pw) - x0);
      roundRectPath(ctx, x0, barY - barH / 2 + 1, bw, barH - 2, 3);
      ctx.fillStyle = 'rgba(255,184,77,0.42)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,184,77,0.7)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    var moves = rec.moves || [];
    var curIdx = -1;
    if (detailCurMs >= 0) {
      for (i = 0; i < moves.length; i++) {
        if (moves[i].t <= detailCurMs) curIdx = i; else break;
      }
    }
    var lineH = 26;
    for (i = 0; i < moves.length; i++) {
      var mx = Math.round(X(moves[i].t)) + 0.5;
      var passed = detailCurMs < 0 || i <= curIdx;
      var alpha = detailCurMs < 0 ? 0.85 : (i === curIdx ? 1 : (passed ? 0.7 : 0.28));
      ctx.strokeStyle = i === curIdx ? '#e2ff8f' : 'rgba(198,255,61,' + alpha + ')';
      ctx.lineWidth = i === curIdx ? 2.4 : 1.4;
      if (i === curIdx) { ctx.shadowColor = 'rgba(198,255,61,0.8)'; ctx.shadowBlur = 6; }
      ctx.beginPath();
      ctx.moveTo(mx, barY - lineH / 2);
      ctx.lineTo(mx, barY + lineH / 2);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    ctx.font = '9.5px "Space Grotesk", ui-monospace, system-ui, sans-serif';
    ctx.fillStyle = 'rgba(170,188,177,0.55)';
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    ctx.fillText('0s', pad, h - 1);
    ctx.textAlign = 'right';
    ctx.fillText((dur / 1000).toFixed(2) + 's', pad + pw, h - 1);

    if (detailCurMs >= 0) {
      var cx = Math.round(X(detailCurMs)) + 0.5;
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, 1);
      ctx.lineTo(cx, h - 12);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, 2.5, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
    }
  }

  /* ------------------------------------------------------------------ *
   *  Overlay canvas
   * ------------------------------------------------------------------ */

  function resizeOverlay() {
    if (!el.stage) return;
    var rect = el.stage.getBoundingClientRect();
    var w = Math.round(rect.width), h = Math.round(rect.height);
    if (w < 2 || h < 2) return;
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    if (overlaySize.w === w && overlaySize.h === h && overlaySize.dpr === dpr) return;
    overlaySize = { w: w, h: h, dpr: dpr };
    el.overlay.width = Math.round(w * dpr);
    el.overlay.height = Math.round(h * dpr);
  }

  function clearOverlayCanvas() {
    if (!overlaySize.w) return;
    var ctx = el.overlay.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  }

  function mapNorm(nx, ny) {
    var sw = overlaySize.w, sh = overlaySize.h;
    var vw = state.vw || 16, vh = state.vh || 9;
    var sc = Math.max(sw / vw, sh / vh);
    var dw = vw * sc, dh = vh * sc;
    var ox = (sw - dw) / 2, oy = (sh - dh) / 2;
    var x = state.mirror ? (1 - nx) : nx;
    return { x: ox + x * dw, y: oy + ny * dh };
  }

  function drawSearchGuide(ctx, w, h, now) {
    var ready = state.modelState === 'ready';
    var rgb = ready ? '198,255,61' : '255,184,77';
    var small = Math.min(w, h);
    var side = small * (small < 500 ? 0.68 : 0.56);
    if (h < 520) side = Math.min(side, h * 0.52);
    if (w < 360) side = Math.min(side, w * 0.78);
    var gx = (w - side) / 2;
    var gy = (h - side) / 2 - (h < 520 ? 6 : Math.max(14, h * 0.035));

    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 7]);
    roundRectPath(ctx, gx, gy, side, side, 22);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (var i = 1; i <= 2; i++) {
      var gxLine = Math.round(gx + side * i / 3) + 0.5;
      var gyLine = Math.round(gy + side * i / 3) + 0.5;
      ctx.moveTo(gxLine, gy + 10);
      ctx.lineTo(gxLine, gy + side - 10);
      ctx.moveTo(gx + 10, gyLine);
      ctx.lineTo(gx + side - 10, gyLine);
    }
    ctx.stroke();

    var L = Math.max(18, side * 0.115);
    var o = 1.5;
    ctx.strokeStyle = 'rgba(' + rgb + ',0.92)';
    ctx.lineWidth = 3.2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(' + rgb + ',0.45)';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(gx - o, gy - o + L); ctx.lineTo(gx - o, gy - o); ctx.lineTo(gx - o + L, gy - o);
    ctx.moveTo(gx + side + o - L, gy - o); ctx.lineTo(gx + side + o, gy - o); ctx.lineTo(gx + side + o, gy - o + L);
    ctx.moveTo(gx + side + o, gy + side + o - L); ctx.lineTo(gx + side + o, gy + side + o); ctx.lineTo(gx + side + o - L, gy + side + o);
    ctx.moveTo(gx - o + L, gy + side + o); ctx.lineTo(gx - o, gy + side + o); ctx.lineTo(gx - o, gy + side + o - L);
    ctx.stroke();
    ctx.shadowBlur = 0;

    if (ready) {
      var period = 2800;
      var ph = (now % period) / period;
      var tri = ph < 0.5 ? ph * 2 : (1 - ph) * 2;
      var p = tri * tri * (3 - 2 * tri);
      var sy = gy + 12 + p * (side - 24);
      var grad = ctx.createLinearGradient(gx, 0, gx + side, 0);
      grad.addColorStop(0, 'rgba(198,255,61,0)');
      grad.addColorStop(0.22, 'rgba(198,255,61,0.16)');
      grad.addColorStop(0.5, 'rgba(198,255,61,0.82)');
      grad.addColorStop(0.78, 'rgba(198,255,61,0.16)');
      grad.addColorStop(1, 'rgba(198,255,61,0)');
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.6;
      ctx.shadowColor = 'rgba(198,255,61,0.55)';
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(gx + 4, sy);
      ctx.lineTo(gx + side - 4, sy);
      ctx.stroke();
      ctx.shadowBlur = 0;
      // caption
      var capY = gy + side + 26;
      if (capY < h - 170) {
        ctx.font = '500 12px "Space Grotesk", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.shadowColor = 'rgba(0,0,0,0.75)';
        ctx.shadowBlur = 8;
        ctx.fillStyle = 'rgba(240,248,242,0.86)';
        ctx.fillText('把魔方放进框内 · 一个角或两三个面同时入镜', w / 2, capY);
        ctx.shadowBlur = 0;
      }
    } else {
      ctx.fillStyle = 'rgba(' + rgb + ',0.55)';
      ctx.beginPath();
      ctx.arc(w / 2, gy + side / 2, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawTrack(ctx, w, h, now) {
    var track = finder.track;
    if (!track) return;
    var hold = track.misses > 0;
    var rgb = hold ? '255,184,77' : '198,255,61';
    var p0 = mapNorm(track.bbox.x0, track.bbox.y0);
    var p1 = mapNorm(track.bbox.x1, track.bbox.y1);
    var bx = clamp(Math.min(p0.x, p1.x), 2, w - 2);
    var bx2 = clamp(Math.max(p0.x, p1.x), 2, w - 2);
    var by = clamp(Math.min(p0.y, p1.y), 2, h - 2);
    var by2 = clamp(Math.max(p0.y, p1.y), 2, h - 2);
    var bw = bx2 - bx, bh = by2 - by;
    if (bw < 10 || bh < 10) return;

    var pts = [];
    for (var i = 0; i < 7; i++) pts.push(mapNorm(track.nx[i], track.ny[i]));
    var health = clamp((track.present - 0.35) / 0.42, 0.28, 1) * (hold ? 0.46 : 1);
    var edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [6, 1], [6, 3], [6, 5]];
    ctx.save();
    ctx.strokeStyle = 'rgba(' + rgb + ',' + (0.36 * health).toFixed(3) + ')';
    ctx.lineWidth = 1.15;
    ctx.setLineDash([4, 5]);
    ctx.beginPath();
    for (var e = 0; e < edges.length; e++) {
      var a = pts[edges[e][0]], b = pts[edges[e][1]];
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(' + rgb + ',' + (0.95 * health).toFixed(3) + ')';
    ctx.shadowColor = 'rgba(' + rgb + ',0.7)';
    ctx.shadowBlur = 7;
    for (var d = 0; d < pts.length; d++) {
      ctx.beginPath();
      ctx.arc(pts[d].x, pts[d].y, d === 6 ? 2.2 : 2.7, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    var radius = clamp(Math.min(bw, bh) * 0.09, 10, 20);
    ctx.save();
    roundRectPath(ctx, bx, by, bw, bh, radius);
    var fill = ctx.createLinearGradient(0, by, 0, by2);
    fill.addColorStop(0, 'rgba(' + rgb + ',0.085)');
    fill.addColorStop(1, 'rgba(' + rgb + ',0.012)');
    ctx.fillStyle = fill;
    ctx.fill();

    ctx.shadowColor = 'rgba(' + rgb + ',0.55)';
    ctx.shadowBlur = 14;
    ctx.strokeStyle = 'rgba(' + rgb + ',0.55)';
    ctx.lineWidth = 1.5;
    roundRectPath(ctx, bx, by, bw, bh, radius);
    ctx.stroke();
    ctx.shadowBlur = 0;

    var L = clamp(Math.min(bw, bh) * 0.17, 15, 34);
    var off = 1.5;
    ctx.strokeStyle = 'rgb(' + rgb + ')';
    ctx.lineWidth = 3.4;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(' + rgb + ',0.55)';
    ctx.shadowBlur = 9;
    ctx.beginPath();
    ctx.moveTo(bx - off, by - off + L); ctx.lineTo(bx - off, by - off); ctx.lineTo(bx - off + L, by - off);
    ctx.moveTo(bx2 + off - L, by - off); ctx.lineTo(bx2 + off, by - off); ctx.lineTo(bx2 + off, by - off + L);
    ctx.moveTo(bx2 + off, by2 + off - L); ctx.lineTo(bx2 + off, by2 + off); ctx.lineTo(bx2 + off - L, by2 + off);
    ctx.moveTo(bx - off + L, by2 + off); ctx.lineTo(bx - off, by2 + off); ctx.lineTo(bx - off, by2 + off - L);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.restore();

    var pct = Math.round(clamp(track.present, 0, 1) * 100);
    var label = hold ? '追踪保持中' : 'CUBE ' + pct + '%';
    ctx.save();
    ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, Consolas, "PingFang SC", monospace';
    var tw = ctx.measureText(label).width;
    var pw2 = tw + 30, phh = 24;
    var lx = clamp(bx, 6, Math.max(6, w - pw2 - 6));
    var ly = by - phh - 7;
    if (ly < h * 0.3) {
      if (by2 + 12 + phh < h - 150) ly = by2 + 12;
      else { ctx.restore(); return; }
    }
    roundRectPath(ctx, lx, ly, pw2, phh, 9);
    ctx.fillStyle = 'rgba(6,11,11,0.82)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(' + rgb + ',0.42)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = 'rgb(' + rgb + ')';
    ctx.beginPath();
    ctx.arc(lx + 12, ly + 12, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = hold ? '#ffe2b8' : '#efffcf';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(label, lx + 20, ly + 12.5);
    ctx.restore();
  }

  function drawHand(ctx, w, h, ts) {
    var hs = gesture.lastStats;
    if (!hs) return;
    var b = gesture.box;
    if (b) {
      var p0 = mapNorm(b.x0, b.y0), p1 = mapNorm(b.x1, b.y1);
      var bx = clamp(Math.min(p0.x, p1.x), 3, w - 3);
      var bx2 = clamp(Math.max(p0.x, p1.x), 3, w - 3);
      var by = clamp(Math.min(p0.y, p1.y), 3, h - 3);
      var by2 = clamp(Math.max(p0.y, p1.y), 3, h - 3);
      var bw = bx2 - bx, bh = by2 - by;
      if (bw < 12 || bh < 12) return;
      var ready = gesture.ready && state.phase === 'idle';
      var tracking = !!hs.confirmed;
      var rgb = ready ? '61,232,255' : (tracking ? '132,214,255' : '150,178,188');
      var rad = clamp(Math.min(bw, bh) * 0.12, 8, 18);
      ctx.save();
      roundRectPath(ctx, bx, by, bw, bh, rad);
      ctx.fillStyle = 'rgba(' + rgb + ',0.07)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(' + rgb + ',0.88)';
      ctx.lineWidth = 2;
      ctx.setLineDash([7, 5]);
      ctx.lineDashOffset = -(ts / 28) % 12;
      ctx.shadowColor = 'rgba(' + rgb + ',0.55)';
      ctx.shadowBlur = 10;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.shadowBlur = 0;
      var L = clamp(Math.min(bw, bh) * 0.16, 10, 22);
      ctx.strokeStyle = 'rgb(' + rgb + ')';
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(bx, by + L); ctx.lineTo(bx, by); ctx.lineTo(bx + L, by);
      ctx.moveTo(bx2 - L, by); ctx.lineTo(bx2, by); ctx.lineTo(bx2, by + L);
      ctx.moveTo(bx2, by2 - L); ctx.lineTo(bx2, by2); ctx.lineTo(bx2 - L, by2);
      ctx.moveTo(bx + L, by2); ctx.lineTo(bx, by2); ctx.lineTo(bx, by2 - L);
      ctx.stroke();
      var label = '';
      if (state.phase === 'running') label = tracking ? '手放回桌面结束' : '识别到手 · 放稳中';
      else if (ready) label = '手已放稳 · 抬起开始';
      else if (gesture.present) label = '手 · 放稳 ' + ((ts - gesture.since) / 1000).toFixed(1) + 's';
      else if (!tracking) label = '识别到手 · 放稳中';
      else label = '手';
      ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, "PingFang SC", monospace';
      var tw = ctx.measureText(label).width;
      var pw = tw + 28, ph = 24;
      var lx = clamp(bx, 6, Math.max(6, w - pw - 6));
      var ly = by - ph - 7;
      if (ly < 6) ly = Math.min(by2 + 8, h - ph - 6);
      roundRectPath(ctx, lx, ly, pw, ph, 9);
      ctx.fillStyle = 'rgba(6,11,11,0.84)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(' + rgb + ',0.48)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = 'rgb(' + rgb + ')';
      ctx.beginPath(); ctx.arc(lx + 12, ly + 12, 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = ready ? '#d6fbff' : '#e6f7ff';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      ctx.fillText(label, lx + 20, ly + 12.5);
      ctx.restore();
    }
  }

  function drawOverlay(ts) {
    var w = overlaySize.w, h = overlaySize.h;
    if (!w || !h) return;
    var ctx = el.overlay.getContext('2d');
    ctx.setTransform(overlaySize.dpr, 0, 0, overlaySize.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!state.cameraReady) return;
    if (state.modelState === 'ready' && finder.track) drawTrack(ctx, w, h, ts);
    else drawSearchGuide(ctx, w, h, ts);
    drawHand(ctx, w, h, ts);
  }

  function startOverlayLoop(gen) {
    lastOverlayTs = performance.now();
    (function step(ts) {
      if (gen !== state.loopGen || !state.running) return;
      lastOverlayTs = ts;
      drawOverlay(ts);
      updateTimerDisplay();
      overlayRaf = requestAnimationFrame(step);
    })(performance.now());
  }

  /* ------------------------------------------------------------------ *
   *  Frame loop (sampling) & loops lifecycle
   * ------------------------------------------------------------------ */

  function startFrameLoop(gen) {
    if (typeof el.video.requestVideoFrameCallback === 'function') {
      (function onFrame() {
        if (gen !== state.loopGen || !state.running) return;
        if (!document.hidden) {
          try { sampleFrame(performance.now()); } catch (e) { console.warn('[CubeTPS] sample failed', e); }
        }
        vfcId = el.video.requestVideoFrameCallback(onFrame);
      })();
    } else {
      lastFallbackFrame = -1;
      lastFallbackTs = 0;
      (function rafCb(ts) {
        if (gen !== state.loopGen || !state.running) return;
        if (!document.hidden && el.video.readyState >= 2 &&
            el.video.currentTime !== lastFallbackFrame && ts - lastFallbackTs >= 12) {
          lastFallbackFrame = el.video.currentTime;
          lastFallbackTs = ts;
          try { sampleFrame(ts); } catch (e) { console.warn('[CubeTPS] sample failed', e); }
        }
        sampleRaf = requestAnimationFrame(rafCb);
      })(performance.now());
    }
  }

  function startLoops() {
    stopLoops();
    state.running = true;
    var gen = ++state.loopGen;
    resetSamplingState();
    startOverlayLoop(gen);
    startFrameLoop(gen);
    if (!document.hidden && state.tab === 'timer') startDetectionLoop(gen);
  }

  function stopLoops() {
    state.running = false;
    state.loopGen++;
    pauseDetectionLoop();
    if (overlayRaf) { cancelAnimationFrame(overlayRaf); overlayRaf = 0; }
    if (sampleRaf) { cancelAnimationFrame(sampleRaf); sampleRaf = 0; }
    if (vfcId && typeof el.video.cancelVideoFrameCallback === 'function') {
      try { el.video.cancelVideoFrameCallback(vfcId); } catch (e) { /* ignore */ }
    }
    vfcId = 0;
  }

  /* ------------------------------------------------------------------ *
   *  Tabs
   * ------------------------------------------------------------------ */

  function switchTab(name) {
    if (name !== 'timer' && name !== 'review' && name !== 'settings') return;
    if (name === state.tab) return;
    if (name !== 'timer' && (state.phase === 'armed' || state.phase === 'running' || state.phase === 'finishing')) {
      showToast('正在录制，请先结束本次复原');
      return;
    }
    if (state.tab === 'timer' && state.sheetOpen) dismissResult();
    state.tab = name;
    el.viewTimer.hidden = name !== 'timer';
    el.viewReview.hidden = name !== 'review';
    el.viewSettings.hidden = name !== 'settings';
    var tabs = el.tabbar.querySelectorAll('button[data-tab]');
    for (var i = 0; i < tabs.length; i++) {
      var on = tabs[i].dataset.tab === name;
      tabs[i].classList.toggle('active', on);
      tabs[i].setAttribute('aria-selected', on ? 'true' : 'false');
    }
    if (name === 'timer') {
      if (state.cameraReady) {
        resizeOverlay();
        startLoops();
      }
    } else {
      if (state.cameraReady) stopLoops();
      if (name === 'review') {
        closeDetail();
        refreshReview();
      } else if (name === 'settings') {
        applySettingsUI();
        refreshRecordsCount();
      }
    }
  }

  /* ------------------------------------------------------------------ *
   *  Settings UI
   * ------------------------------------------------------------------ */

  function setSeg(group, key, value) {
    if (!group) return;
    var btns = group.querySelectorAll('button');
    for (var i = 0; i < btns.length; i++) {
      var on = btns[i].dataset[key] === String(value);
      btns[i].classList.toggle('active', on);
      btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  function applySettingsUI() {
    setSeg(el.setFacing, 'facing', settings.facing);
    setSeg(el.setFps, 'fps', settings.fps);
    setSeg(el.setSens, 'sens', settings.sensitivity);
    if (el.setAutoStart) el.setAutoStart.setAttribute('aria-checked', 'true');
    updateRecordsInfo(recordCount);
  }

  async function restartCameraForSettings(reason) {
    if (!state.cameraReady || state.starting || state.phase !== 'idle') return;
    var ok = await startCamera({ facing: settings.facing, isSwitch: true });
    if (ok) { hideStartScreen(); showToast(reason, 1400); }
  }

  function onSettingChange(kind) {
    saveSettings();
    applySettingsUI();
    if (kind === 'facing') {
      updateStatus();
      applyPhaseCopy();
      restartCameraForSettings('已切换默认摄像头：' + (settings.facing === 'user' ? '前置' : '后置'));
    } else if (kind === 'fps') {
      state.actualFps = settings.fps;
      applyPhaseCopy();
      restartCameraForSettings('采集帧率已设为 ' + settings.fps + ' 帧');
    } else if (kind === 'sens') {
      showToast('动作灵敏度：' + SENS_NAME[settings.sensitivity]);
    }
  }

  /* ------------------------------------------------------------------ *
   *  Confirm helper
   * ------------------------------------------------------------------ */

  function disarmConfirm() {
    if (!armState.btn) return;
    clearTimeout(armState.timer);
    armState.btn.textContent = armState.orig;
    armState.btn.classList.remove('danger-armed');
    armState.btn = null;
  }
  function armConfirm(btn, label, fn) {
    if (!btn) return;
    if (armState.btn === btn) {
      clearTimeout(armState.timer);
      btn.classList.remove('danger-armed');
      btn.textContent = armState.orig;
      armState.btn = null;
      fn();
      return;
    }
    disarmConfirm();
    armState.btn = btn;
    armState.orig = btn.textContent;
    btn.classList.add('danger-armed');
    btn.textContent = label;
    armState.timer = setTimeout(disarmConfirm, 2600);
  }

  /* ------------------------------------------------------------------ *
   *  Info dialog
   * ------------------------------------------------------------------ */

  function openInfo() {
    if (!el.infoDialog) return;
    if (typeof el.infoDialog.showModal === 'function') {
      if (!el.infoDialog.open) el.infoDialog.showModal();
    } else {
      el.infoDialog.setAttribute('open', '');
    }
  }
  function closeInfo() {
    if (!el.infoDialog) return;
    if (typeof el.infoDialog.close === 'function') el.infoDialog.close();
    else el.infoDialog.removeAttribute('open');
  }

  /* ------------------------------------------------------------------ *
   *  Events & init
   * ------------------------------------------------------------------ */

  function closeOnMask(dialog, closeFn) {
    if (!dialog) return;
    dialog.addEventListener('click', function (ev) {
      if (ev.target === dialog) closeFn();
    });
  }

  function bindEvents() {
    el.startBtn.addEventListener('click', function () {
      if (state.starting) return;
      if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        handleCameraError({ name: 'InsecureContext' });
        return;
      }
      startCamera({ facing: settings.facing });
    });
    el.flipBtn.addEventListener('click', flipCamera);
    if (el.torchBtn) el.torchBtn.addEventListener('click', toggleTorch);
    if (el.hudInfoBtn) el.hudInfoBtn.addEventListener('click', openInfo);
    if (el.cube3dPlay) el.cube3dPlay.addEventListener('click', toggleReplay);
    if (el.cube3dCanvas) el.cube3dCanvas.addEventListener('click', toggleReplay);
    el.infoClose.addEventListener('click', closeInfo);
    closeOnMask(el.infoDialog, closeInfo);

    el.resultClose.addEventListener('click', dismissResult);
    el.resultAgain.addEventListener('click', function () {
      dismissResult();
    });
    el.resultDetailBtn.addEventListener('click', openResultDetail);

    // tabs
    el.tabbar.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('button[data-tab]') : null;
      if (!btn) return;
      switchTab(btn.dataset.tab);
    });

    // review
    el.reviewList.addEventListener('click', function (ev) {
      var item = ev.target.closest ? ev.target.closest('.solve-item') : null;
      if (!item) return;
      var id = item.dataset.id;
      var rec = null;
      for (var i = 0; i < recordsCache.length; i++) if (recordsCache[i].id === id) { rec = recordsCache[i]; break; }
      if (rec) openDetail(rec);
    });
    el.emptyGoTimer.addEventListener('click', function () { switchTab('timer'); });
    el.reviewClearBtn.addEventListener('click', function () {
      armConfirm(el.reviewClearBtn, '确认清空？', async function () {
        await dbClearAll();
        showToast('已清空全部复盘记录', 1500);
        await refreshReview();
      });
    });
    el.detailBack.addEventListener('click', closeDetail);
    el.detailDelete.addEventListener('click', function () {
      if (!currentDetail) return;
      armConfirm(el.detailDelete, '确认删除', async function () {
        var id = currentDetail.id;
        await dbDeleteSolve(id);
        closeDetail();
        showToast('已删除这条记录', 1500);
        await refreshReview();
      });
    });
    el.speedSeg.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('button[data-speed]') : null;
      if (!btn) return;
      setSpeed(parseFloat(btn.dataset.speed), true);
    });

    // detail video sync
    el.detailVideo.addEventListener('play', function () {
      if (!skippedLead && currentDetail) {
        skippedLead = true;
        var lead = (currentDetail.leadMs || 0) / 1000;
        var dur = el.detailVideo.duration;
        if (lead > 0.12 && (!isFinite(dur) || lead < dur - 0.15)) {
          try { el.detailVideo.currentTime = lead; } catch (e) { /* ignore */ }
        }
      }
      startDetailRaf();
    });
    el.detailVideo.addEventListener('pause', function () {
      stopDetailRaf();
      updateDetailCursor(true);
    });
    el.detailVideo.addEventListener('ended', function () {
      stopDetailRaf();
      updateDetailCursor(true);
    });
    el.detailVideo.addEventListener('timeupdate', function () { updateDetailCursor(false); });
    el.detailVideo.addEventListener('seeked', function () { updateDetailCursor(true); });
    el.detailVideo.addEventListener('loadedmetadata', function () {
      try { el.detailVideo.playbackRate = currentSpeed; } catch (e) { /* ignore */ }
    });

    // settings
    el.setFacing.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('button[data-facing]') : null;
      if (!btn) return;
      var v = btn.dataset.facing;
      if (v !== 'user' && v !== 'environment') return;
      if (v === settings.facing) return;
      settings.facing = v;
      onSettingChange('facing');
    });
    el.setFps.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('button[data-fps]') : null;
      if (!btn) return;
      var v = parseInt(btn.dataset.fps, 10);
      if (v !== 30 && v !== 45 && v !== 60) return;
      if (v === settings.fps) return;
      settings.fps = v;
      onSettingChange('fps');
    });
    el.setSens.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('button[data-sens]') : null;
      if (!btn) return;
      var v = btn.dataset.sens;
      if (!V.SENSITIVITY[v] || v === settings.sensitivity) return;
      settings.sensitivity = v;
      onSettingChange('sens');
    });
    if (el.setAutoStart) el.setAutoStart.addEventListener('click', function () {
      showToast('手势计时固定开启：手平放桌面 3 秒后抬起开始，放回桌面结束', 1800);
    });
    el.setClearRecords.addEventListener('click', function () {
      armConfirm(el.setClearRecords, '确认清除？', async function () {
        await dbClearAll();
        recordsCache = [];
        if (state.tab === 'review') renderReviewList();
        showToast('已清除全部复盘记录', 1500);
        await refreshRecordsCount();
      });
    });
    el.setGuide.addEventListener('click', openInfo);

    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        pauseDetectionLoop();
        prevSampleData = null;
      } else if (state.running && state.cameraReady && state.tab === 'timer') {
        try {
          var p = el.video.play();
          if (p && p.catch) p.catch(function () {});
        } catch (e) { /* ignore */ }
        prevSampleData = null;
        prevSampleT = 0;
        if (state.modelState === 'ready' && !detectTimer) startDetectionLoop(state.loopGen);
      }
    });
    window.addEventListener('pagehide', function () {
      state.camGen++;
      discardRecording();
      stopLoops();
      stopStreamInternal();
    });
    window.addEventListener('pageshow', function (ev) {
      if (ev.persisted) {
        state.autoTried = false;
        attemptAutoStart();
      }
    });

    var onResize = function () {
      resizeOverlay();
      if (currentDetail && !el.reviewDetailPage.hidden) {
        drawDetailChart();
        drawDetailTimeline();
        drawReplay();
      }
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', function () { setTimeout(onResize, 260); });
    if (window.ResizeObserver) {
      var ro = new ResizeObserver(function () {
        resizeOverlay();
        if (currentDetail && !el.reviewDetailPage.hidden) {
          drawDetailChart();
          drawDetailTimeline();
          drawReplay();
        }
      });
      ro.observe(el.stage);
      if (el.detailChart && el.detailChart.parentElement) ro.observe(el.detailChart.parentElement);
      if (el.detailTimeline && el.detailTimeline.parentElement) ro.observe(el.detailTimeline.parentElement);
      if (el.cube3dCanvas && el.cube3dCanvas.parentElement) ro.observe(el.cube3dCanvas.parentElement);
    }
  }

  function registerServiceWorker() {
    if (!('serviceWorker' in navigator)) return;
    var secure = window.isSecureContext || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    if (!secure) return;
    window.addEventListener('load', function () {
      try {
        navigator.serviceWorker.register('./sw.js').catch(function () { /* preview iframes may block SW */ });
      } catch (e) { /* ignore */ }
    });
  }

  function init() {
    applySettingsUI();
    bindEvents();
    setPhase('idle');
    resizeOverlay();
    updateRecordsInfo(0);
    refreshRecordsCount();
    registerServiceWorker();
    loadModels();
    setTimeout(attemptAutoStart, 80);
    updateStatus();
  }

  /* ------------------------------------------------------------------ *
   *  Debug / test handle (read + scripted actions; not part of the UI flow)
   * ------------------------------------------------------------------ */

  window.__cubetps = {
    state: state,
    settings: settings,
    finder: finder,
    analyze: V.analyzeSolve,
    debug: {
      phase: function () { return state.phase; },
      startBtn: onSolveBtn,
      startNow: function () { if (state.phase === 'idle') startSolveOnset(performance.now()); },
      finish: function () { if (state.phase === 'running') finishSolve(false); },
      cancel: cancelArmed,
      gesture: function () { return { present: gesture.present, ready: gesture.ready, awaySince: gesture.awaySince, box: gesture.box, lastStats: gesture.lastStats, handReady: state.handReady, palmReady: state.palmReady, missStreak: gesture.missStreak, faceBoxes: faceBoxes }; },
      injectHand: function (hs) {
        applyHandStats(performance.now(), hs);
        if (gesture.lastStats) { gesture.lastStats.confirmed = true; gesture.lastStats.still = true; }
      },
      handOnTable: function () { return handOnTable(gesture.lastStats); },
      useSkinFallback: function (on) {
        state.skinFallback = !!on;
        if (on) { state.palmReady = false; pauseHandLoop(); }
        else { state.palmReady = !!(palm && palm.loaded); if (state.palmReady) startHandLoop(state.loopGen); }
      },
      palmProbe: async function () {
        if (!palm || !palm.loaded) return { loaded: false };
        var tiles = grabHandTiles();
        var r = await palm.detect(tiles);
        var bmp = await grabFrameBitmap();
        var faces = bmp ? await palm.detectFaces(bmp) : [];
        faceBoxes = faces; faceAt = performance.now();
        var hs = CubePalm.decodePalmCands(r.cands, state.vw, state.vh, 0.20, faces);
        return { loaded: true, ms: r.ms, cands: r.cands.length, best: r.cands.length ? Math.max.apply(null, r.cands.map(function (c) { return c[2]; })) : 0, faces: faces, hs: hs };
      },
      handSignal: function (on) {
        if (state.phase !== 'running') return;
        if (on) { gesture.backSince = performance.now(); }
        else gesture.backSince = 0;
      },
      analysisActive: function () { return analysisActive; },
      holdAnalysis: function (on) { state._holdAnalysis = !!on; },
      waitAnalysis: async function (id) {
        await analysisChain;
        var r = null;
        try { var all = await dbGetAllSolves(); for (var i = 0; i < all.length; i++) if (!id || all[i].id === id) { r = all[i]; if (id) break; } } catch (e) { /* ignore */ }
        return r;
      },
      replay: function () { return replay; },
      replaySeek: function (ms) { if (replay) { replayCurMs = ms; drawReplay(); } },
      toggleReplay: toggleReplay,
      sampleStats: function () {
        return {
          ring: ring.length, recFrames: state.recFrames.length,
          idleFloor: idleFloor, runFloor: runFloor, runPeak: runPeak,
          lastActiveT: lastActiveT, locked: state.locked,
          phase: state.phase, modelState: state.modelState, cameraReady: state.cameraReady,
          activeRec: !!activeRec, recChunks: activeRec ? activeRec.chunks.length : 0,
          facing: state.facing, mirror: state.mirror, actualFps: state.actualFps
        };
      },
      scores: function (n) { return scoreLog.slice(-(n || 120)); },
      lastResult: function () { return lastResult; },
      refreshReview: refreshReview,
      records: function () { return dbGetAllSolves(); },
      switchTab: switchTab,
      openDetail: openDetail,
      currentDetail: function () { return currentDetail; },
      detailVideo: el.detailVideo,
      clearAll: dbClearAll,
      startCamera: startCamera,
      flip: flipCamera,
      setSpeed: setSpeed
    }
  };

  init();
})();
