/*
 * CubeTPS inference worker.
 * Loads ONNX Runtime Web + the two CubeCheck corner networks and runs them off the main
 * thread, so the camera preview, motion sampling and TPS counter never freeze while the
 * model is reasoning. Receives 256x256 ImageBitmaps of the current crop and returns the
 * seven corner coordinates (normalized to that tile) plus a presence score.
 */
'use strict';

var ort = null;
var finder = null;
var refiner = null;
var palm = null;
var face = null;
var faceCanvas = null;
var faceCtx = null;
var tileCanvas = null;
var tileCtx = null;

// YuNet (face_detection_yunet_2023mar) output decoding. Input is a 640x640 stretched
// BGR frame; cls/obj are already probabilities, boxes are anchor-free stride terms.
function decodeFaces(out, scoreThr, nmsThr) {
  function take(k) {
    var v = out[k];
    if (v) return v.data;
    return null;
  }
  var res = [];
  var strides = [8, 16, 32];
  for (var si = 0; si < 3; si++) {
    var st = strides[si];
    var cls = take('cls_' + st), obj = take('obj_' + st), bb = take('bbox_' + st);
    if (!cls || !obj || !bb) continue;
    var cols = 640 / st, n = cls.length;
    for (var i = 0; i < n; i++) {
      var c = cls[i], o = obj[i];
      if (!(c > 0 && o > 0)) continue;
      var score = Math.sqrt(c * o);
      if (score < scoreThr) continue;
      var col = i % cols, row = Math.floor(i / cols);
      var cx = (col + bb[4 * i]) * st, cy = (row + bb[4 * i + 1]) * st;
      var w = Math.exp(bb[4 * i + 2]) * st, h = Math.exp(bb[4 * i + 3]) * st;
      res.push({
        score: score,
        x0: (cx - w / 2) / 640, y0: (cy - h / 2) / 640,
        x1: (cx + w / 2) / 640, y1: (cy + h / 2) / 640
      });
    }
  }
  if (!res.length) return [];
  res.sort(function (a, b) { return b.score - a.score; });
  var keep = [];
  for (var a = 0; a < res.length; a++) {
    var ca = res[a], dup = false;
    for (var b = 0; b < keep.length; b++) {
      var kb = keep[b];
      var ix = Math.max(0, Math.min(ca.x1, kb.x1) - Math.max(ca.x0, kb.x0));
      var iy = Math.max(0, Math.min(ca.y1, kb.y1) - Math.max(ca.y0, kb.y0));
      var uni = (ca.x1 - ca.x0) * (ca.y1 - ca.y0) + (kb.x1 - kb.x0) * (kb.y1 - kb.y0) - ix * iy;
      if (uni > 1e-6 && ix * iy / uni > nmsThr) { dup = true; break; }
    }
    if (!dup) keep.push(ca);
    if (keep.length >= 3) break;
  }
  return keep;
}

self.onmessage = async function (ev) {
  var msg = ev.data;
  try {
    if (msg.type === 'init') {
      importScripts(msg.runtimeUrl);
      ort = self.ort;
      if (!ort) throw new Error('ONNX Runtime 未加载');
      ort.env.wasm.wasmPaths = msg.wasmPaths;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      if (ort.env.logLevel) ort.env.logLevel = 'error';
      var responses = await Promise.all([
        fetch(msg.base + 'finder.onnx'),
        fetch(msg.base + 'refiner.onnx')
      ]);
      if (!responses[0].ok || !responses[1].ok) {
        throw new Error('模型文件获取失败 (' + responses[0].status + '/' + responses[1].status + ')');
      }
      var finderBuf = await responses[0].arrayBuffer();
      var refinerBuf = await responses[1].arrayBuffer();
      var options = { executionProviders: ['wasm'] };
      finder = await ort.InferenceSession.create(new Uint8Array(finderBuf), options);
      refiner = await ort.InferenceSession.create(new Uint8Array(refinerBuf), options);
      self.postMessage({ type: 'ready' });
      return;
    }

    if (msg.type === 'run') {
      var net = msg.net === 'finder' ? finder : refiner;
      if (!net) throw new Error('模型尚未就绪');
      if (!tileCanvas) {
        tileCanvas = new OffscreenCanvas(256, 256);
        tileCtx = tileCanvas.getContext('2d', { willReadFrequently: true });
      }
      tileCtx.drawImage(msg.bitmap, 0, 0, 256, 256);
      if (msg.bitmap && msg.bitmap.close) msg.bitmap.close();
      var rgba = tileCtx.getImageData(0, 0, 256, 256).data;
      var n = 256 * 256;
      var input = new Float32Array(3 * n);
      for (var i = 0, p = 0; i < n; i++, p += 4) {
        input[i] = rgba[p] / 255;
        input[n + i] = rgba[p + 1] / 255;
        input[2 * n + i] = rgba[p + 2] / 255;
      }
      var t0 = performance.now();
      var out = await net.run({ image: new ort.Tensor('float32', input, [1, 3, 256, 256]) });
      var xy = out.corners.data;
      var present = out.present.data[0];
      self.postMessage({
        type: 'result',
        id: msg.id,
        present: present,
        corners: xy,
        ms: performance.now() - t0
      }, [xy.buffer]);
      return;
    }

    if (msg.type === 'palm-init') {
      if (!ort) throw new Error('ONNX Runtime 未加载');
      var [pres, fres] = await Promise.all([
        fetch(msg.base + 'palm.onnx'),
        fetch(msg.base + 'face.onnx').catch(function () { return null; })
      ]);
      if (!pres.ok) throw new Error('手部模型获取失败 (' + pres.status + ')');
      palm = await ort.InferenceSession.create(new Uint8Array(await pres.arrayBuffer()), { executionProviders: ['wasm'] });
      // Face detector is optional: if it cannot be loaded the palm detector still works.
      if (fres && fres.ok) {
        try {
          face = await ort.InferenceSession.create(new Uint8Array(await fres.arrayBuffer()), { executionProviders: ['wasm'] });
        } catch (e) { face = null; }
      }
      self.postMessage({ type: 'palm-ready', face: !!face });
      return;
    }

    // YuNet face detector (640x640 BGR). Returns normalised face boxes so the main
    // thread can discard palm candidates that are really a face / ear fragment.
    if (msg.type === 'face-run') {
      if (!face) { self.postMessage({ type: 'face-result', id: msg.id, faces: [] }); return; }
      var tf = performance.now();
      if (!faceCanvas) {
        faceCanvas = new OffscreenCanvas(640, 640);
        faceCtx = faceCanvas.getContext('2d', { willReadFrequently: true });
      }
      faceCtx.drawImage(msg.bitmap, 0, 0, 640, 640);
      if (msg.bitmap && msg.bitmap.close) msg.bitmap.close();
      var rgba = faceCtx.getImageData(0, 0, 640, 640).data;
      var FN = 640 * 640;
      var fin = new Float32Array(3 * FN);
      for (var fi = 0, fp = 0; fi < FN; fi++, fp += 4) {
        fin[fi] = rgba[fp + 2];            // B
        fin[FN + fi] = rgba[fp + 1];       // G
        fin[2 * FN + fi] = rgba[fp];       // R
      }
      var fout = await face.run({ [face.inputNames[0]]: new ort.Tensor('float32', fin, [1, 3, 640, 640]) });
      var faces = decodeFaces(fout, 0.35, 0.3);
      self.postMessage({ type: 'face-result', id: msg.id, faces: faces, ms: performance.now() - tf });
      return;
    }

    if (msg.type === 'palm-run') {
      if (!palm) throw new Error('手部模型尚未就绪');
      var t1 = performance.now();
      var inp = palm.inputNames[0], keys = palm.outputNames;
      var cands = [], maxLogit = -999;
      for (var k = 0; k < msg.tiles.length; k++) {
        var out = await palm.run({ [inp]: new ort.Tensor('float32', msg.tiles[k], [1, 192, 192, 3]) });
        var b = out[keys[0]].data, sc = out[keys[1]].data;
        for (var i = 0; i < sc.length; i++) {
          if (sc[i] > maxLogit) maxLogit = sc[i];
          if (sc[i] < -1.6) continue;
          var row = [k, i, sc[i]];
          for (var j = 0; j < 18; j++) row.push(b[18 * i + j]);
          cands.push(row);
        }
      }
      self.postMessage({ type: 'palm-result', id: msg.id, cands: cands, ms: performance.now() - t1, dbg: maxLogit });
      return;
    }
  } catch (err) {
    var message = (err && err.message) ? err.message : String(err);
    if (msg && msg.type === 'run') {
      self.postMessage({ type: 'error', id: msg.id, message: message });
    } else if (msg && msg.type === 'palm-run') {
      self.postMessage({ type: 'palm-run-error', id: msg.id, message: message });
    } else if (msg && msg.type === 'face-run') {
      self.postMessage({ type: 'face-result', id: msg.id, faces: [] });
    } else if (msg && msg.type === 'palm-init') {
      self.postMessage({ type: 'palm-error', message: message });
    } else {
      self.postMessage({ type: 'init-error', message: message });
    }
  }
};
