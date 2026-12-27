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
var tileCanvas = null;
var tileCtx = null;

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
      var pres = await fetch(msg.base + 'palm.onnx');
      if (!pres.ok) throw new Error('手部模型获取失败 (' + pres.status + ')');
      palm = await ort.InferenceSession.create(new Uint8Array(await pres.arrayBuffer()), { executionProviders: ['wasm'] });
      self.postMessage({ type: 'palm-ready' });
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
    } else if (msg && msg.type === 'palm-init') {
      self.postMessage({ type: 'palm-error', message: message });
    } else {
      self.postMessage({ type: 'init-error', message: message });
    }
  }
};
