/*
 * CubeTPS Cube3D — tiny software 3D renderer for the 3x3x3 cube used in the review replay.
 * Uses CubeLib sticker geometry; pure Canvas 2D, no dependencies.
 */
(function (root) {
  'use strict';
  var L = root.CubeLib;
  var FACES = ['U', 'R', 'F', 'D', 'L', 'B'];

  // --- geometry helpers -------------------------------------------------
  function rot90(v, axis, deg) {
    var times = ((Math.round(deg / 90) % 4) + 4) % 4;
    var x = v[0], y = v[1], z = v[2], t;
    for (var i = 0; i < times; i++) {
      if (axis === 'x') { t = [x, -z, y]; }
      else if (axis === 'y') { t = [z, y, -x]; }
      else { t = [-y, x, z]; }
      x = t[0]; y = t[1]; z = t[2];
    }
    return [x, y, z];
  }
  function mulMat(a, b) {
    // 3x3 row-major
    var o = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) {
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
    return o;
  }
  function matVec(m, v) {
    return [
      m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
      m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
      m[6] * v[0] + m[7] * v[1] + m[8] * v[2]
    ];
  }
  function axisMat(axis, rad) {
    var c = Math.cos(rad), sn = Math.sin(rad);
    if (axis === 'x') return [1, 0, 0, 0, c, -sn, 0, sn, c];
    if (axis === 'y') return [c, 0, sn, 0, 1, 0, -sn, 0, c];
    return [c, -sn, 0, sn, c, 0, 0, 0, 1];
  }
  var IDENT = [1, 0, 0, 0, 1, 0, 0, 0, 1];

  // geometric rotation matrix for a cube rotation token x / y / z (+ suffix)
  function tokenMat(tok) {
    var axis = tok[0];
    var suf = tok.slice(1);
    var deg = (axis === 'x' || axis === 'y' || axis === 'z') ? 90 : 0;
    // cube rotations are clockwise when looking at the +face: R-like = +90 about x in our rot90,
    // U-like = -90 about y, F-like = +90 about z (matches CubeLib MOVE_PERM semantics).
    if (axis === 'x') return axisMat('x', -Math.PI / 2);
    if (axis === 'y') return axisMat('y', -Math.PI / 2);
    if (axis === 'z') return axisMat('z', -Math.PI / 2);
    return IDENT;
  }

  // Build rotation matrix by replaying rotation tokens (ignoring normal moves)
  function rotFromTokens(tokens, upto) {
    var m = IDENT;
    var n = upto === undefined ? tokens.length : upto;
    for (var i = 0; i < n; i++) {
      var t = tokens[i];
      if (!t || /^[xyz]/.test(t) === false) continue;
      var a = t[0], suf = t.slice(1);
      var deg = 90;
      if (suf === "'") deg = -90;
      else if (suf === '2') deg = 180;
      var base = tokenMat(a);
      var mm = base;
      if (deg === -90) { mm = mulMat(base, base); mm = mulMat(mm, base); }
      else if (deg === 180) mm = mulMat(base, base);
      m = mulMat(mm, m);
    }
    return m;
  }

  // sticker quads in unit cube coordinates (x right, y up, z front)
  var QUADS = (function () {
    var list = [];
    for (var i = 0; i < 54; i++) {
      var p = L.STICKER_POS[i], n = L.STICKER_NORMAL[i];
      var c = [p[0] / 3, p[1] / 3, p[2] / 3];
      var ax = n[0] !== 0 ? 0 : (n[1] !== 0 ? 1 : 2);
      var u = [0, 0, 0], v = [0, 0, 0];
      var o1 = (ax + 1) % 3, o2 = (ax + 2) % 3;
      u[o1] = 1; v[o2] = 1;
      var h = 0.40;
      var nn = 0.006;
      var cc = [c[0] + n[0] * nn, c[1] + n[1] * nn, c[2] + n[2] * nn];
      function add(a, b) { return [cc[0] + u[0] * a * h + v[0] * b * h, cc[1] + u[1] * a * h + v[1] * b * h, cc[2] + u[2] * a * h + v[2] * b * h]; }
      list.push({
        idx: i, normal: [n[0], n[1], n[2]], center: cc,
        pts: [add(-1, -1), add(1, -1), add(1, 1), add(-1, 1)]
      });
    }
    return list;
  })();

  /**
   * Draw the cube.
   * @param {CanvasRenderingContext2D} ctx
   * @param {string} state 54-char facelet string
   * @param {{w:number,h:number,yaw?:number,pitch?:number,rot?:number[],scale?:number,highlight?:string,cellGap?:number}} opts
   */
  function draw(ctx, state, opts) {
    opts = opts || {};
    var w = opts.w || 240, h = opts.h || 240;
    var yaw = (opts.yaw === undefined ? -0.62 : opts.yaw);
    var pitch = (opts.pitch === undefined ? 0.52 : opts.pitch);
    var scale = opts.scale || 1;
    var R = opts.rot || IDENT;
    // view matrix: yaw about y then pitch about x
    var Rv = mulMat(axisMat('x', pitch), axisMat('y', yaw));
    var M = mulMat(Rv, R);

    var cx = w / 2, cy = h / 2 + 2;
    var f = Math.min(w, h) * 1.05 * scale; // focal length in px
    var camD = 6.2; // camera distance (cube half-size = 1, sticker extent 1.4)

    function project(p) {
      var q = matVec(M, p);
      var zc = camD - q[2]; // camera looks along -z from +z side; q[2] toward viewer
      var k = f / Math.max(0.6, zc);
      return { x: cx + q[0] * k, y: cy - q[1] * k, z: zc };
    }

    var items = [];
    for (var i = 0; i < QUADS.length; i++) {
      var qd = QUADS[i];
      var nc = matVec(M, qd.center);
      var nn = matVec(M, qd.normal);
      // visible if the face normal points toward the camera (+z side)
      var viewVec = [ -nc[0], -nc[1], camD - nc[2] ];
      var dot = nn[0] * viewVec[0] + nn[1] * viewVec[1] + nn[2] * viewVec[2];
      if (dot <= 0.0001) continue;
      var pts = [];
      var zsum = 0;
      var back = false;
      for (var k = 0; k < 4; k++) {
        var pp = project(qd.pts[k]);
        pts.push(pp);
        zsum += pp.z;
      }
      // light shading by normal vs light dir
      var nv = matVec(M, qd.normal);
      var lum = 0.80 + 0.20 * Math.max(0, nv[1] * 0.6 + nv[2] * 0.8);
      items.push({ idx: qd.idx, pts: pts, z: zsum / 4, lum: lum });
    }
    items.sort(function (a, b) { return b.z - a.z; });

    ctx.save();
    ctx.lineJoin = 'round';
    for (i = 0; i < items.length; i++) {
      var it = items[i];
      var col = L.COLORS[state[it.idx]] || '#666';
      ctx.beginPath();
      ctx.moveTo(it.pts[0].x, it.pts[0].y);
      for (k = 1; k < 4; k++) ctx.lineTo(it.pts[k].x, it.pts[k].y);
      ctx.closePath();
      ctx.fillStyle = shade(col, it.lum);
      ctx.fill();
      ctx.strokeStyle = 'rgba(6,10,10,0.92)';
      ctx.lineWidth = Math.max(1.2, Math.min(w, h) * 0.016);
      ctx.stroke();
    }
    ctx.restore();
  }

  function shade(hex, lum) {
    if (!/^#[0-9a-fA-F]{6}$/.test(hex)) return hex;
    var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
    r = Math.max(0, Math.min(255, Math.round(r * lum)));
    g = Math.max(0, Math.min(255, Math.round(g * lum)));
    b = Math.max(0, Math.min(255, Math.round(b * lum)));
    return 'rgb(' + r + ',' + g + ',' + b + ')';
  }

  // state after applying the first `count` tokens of the solution
  function stateAt(tokens, startState, count) {
    var s = startState || L.SOLVED;
    for (var i = 0; i < count && i < tokens.length; i++) {
      if (L.MOVE_PERM[tokens[i]]) s = L.applyPerm(s, L.MOVE_PERM[tokens[i]]);
    }
    return s;
  }

  root.Cube3D = { draw: draw, rotFromTokens: rotFromTokens, stateAt: stateAt, mulMat: mulMat, IDENT: IDENT };
})(typeof window !== 'undefined' ? window : globalThis);
