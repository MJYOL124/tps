/*
 * CubeTPS CubeLib — 3x3x3 cube simulator, OLL/PLL case library, CFOP/Roux step analysis,
 * scramble derivation and 2D net rendering. Pure JS, no dependencies.
 *
 * Facelet order: U R F D L B, each 9 stickers row-major as seen from outside that face.
 * Sticker letters: U=白 R=红 F=绿 D=黄 L=橙 B=蓝 (standard colour scheme).
 */
(function (root) {
  'use strict';

  var FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
  var FACE_INDEX = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
  var NORMALS = { U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1] };
  var AXIS = { U: ['y', 1], D: ['y', -1], R: ['x', 1], L: ['x', -1], F: ['z', 1], B: ['z', -1] };
  var OPPOSITE = { U: 'D', D: 'U', R: 'L', L: 'R', F: 'B', B: 'F' };
  var COLORS = { U: '#ffffff', R: '#d6213a', F: '#12a150', D: '#ffd500', L: '#ff7a1a', B: '#1e63d6' };
  var COLOR_NAMES = { U: '白', R: '红', F: '绿', D: '黄', L: '橙', B: '蓝' };

  /* ---------- geometry: 54 stickers in 3D (coords ×3) ---------- */

  function faceletPos(fi, r, c) {
    switch (fi) {
      case 0: return [-2 + 2 * c, 3, -2 + 2 * r];   // U
      case 1: return [3, 2 - 2 * r, 2 - 2 * c];    // R
      case 2: return [-2 + 2 * c, 2 - 2 * r, 3];   // F
      case 3: return [-2 + 2 * c, -3, 2 - 2 * r];  // D
      case 4: return [-3, 2 - 2 * r, -2 + 2 * c];  // L
      default: return [2 - 2 * c, 2 - 2 * r, -3];  // B
    }
  }

  var STICKER_POS = [];
  var STICKER_NORMAL = [];
  var STICKER_FACE = [];
  var STICKER_ROW = [];
  var STICKER_COL = [];
  var STICKER_CUBIE = [];
  var KEY_TO_INDEX = {};
  var STICKER_BY_FACE = [[], [], [], [], [], []];

  (function () {
    for (var fi = 0; fi < 6; fi++) {
      var F = FACES[fi];
      for (var r = 0; r < 3; r++) {
        for (var c = 0; c < 3; c++) {
          var idx = fi * 9 + r * 3 + c;
          var pos = faceletPos(fi, r, c);
          var nor = NORMALS[F];
          STICKER_POS[idx] = pos;
          STICKER_NORMAL[idx] = nor;
          STICKER_FACE[idx] = fi;
          STICKER_ROW[idx] = r;
          STICKER_COL[idx] = c;
          STICKER_BY_FACE[fi].push(idx);
          KEY_TO_INDEX[pos.join(',') + '|' + nor.join(',')] = idx;
          var cub = [0, 0, 0];
          var ax = nor[0] !== 0 ? 0 : (nor[1] !== 0 ? 1 : 2);
          for (var a = 0; a < 3; a++) {
            if (a === ax) cub[a] = nor[a];
            else cub[a] = pos[a] / 2;
          }
          STICKER_CUBIE[idx] = cub[0] + ',' + cub[1] + ',' + cub[2];
        }
      }
    }
  })();

  // sticker index lookup by face + row + col
  function idxOf(face, r, c) { return FACE_INDEX[face] * 9 + r * 3 + c; }

  /* ---------- rotations ---------- */

  function rot90(v, axis, deg) {
    var times = ((deg / 90) % 4 + 4) % 4;
    var x = v[0], y = v[1], z = v[2], t;
    for (var i = 0; i < times; i++) {
      if (axis === 'x') { t = [x, -z, y]; }
      else if (axis === 'y') { t = [z, y, -x]; }
      else { t = [-y, x, z]; }
      x = t[0]; y = t[1]; z = t[2];
    }
    return [x, y, z];
  }

  /* ---------- move table ---------- */

  var BASE_MOVES = {
    U: { axis: 'y', deg: -90, layers: 'pos' },
    D: { axis: 'y', deg: 90, layers: 'neg' },
    R: { axis: 'x', deg: -90, layers: 'pos' },
    L: { axis: 'x', deg: 90, layers: 'neg' },
    F: { axis: 'z', deg: -90, layers: 'pos' },
    B: { axis: 'z', deg: 90, layers: 'neg' },
    u: { axis: 'y', deg: -90, layers: 'pos0' },
    d: { axis: 'y', deg: 90, layers: 'neg0' },
    r: { axis: 'x', deg: -90, layers: 'pos0' },
    l: { axis: 'x', deg: 90, layers: 'neg0' },
    f: { axis: 'z', deg: -90, layers: 'pos0' },
    b: { axis: 'z', deg: 90, layers: 'neg0' },
    M: { axis: 'x', deg: 90, layers: 'zero' },
    E: { axis: 'y', deg: 90, layers: 'zero' },
    S: { axis: 'z', deg: -90, layers: 'zero' },
    x: { axis: 'x', deg: -90, layers: 'all' },
    y: { axis: 'y', deg: -90, layers: 'all' },
    z: { axis: 'z', deg: -90, layers: 'all' }
  };
  var AXIS_INDEX = { x: 0, y: 1, z: 2 };

  function inLayer(pos, axis, kind) {
    var c = pos[AXIS_INDEX[axis]];
    switch (kind) {
      case 'pos': return c > 0;
      case 'neg': return c < 0;
      case 'pos0': return c >= 0;
      case 'neg0': return c <= 0;
      case 'zero': return c === 0;
      default: return true;
    }
  }

  var MOVE_PERM = {}; // token -> array of 54 source indices

  function buildMovePerm(base, suffix) {
    var def = BASE_MOVES[base];
    var deg = def.deg;
    if (suffix === "'") deg = -deg;
    else if (suffix === '2') deg = deg * 2;
    var perm = new Array(54);
    for (var i = 0; i < 54; i++) {
      var pos = STICKER_POS[i], nor = STICKER_NORMAL[i];
      if (!inLayer(pos, def.axis, def.layers)) { perm[i] = i; continue; }
      var sp = rot90(pos, def.axis, -deg);
      var sn = rot90(nor, def.axis, -deg);
      var key = sp.join(',') + '|' + sn.join(',');
      var src = KEY_TO_INDEX[key];
      if (src === undefined) throw new Error('bad sticker transform ' + base + suffix + ' @' + i);
      perm[i] = src;
    }
    return perm;
  }

  (function () {
    var bases = Object.keys(BASE_MOVES);
    for (var i = 0; i < bases.length; i++) {
      var b = bases[i];
      var sufs = ['', "'", '2'];
      for (var s = 0; s < sufs.length; s++) MOVE_PERM[b + sufs[s]] = buildMovePerm(b, sufs[s]);
    }
    // Rw / Lw / ... aliases
    var wideAlias = { Uw: 'u', Dw: 'd', Rw: 'r', Lw: 'l', Fw: 'f', Bw: 'b' };
    var sufs2 = ['', "'", '2'];
    Object.keys(wideAlias).forEach(function (k) {
      for (var s = 0; s < sufs2.length; s++) MOVE_PERM[k + sufs2[s]] = MOVE_PERM[wideAlias[k] + sufs2[s]];
    });
  })();

  var SOLVED = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

  function applyPerm(state, perm) {
    var out = new Array(54);
    for (var i = 0; i < 54; i++) out[i] = state[perm[i]];
    return out.join('');
  }

  function parseAlg(str) {
    if (Array.isArray(str)) return str.slice();
    var s = String(str || '').replace(/[()\[\]]/g, ' ');
    var raw = s.split(/\s+/).filter(Boolean);
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var tok = raw[i];
      // allow "R U2" etc; split concatenated tokens like "RU" not supported intentionally
      if (!MOVE_PERM[tok]) {
        // try 3Rw style (wide 3 layers == wide on 3x3)
        var m = /^3([URFDLB]w)(['2]?)$/.exec(tok);
        if (m && MOVE_PERM[m[1] + m[2]]) tok = m[1] + m[2];
        else if (tok.indexOf('’') >= 0) continue;
        else continue;
      }
      out.push(tok);
    }
    return out;
  }

  function moveTokens(alg) {
    return typeof alg === 'string' ? parseAlg(alg) : (alg || []).slice();
  }

  function applyAlg(state, alg) {
    var toks = moveTokens(alg);
    var s = state;
    for (var i = 0; i < toks.length; i++) s = applyPerm(s, MOVE_PERM[toks[i]]);
    return s;
  }

  function invToken(t) {
    if (t.length > 1 && t[t.length - 1] === "'") return t.slice(0, -1);
    if (t[t.length - 1] === '2') return t;
    return t + "'";
  }

  function invertTokens(toks) {
    var out = [];
    for (var i = toks.length - 1; i >= 0; i--) out.push(invToken(toks[i]));
    return out;
  }

  function expandMove(t) {
    // count wide / rotation moves as one "move" for sanity
    return t;
  }

  /* ---------- cubie groups ---------- */

  var CUBIES = {}; // key -> {coords, stickers:[]}
  (function () {
    for (var i = 0; i < 54; i++) {
      var k = STICKER_CUBIE[i];
      if (!CUBIES[k]) CUBIES[k] = { stickers: [], coords: k.split(',').map(Number) };
      CUBIES[k].stickers.push(i);
    }
  })();
  var CORNER_KEYS = [], EDGE_KEYS = [], CENTER_KEYS = [];
  Object.keys(CUBIES).forEach(function (k) {
    var c = CUBIES[k].coords, zeros = (c[0] === 0 ? 1 : 0) + (c[1] === 0 ? 1 : 0) + (c[2] === 0 ? 1 : 0);
    if (zeros === 0) CORNER_KEYS.push(k);
    else if (zeros === 1) EDGE_KEYS.push(k);
    else CENTER_KEYS.push(k);
  });

  // relative colour table: each position should match the colour of its face's centre sticker
  // (handles temporary centre shifts of wide / slice moves gracefully)
  function faceCenters(state) {
    var m = {};
    for (var fi = 0; fi < 6; fi++) m[FACES[fi]] = state[fi * 9 + 4];
    return m;
  }

  function stickerOkRel(state, idx, centers) {
    var col = state[idx];
    var c = centers[FACES[STICKER_FACE[idx]]];
    return col === c;
  }

  function cubieSolvedRel(state, key, centers) {
    var cb = CUBIES[key];
    for (var i = 0; i < cb.stickers.length; i++) {
      if (!stickerOkRel(state, cb.stickers[i], centers)) return false;
    }
    return true;
  }

  function isSolved(state) { return state === SOLVED; }

  /* ---------- CFOP / Roux helpers ---------- */

  // all sticker positions of a face cross (4 edges on that face)
  var CROSS_SETS = {};
  (function () {
    for (var fi = 0; fi < 6; fi++) {
      var faceName = FACES[fi];
      var ax = NORMALS[faceName];
      var axisIdx = ax[0] !== 0 ? 0 : (ax[1] !== 0 ? 1 : 2);
      var list = [];
      EDGE_KEYS.forEach(function (k) {
        var cb = CUBIES[k];
        if (cb.coords[axisIdx] === ax[axisIdx]) {
          // edge lies on this face layer
          var stickers = cb.stickers;
          list.push(stickers[0], stickers[1]);
        }
      });
      var uniq = [];
      list.forEach(function (v) { if (uniq.indexOf(v) < 0) uniq.push(v); });
      CROSS_SETS[faceName] = uniq;
    }
  })();

  function crossSolved(state, face, centers) {
    var list = CROSS_SETS[face];
    for (var i = 0; i < list.length; i += 2) {
      var a = list[i], b = list[i + 1];
      // both stickers of the edge must match the centres of the faces they are on
      if (!stickerOkRel(state, a, centers) || !stickerOkRel(state, b, centers)) return false;
    }
    return true;
  }

  // F2L slots relative to a bottom face Df: one slot per adjacent side-face pair (FR/FL/BR/BL)
  function f2lSlotKeys(dFace) {
    var dAx = NORMALS[dFace];
    var dAxis = dAx[0] !== 0 ? 0 : (dAx[1] !== 0 ? 1 : 2);
    var sides = FACES.filter(function (f) { return f !== dFace && f !== OPPOSITE[dFace]; });
    var slots = [];
    for (var i = 0; i < sides.length; i++) {
      for (var j = i + 1; j < sides.length; j++) {
        var A = sides[i], B = sides[j];
        var aAx = NORMALS[A], bAx = NORMALS[B];
        var aAxis = aAx[0] !== 0 ? 0 : (aAx[1] !== 0 ? 1 : 2);
        var bAxis = bAx[0] !== 0 ? 0 : (bAx[1] !== 0 ? 1 : 2);
        var cornerKey = null, edgeKey = null;
        CORNER_KEYS.forEach(function (k) {
          var c = CUBIES[k].coords;
          if (c[dAxis] === dAx[dAxis] && c[aAxis] === aAx[aAxis] && c[bAxis] === bAx[bAxis]) cornerKey = k;
        });
        EDGE_KEYS.forEach(function (k) {
          var c = CUBIES[k].coords;
          if (c[dAxis] === 0 && c[aAxis] === aAx[aAxis] && c[bAxis] === bAx[bAxis]) edgeKey = k;
        });
        if (cornerKey && edgeKey) slots.push({ side: A + B, corner: cornerKey, edge: edgeKey });
      }
    }
    return slots;
  }

  // F2L solved = cross edges + all four (corner, edge) slots of the bottom two layers
  function f2lSolved(state, dFace, centers) {
    if (!crossSolved(state, dFace, centers)) return false;
    var slots = f2lSlotKeys(dFace);
    for (var i = 0; i < slots.length; i++) {
      if (!cubieSolvedRel(state, slots[i].corner, centers)) return false;
      if (!cubieSolvedRel(state, slots[i].edge, centers)) return false;
    }
    return true;
  }

  function f2lCount(state, dFace, centers) {
    var slots = f2lSlotKeys(dFace);
    var n = 0;
    for (var i = 0; i < slots.length; i++) {
      if (cubieSolvedRel(state, slots[i].corner, centers) && cubieSolvedRel(state, slots[i].edge, centers)) n++;
    }
    return n;
  }

  function llOriented(state, dFace, centers) {
    var uFace = OPPOSITE[dFace];
    var uCol = centers[uFace];
    for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) {
      if (state[idxOf(uFace, r, c)] !== uCol) return false;
    }
    return true;
  }

  // solved corner/edge cubies of the U layer (relative)
  function llCornersSolved(state, dFace, centers) {
    var uFace = OPPOSITE[dFace];
    var uAx = NORMALS[uFace];
    var uAxis = uAx[0] !== 0 ? 0 : (uAx[1] !== 0 ? 1 : 2);
    for (var i = 0; i < CORNER_KEYS.length; i++) {
      var k = CORNER_KEYS[i];
      var c = CUBIES[k].coords;
      if (c[uAxis] === uAx[uAxis]) {
        if (!cubieSolvedRel(state, k, centers)) return false;
      }
    }
    return true;
  }

  function llSolved(state, dFace, centers) {
    var uFace = OPPOSITE[dFace];
    var uAx = NORMALS[uFace];
    var uAxis = uAx[0] !== 0 ? 0 : (uAx[1] !== 0 ? 1 : 2);
    for (var i = 0; i < CORNER_KEYS.length; i++) {
      var kc = CORNER_KEYS[i];
      if (CUBIES[kc].coords[uAxis] === uAx[uAxis] && !cubieSolvedRel(state, kc, centers)) return false;
    }
    for (var j = 0; j < EDGE_KEYS.length; j++) {
      var ke = EDGE_KEYS[j];
      if (CUBIES[ke].coords[uAxis] === uAx[uAxis] && !cubieSolvedRel(state, ke, centers)) return false;
    }
    return true;
  }

  /* ---------- 1x2x3 blocks for Roux ---------- */

  // A solved 1x2x3 block: 6 cubies in a 1x2x3 box. Enumerate all boxes of shape 1x2x3.
  var BLOCK_BOXES = [];
  (function () {
    var shapes = [
      [1, 2, 3], [1, 3, 2], [2, 1, 3], [3, 1, 2], [2, 3, 1], [3, 2, 1]
    ];
    var axisRanges = [
      [-1, 0, 1]
    ];
    var crit = { x: null, y: null, z: null };
    shapes.forEach(function (sh) {
      var dims = { x: sh[0], y: sh[1], z: sh[2] };
      ['x', 'y', 'z'].forEach(function (fixedAxis) {
        if (dims[fixedAxis] !== 1) return;
        // fixed layer at -1 or +1
        [-1, 1].forEach(function (side) {
          var other = ['x', 'y', 'z'].filter(function (a) { return a !== fixedAxis; });
          var aLen = dims[other[0]], bLen = dims[other[1]];
          var startsA = aLen === 3 ? [-1] : (aLen === 2 ? [-1, 0] : [-1, 0, 1]);
          var startsB = bLen === 3 ? [-1] : (bLen === 2 ? [-1, 0] : [-1, 0, 1]);
          startsA.forEach(function (sa) {
            startsB.forEach(function (sb) {
              var keys = [];
              for (var ia = 0; ia < aLen; ia++) for (var ib = 0; ib < bLen; ib++) {
                var c = { x: 0, y: 0, z: 0 };
                c[fixedAxis] = side;
                c[other[0]] = sa + ia;
                c[other[1]] = sb + ib;
                keys.push(c.x + ',' + c.y + ',' + c.z);
              }
              var stickers = [];
              keys.forEach(function (k) {
                if (!CUBIES[k]) return;
                CUBIES[k].stickers.forEach(function (s) { stickers.push(s); });
              });
              // only keep boxes made of 2 corners + 3 edges + 1 center (the real 1x2x3 blocks)
              var corners = 0, edges = 0, centers = 0;
              keys.forEach(function (k) {
                var z = (k.split(',').map(Number)).filter(function (v) { return v === 0; }).length;
                if (z === 0) corners++; else if (z === 1) edges++; else centers++;
              });
              if (corners === 2 && edges === 3 && centers === 1) {
                BLOCK_BOXES.push({ side: fixedAxis + (side > 0 ? '+' : '-'), keys: keys, stickers: stickers });
              }
            });
          });
        });
      });
    });
  })();

  function blockSolved(state, block, centers) {
    for (var i = 0; i < block.stickers.length; i++) {
      if (!stickerOkRel(state, block.stickers[i], centers)) return false;
    }
    return true;
  }

  function countSolvedBlocks(state, centers) {
    var n = 0;
    for (var i = 0; i < BLOCK_BOXES.length; i++) if (blockSolved(state, BLOCK_BOXES[i], centers)) n++;
    return n;
  }

  // Two disjoint solved blocks (left & right) => a "two blocks" state for Roux
  function twoBlocksSolved(state, centers) {
    var solved = [];
    for (var i = 0; i < BLOCK_BOXES.length; i++) {
      if (blockSolved(state, BLOCK_BOXES[i], centers)) solved.push(BLOCK_BOXES[i]);
    }
    if (solved.length < 2) return false;
    for (var a = 0; a < solved.length; a++) {
      for (var b = a + 1; b < solved.length; b++) {
        var overlap = false;
        for (var k = 0; k < solved[a].keys.length; k++) {
          if (solved[b].keys.indexOf(solved[a].keys[k]) >= 0) { overlap = true; break; }
        }
        if (!overlap) return true;
      }
    }
    return false;
  }
  // Roux first/second blocks: 1x2x3 boxes on the left (x-) / right (x+) faces lying in the
  // bottom two layers (y <= 0), assuming U is up.
  var ROUX_LEFT = [], ROUX_RIGHT = [];
  (function () {
    for (var i = 0; i < BLOCK_BOXES.length; i++) {
      var b = BLOCK_BOXES[i];
      if (b.side !== 'x-' && b.side !== 'x+') continue;
      var low = true;
      for (var k = 0; k < b.keys.length; k++) {
        if (parseInt(b.keys[k].split(',')[1], 10) > 0) { low = false; break; }
      }
      if (!low) continue;
      if (b.side === 'x-') ROUX_LEFT.push(b); else ROUX_RIGHT.push(b);
    }
  })();
  function anyBlockSolved(list, state, centers) {
    for (var i = 0; i < list.length; i++) if (blockSolved(state, list[i], centers)) return true;
    return false;
  }
  function rouxLeftSolved(state, centers) { return anyBlockSolved(ROUX_LEFT, state, centers); }
  function rouxRightSolved(state, centers) { return anyBlockSolved(ROUX_RIGHT, state, centers); }


  /* ---------- LL signatures for OLL / PLL library ---------- */

  // "top layer" canonical gadget relative to the current bottom face: we simply use the
  // cross-face colour orientation from centres. For LL signatures, we work in the spatial
  // frame where D face is the chosen bottom face (its current centre colour = D).
  // Since our simulator generally keeps the centres solved at OLL/PLL boundaries, we use
  // U = white (opposite yellow) etc. To be independent of solver cross colour, the signature
  // is computed after re-orienting the cube so that the given bottom face is at D.

  // Build orientation mapping: rotate state so that face `from` moves to D position.
  // Simple: use cube rotations (x,y) via move tables.
  var ROTATE_TO_D = {};
  var ALL_ROTS = [];
  (function () {
    var identity = [];
    for (var i = 0; i < 54; i++) identity.push(i);
    var seen = {};
    ROTATE_TO_D['D'] = [];
    var queue = [{ perm: identity, toks: [] }];
    seen[identity.join(',')] = true;
    var moves = ['x', "x'", 'y', "y'"];
    while (queue.length) {
      var cur = queue.shift();
      ALL_ROTS.push(cur.toks);
      for (var m = 0; m < moves.length; m++) {
        var mv = MOVE_PERM[moves[m]];
        var np = new Array(54);
        for (var k = 0; k < 54; k++) np[k] = cur.perm[mv[k]];
        var key = np.join(',');
        if (seen[key]) continue;
        seen[key] = true;
        var nt = cur.toks.concat([moves[m]]);
        queue.push({ perm: np, toks: nt });
        var srcCentre = np[idxOf('D', 1, 1)];
        var srcFace = FACES[STICKER_FACE[srcCentre]];
        if (!ROTATE_TO_D[srcFace]) ROTATE_TO_D[srcFace] = nt;
      }
    }
  })();

  function rotateStateToD(state, face) {
    var toks = ROTATE_TO_D[face] || [];
    return applyAlg(state, toks);
  }

  // canonical LL signatures, built from the OLL/PLL algorithm libraries below.
  var OLL_ALGS = {
    1: "R U2 R2 F R F' U2 R' F R F'",
    2: "F R U R' U' F' Fw R U R' U' Fw'",
    3: "Fw R U R' U' Fw' U' F R U R' U' F'",
    4: "Fw R U R' U' Fw' U F R U R' U' F'",
    5: "Rw' U2 R U R' U Rw",
    6: "Rw U2 R' U' R U' Rw'",
    7: "Rw U R' U R U2 Rw'",
    8: "Lw' U' L U' L' U2 Lw",
    9: "R U R' U' R' F R2 U R' U' F'",
    10: "R U R' U R' F R F' R U2 R'",
    11: "Rw U R' U R' F R F' R U2 Rw'",
    12: "M' R' U' R U' R' U2 R U' M",
    13: "F U R U' R2 F' R U R U' R'",
    14: "R' F R U R' F' R F U' F'",
    15: "Rw' U' Rw R' U' R U Rw' U Rw",
    16: "Rw U Rw' R U R' U' Rw U' Rw'",
    17: "R U R' U R' F R F' U2 R' F R F'",
    18: "Rw U R' U R U2 Rw2 U' R U' R' U2 Rw",
    19: "Rw' R U R U R' U' M' R' F R F'",
    20: "Rw U R' U' M2 U R U' R' U' M'",
    21: "R U2 R' U' R U R' U' R U' R'",
    22: "R U2 R2 U' R2 U' R2 U2 R",
    23: "R2 D' R U2 R' D R U2 R",
    24: "Rw U R' U' Rw' F R F'",
    25: "F' Rw U R' U' Rw' F R",
    26: "R U2 R' U' R U' R'",
    27: "R U R' U R U2 R'",
    28: "Rw U R' U' Rw' R U R U' R'",
    29: "R U R' U' R U' R' F' U' F R U R'",
    30: "F R' F R2 U' R' U' R U R' F2",
    31: "R' U' F U R U' R' F' R",
    32: "L U F' U' L' U L F L'",
    33: "R U R' U' R' F R F'",
    34: "R U R2 U' R' F R U R U' F'",
    35: "R U2 R2 F R F' R U2 R'",
    36: "L' U' L U' L' U L U L F' L' F",
    37: "F R' F' R U R U' R'",
    38: "R U R' U R U' R' U' R' F R F'",
    39: "L F' L' U' L U F U' L'",
    40: "R' F R U R' U' F' U R",
    41: "R U R' U R U2 R' F R U R' U' F'",
    42: "R' U' R U' R' U2 R F R U R' U' F'",
    43: "F' U' L' U L F",
    44: "F U R U' R' F'",
    45: "F R U R' U' F'",
    46: "R' U' R' F R F' U R",
    47: "R' U' R' F R F' R' F R F' U R",
    48: "F R U R' U' R U R' U' F'",
    49: "Rw U' Rw2 U Rw2 U Rw2 U' Rw",
    50: "Rw' U Rw2 U' Rw2 U' Rw2 U Rw'",
    51: "F U R U' R' U R U' R' F'",
    52: "R U R' U R U' B U' B' R'",
    53: "Lw' U2 L U L' U' L U L' U Lw",
    54: "Rw U2 R' U' R U R' U' R U' Rw'",
    55: "R' F R U R U' R2 F' R2 U' R' U R U R'",
    56: "Rw' U' Rw U' R' U R U' R' U R Rw' U Rw",
    57: "R U R' U' M' U R U' Rw'"
  };
  var OLL_NAMES = {
    21: 'H / 双Sune', 22: 'Pi', 23: 'Headlights', 24: 'T / 变色龙', 25: 'L / 领结', 26: '反Sune', 27: 'Sune',
    28: 'Stealth / 鱼', 57: 'Mummy', 33: 'Key', 45: 'T', 31: 'Couch', 32: 'Anti-Couch', 43: 'Anti-P',
    44: 'P', 34: 'City', 46: "Seein' Headlights", 36: 'Wario', 38: 'Mario', 5: 'Lefty Square', 6: 'Righty Square',
    7: 'Lightning', 8: 'Reverse Lightning', 39: 'Fung', 40: 'Anti-Fung', 9: 'Kite', 10: 'Fish A', 35: 'Fish B', 37: 'Fish C',
    13: 'Knight A', 14: 'Knight B', 15: 'Knight C', 16: 'Knight D', 29: 'Awkward A', 30: 'Awkward B', 41: 'Awkward C', 42: 'Awkward D',
    47: 'Anti-Breakneck', 48: 'Breakneck', 49: 'Right back squeezy', 50: 'Right front squeezy', 53: 'Frying Pan', 54: 'Anti-Frying Pan',
    51: 'Bottlecap', 52: 'Rice Cooker', 55: 'Highway', 56: 'Streetlights', 1: 'Runway', 2: 'Zamboni', 3: 'Anti-Pinwheel', 4: 'Pinwheel',
    17: 'Slash', 18: 'Crown', 19: 'Bunny', 20: 'Checkers'
  };
  var PLL_ALGS = {
    Ua: "M2 U M U2 M' U M2",
    Ub: "M2 U' M U2 M' U' M2",
    H: "M2 U M2 U2 M2 U M2",
    Z: "M2 U M2 U M' U2 M2 U2 M'",
    Aa: "x R' U R' D2 R U' R' D2 R2 x'",
    Ab: "x R2 D2 R U R' D2 R U' R x'",
    T: "R U R' U' R' F R2 U' R' U' R U R' F'",
    F: "R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R",
    Ja: "x R2 F R F' R U2 r' U r U2 x'",
    Jb: "R U R' F' R U R' U' R' F R2 U' R' U'",
    Ra: "R U' R' U' R U R D R' U' R D' R' U2 R'",
    Rb: "R' U2 R U2 R' F R U R' U' R' F' R2",
    Y: "F R U' R' U' R U R' F' R U R' U' R' F R F'",
    V: "R' U R' U' R D' R' D R' U D' R2 U' R2 D R2",
    Na: "R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R'",
    Nb: "R' U R' F R F' R U' R' F' U F R U R' U' R",
    Ga: "R2 U R' U R' U' R U' R2 U' D R' U R D'",
    Gb: "R' U' R U D' R2 U R' U R U' R U' R2 D",
    Gc: "R2 U' R U' R U R' U R2 D' U R U' R' D",
    Gd: "R U R' U' D R2 U' R U' R' U R' U R2 D'",
    E: "x' L' U L D' L' U' L D L' U' L D' L' U L D x"
  };
  var PLL_NAMES = {
    Ua: 'Ua 棱', Ub: 'Ub 棱', H: 'H 棱', Z: 'Z 棱', Aa: 'Aa 角', Ab: 'Ab 角', T: 'T 型', F: 'F 型',
    Ja: 'Ja 型', Jb: 'Jb 型', Ra: 'Ra 型', Rb: 'Rb 型', Y: 'Y 型', V: 'V 型', Na: 'Na 型', Nb: 'Nb 型',
    Ga: 'Ga 型', Gb: 'Gb 型', Gc: 'Gc 型', Gd: 'Gd 型', E: 'E 型'
  };

  /* signature helpers: work on a state rotated so that `dFace` is at D */

  function llTopSig(state, dFace) {
    // U face 9 stickers + 4 side top rows (12) = 21 stickers, relative to centre colours
    var s = rotateStateToD(state, dFace);
    var c = faceCenters(s);
    var out = [];
    // U face orientation: 1 if sticker already the U centre colour
    for (var i = 0; i < 9; i++) out.push(s[i] === c.U ? '1' : '0');
    // side top rows of F, R, B, L in that cyclic order
    ['F', 'R', 'B', 'L'].forEach(function (f) {
      for (var k = 0; k < 3; k++) out.push(s[idxOf(f, 0, k)]);
    });
    return out;
  }
  function llPermSig(state, dFace) {
    var s = rotateStateToD(state, dFace);
    var out = [];
    ['F', 'R', 'B', 'L'].forEach(function (f) {
      for (var k = 0; k < 3; k++) out.push(s[idxOf(f, 0, k)]);
    });
    return out;
  }

  function rotateSig(sig, kind) {
    // U move clockwise on LL: top face rotates; side rows shift F→L? For signatures we just
    // need the 4 cyclic U-rotations of the observed pattern. Use the simulator on a solved
    // cube to know the permutation once.
    return sig;
  }

  // Compute the 4 U-rotation variants of a signature by rotating the sticker list positions.
  // We derive permutations from the move table: a signature is a list of sticker indexes
  // sampled from a state; rotating U moves stickers; we express rotated signature by applying
  // the U permutation to the sampled sticker list.
  function buildRotatedSigFn(sampleIdxList) {
    // For variant t (0..3) apply U^t to cube: state' = U^t(state), sig'_k = state'[idx_k] = state[perm[idx_k]]
    var variants = [];
    var perm = []; for (var pi = 0; pi < 54; pi++) perm.push(pi);
    for (var t = 0; t < 4; t++) {
      variants.push(sampleIdxList.map(function (idx) { return perm[idx]; }));
      perm = perm.map(function (src) { return MOVE_PERM.U[src]; });
    }
    return variants;
  }

  var OLL_SAMPLE = (function () {
    var list = [];
    for (var i = 0; i < 9; i++) list.push(i);
    ['F', 'R', 'B', 'L'].forEach(function (f) { for (var k = 0; k < 3; k++) list.push(idxOf(f, 0, k)); });
    return list;
  })();
  var PLL_SAMPLE = (function () {
    var list = [];
    ['F', 'R', 'B', 'L'].forEach(function (f) { for (var k = 0; k < 3; k++) list.push(idxOf(f, 0, k)); });
    return list;
  })();
  var OLL_VARIANTS = buildRotatedSigFn(OLL_SAMPLE);
  var PLL_VARIANTS = buildRotatedSigFn(PLL_SAMPLE);

  function colToFaceMap(state) {
    var m = {};
    for (var fi = 0; fi < 6; fi++) m[state[fi * 9 + 4]] = FACES[fi];
    return m;
  }
  function sigFromState(state, variants, isOll) {
    var best = null;
    var c2f = colToFaceMap(state);
    var uCol = state[4];
    for (var v = 0; v < variants.length; v++) {
      var idxs = variants[v];
      var str = '';
      for (var k = 0; k < idxs.length; k++) {
        var pos = idxs[k];
        var ch = state[pos];
        if (isOll) str += (ch === uCol ? '1' : '0');
        else str += (c2f[ch] || '?');
      }
      if (best === null || str < best) best = str;
    }
    return best;
  }

  var OLL_TABLE = {};
  var PLL_TABLE = {};
  var TABLE_DIAG = { ollDup: [], pllDup: [], invalid: [] };

  function registerVariant(table, diagKey, kind, id, algStr, st, checks) {
    var ok = checks(st);
    if (!ok) {
      // try cube rotations to bring the pattern into a canonical frame
      for (var ri = 0; ri < ALL_ROTS.length; ri++) {
        var rs = applyAlg(st, ALL_ROTS[ri]);
        if (checks(rs)) { st = rs; ok = true; break; }
      }
    }
    if (!ok) return false;
    var sig = sigFromState(st, kind === 'oll' ? OLL_VARIANTS : PLL_VARIANTS, kind === 'oll');
    if (table[sig] && table[sig][0].id !== id) diagKey.push(id + '==' + table[sig].map(function (x) { return x.id; }).join(','));
    var entry = kind === 'oll' ? { id: parseInt(id, 10), alg: algStr } : { id: id, alg: algStr };
    if (!table[sig]) table[sig] = [entry];
    else if (!table[sig].some(function (e) { return e.id === entry.id; })) table[sig].push(entry);
    return true;
  }

  (function () {
    Object.keys(OLL_ALGS).forEach(function (id) {
      var alg = parseAlg(OLL_ALGS[id]);
      var any = false;
      for (var j = 0; j < 4; j++) {
        var base = applyAlg(SOLVED, j ? new Array(j + 1).join('U ').trim() : '');
        var st = applyAlg(base, invertTokens(alg));
        var checks = function (s) {
          return centersOk(s) && f2lSolved(s, 'D', faceCenters(s)) && !llOriented(s, 'D', faceCenters(s));
        };
        if (registerVariant(OLL_TABLE, TABLE_DIAG.ollDup, 'oll', id, OLL_ALGS[id], st, checks)) any = true;
      }
      if (!any) TABLE_DIAG.invalid.push('OLL ' + id);
    });
    Object.keys(PLL_ALGS).forEach(function (id) {
      var alg = parseAlg(PLL_ALGS[id]);
      var any = false;
      for (var j = 0; j < 4; j++) {
        var base = applyAlg(SOLVED, j ? new Array(j + 1).join('U ').trim() : '');
        var st = applyAlg(base, invertTokens(alg));
        var checks = function (s) {
          return centersOk(s) && f2lSolved(s, 'D', faceCenters(s)) && llOriented(s, 'D', faceCenters(s)) && !llSolved(s, 'D', faceCenters(s));
        };
        if (registerVariant(PLL_TABLE, TABLE_DIAG.pllDup, 'pll', id, PLL_ALGS[id], st, checks)) any = true;
      }
      if (!any) TABLE_DIAG.invalid.push('PLL ' + id);
    });
  })();

  // Given a state & bottom face, recognise OLL / PLL cases (only if the state looks like a
  // valid OLL or PLL state: F2L solved and centres restored).
  function centersOk(state) {
    for (var fi = 0; fi < 6; fi++) if (state[fi * 9 + 4] !== SOLVED[fi * 9 + 4]) return false;
    return true;
  }
  function recognizeOLL(state) {
    if (!centersOk(state)) return null;
    var c = faceCenters(state);
    for (var i = 0; i < FACES.length; i++) {
      var d = FACES[i];
      if (!f2lSolved(state, d, c)) continue;
      var s = rotateStateToD(state, d);
      var c2 = faceCenters(s);
      if (llOriented(s, 'D', c2)) continue;
      if (!f2lSolved(s, 'D', c2)) continue;
      var sig = sigFromState(s, OLL_VARIANTS, true);
      if (OLL_TABLE[sig] && OLL_TABLE[sig].length) {
        var e = OLL_TABLE[sig][0];
        return { id: e.id, name: OLL_NAMES[e.id] || '', alg: e.alg, bottom: d };
      }
    }
    return null;
  }
  function recognizePLL(state) {
    if (!centersOk(state)) return null;
    var c = faceCenters(state);
    for (var i = 0; i < FACES.length; i++) {
      var d = FACES[i];
      if (!f2lSolved(state, d, c)) continue;
      var s = rotateStateToD(state, d);
      var c2 = faceCenters(s);
      if (!llOriented(s, 'D', c2)) continue;
      if (llSolved(s, 'D', c2)) continue; // already solved
      var sig = sigFromState(s, PLL_VARIANTS, false);
      if (PLL_TABLE[sig] && PLL_TABLE[sig].length) {
        var e = PLL_TABLE[sig][0];
        return { id: e.id, name: PLL_NAMES[e.id] || '', alg: e.alg, bottom: d };
      }
    }
    return null;
  }

  /* ---------- analysis: scramble + steps ---------- */

  function detectBottomFace(states, centersList) {
    var best = null, bestK = Infinity;
    for (var f = 0; f < 6; f++) {
      var face = FACES[f];
      for (var k = 0; k < states.length; k++) {
        if (f2lSolved(states[k], face, centersList[k])) {
          if (k < bestK) { bestK = k; best = face; }
          break;
        }
      }
    }
    return best || 'D';
  }

  function firstIndex(states, centersList, from, fn) {
    for (var k = Math.max(1, from); k < states.length; k++) {
      if (fn(states[k], centersList[k])) return k;
    }
    return -1;
  }

  function tokensWithTimes(solutionTokens, moveTimes) {
    // solutionTokens: array of move tokens (may include rotations x/y/z which don't consume a
    // motion move); moveTimes: array of times aligned with the non-rotation tokens.
    var out = [];
    var mi = 0;
    for (var i = 0; i < solutionTokens.length; i++) {
      var tok = solutionTokens[i];
      var isRot = /^[xyz]/.test(tok);
      var t = null;
      if (!isRot && mi < moveTimes.length) t = moveTimes[mi++];
      out.push({ m: tok, t: t });
    }
    // fill in times for rotations by interpolation
    for (var j = 0; j < out.length; j++) {
      if (out[j].t !== null) continue;
      var prev = null, next = null;
      for (var a = j - 1; a >= 0; a--) if (out[a].t !== null) { prev = out[a].t; break; }
      for (var b = j + 1; b < out.length; b++) if (out[b].t !== null) { next = out[b].t; break; }
      if (prev !== null && next !== null) out[j].t = (prev + next) / 2;
      else if (prev !== null) out[j].t = prev;
      else if (next !== null) out[j].t = next;
      else out[j].t = 0;
    }
    return out;
  }

  function fmtMs(ms) { return Math.round(ms); }

  function analyzeSolution(solutionTokens, moveTimes, opts) {
    opts = opts || {};
    var method = opts.method === 'Roux' ? 'Roux' : 'CFOP';
    var toks = solutionTokens.filter(function (t) { return MOVE_PERM[t]; });
    var hasRot = solutionTokens.some(function (t) { return /^[xyz]/.test(t); });
    var n = toks.length;
    if (!n) return null;
    // states after k real moves
    var invToks = invertTokens(toks);
    var scrambleState = applyAlg(SOLVED, invToks);
    var states = [scrambleState];
    for (var i = 0; i < n; i++) states.push(applyPerm(states[states.length - 1], MOVE_PERM[toks[i]]));
    var solvedOk = states[n] === SOLVED;
    var centersList = states.map(faceCenters);

    var timed = tokensWithTimes(solutionTokens, moveTimes || []);
    // index mapping: real move position among toks ↔ token index among timed
    var tokenIndexOfRealMove = [];
    (function () {
      var ri = 0;
      for (var ti = 0; ti < timed.length; ti++) {
        if (!/^[xyz]/.test(timed[ti].m)) { tokenIndexOfRealMove[ri] = ti; ri++; }
      }
    })();
    function realIdxToTokenStart(r) { return r < tokenIndexOfRealMove.length ? tokenIndexOfRealMove[r] : timed.length; }

    var steps = [];
    var ollCases = [], pllCases = [];
    if (method === 'CFOP') {
      var dFace = opts.bottom || detectBottomFace(states, centersList);
      var kCross = 0;
      for (var kc = 0; kc < states.length; kc++) {
        if (crossSolved(states[kc], dFace, centersList[kc])) { kCross = kc; break; }
      }
      if (kCross < 0) kCross = 0;
      var kF2L = 0;
      for (var kf = kCross; kf < states.length; kf++) {
        if (f2lSolved(states[kf], dFace, centersList[kf])) { kF2L = kf; break; }
      }
      if (kF2L < kCross) kF2L = kCross;
      var kOLL = n;
      for (var ko = kF2L; ko < states.length; ko++) {
        if (llOriented(states[ko], dFace, centersList[ko])) { kOLL = ko; break; }
      }
      var kPLL = n;
      var bounds = [0, kCross, kF2L, kOLL, kPLL];
      var meta = [
        { key: 'cross', name: 'Cross', sub: '底面十字' },
        { key: 'f2l', name: 'F2L', sub: '前两层' },
        { key: 'oll', name: 'OLL', sub: '顶层朝向' },
        { key: 'pll', name: 'PLL', sub: '顶层排列' }
      ];
      // OLL / PLL cases encountered at valid boundaries within their ranges
      var seenOll = {};
      for (var k = kF2L; k < kOLL; k++) {
        var ro = recognizeOLL(states[k]);
        if (ro && !seenOll[ro.id + '']) { seenOll[ro.id + ''] = true; ollCases.push(ro); }
      }
      var seenPll = {};
      for (var k2 = kOLL; k2 <= n; k2++) {
        var rp = recognizePLL(states[k2]);
        if (rp && !seenPll[rp.id + '']) { seenPll[rp.id + ''] = true; pllCases.push(rp); }
      }
      steps = buildSteps(bounds, meta, timed, realIdxToTokenStart, toks);
      steps[2].cases = ollCases;
      steps[3].cases = pllCases;
      return {
        method: 'CFOP', bottomFace: dFace, steps: steps, scrambleState: scrambleState,
        scrambleTokens: invToks, solvedOk: solvedOk, ollCases: ollCases, pllCases: pllCases,
        hasRotation: hasRot, timed: timed
      };
    }

    // Roux (U up, left block x=-1, right block x=+1 in the bottom two layers)
    var kLeft = firstIndex(states, centersList, 1, function (st, c) { return rouxLeftSolved(st, c); });
    if (kLeft < 0) kLeft = 1;
    var kRight = firstIndex(states, centersList, kLeft + 1, function (st, c) { return rouxRightSolved(st, c); });
    if (kRight < 0) kRight = n;
    var kCMLL = firstIndex(states, centersList, kRight, function (st, c) {
      return rouxLeftSolved(st, c) && rouxRightSolved(st, c) && llCornersSolved(st, 'D', c);
    });
    if (kCMLL < 0) kCMLL = n;
    var boundsR = [0, kLeft, kRight, kCMLL, n];
    var metaR = [
      { key: 'left', name: '左桥', sub: '1×2×3 左块' },
      { key: 'right', name: '右桥', sub: '1×2×3 右块' },
      { key: 'cmll', name: '顶部侧面', sub: '顶层角块' },
      { key: 'lse', name: '顶部完全复原', sub: '顶层棱块 LSE' }
    ];
    steps = buildSteps(boundsR, metaR, timed, realIdxToTokenStart, toks);
    return {
      method: 'Roux', bottomFace: null, steps: steps, scrambleState: scrambleState,
      scrambleTokens: invToks, solvedOk: solvedOk, ollCases: [], pllCases: [],
      hasRotation: hasRot, timed: timed
    };
  }

  function buildSteps(bounds, meta, timed, realIdxToTokenStart, toks) {
    var steps = [];
    var prevLastT = 0;
    for (var s = 0; s < meta.length; s++) {
      var a = bounds[s], b = bounds[s + 1];
      var toStart = realIdxToTokenStart(a);
      var toEnd = b > a ? realIdxToTokenStart(b) : realIdxToTokenStart(a);
      var algToks = [];
      for (var ti = toStart; ti < toEnd && ti < timed.length; ti++) algToks.push(timed[ti].m);
      // timing from timed tokens within [toStart, toEnd)
      var firstT = null, lastT = null;
      for (var j = toStart; j < toEnd && j < timed.length; j++) {
        if (firstT === null) firstT = timed[j].t;
        lastT = timed[j].t;
      }
      var activeStart = firstT !== null ? firstT : prevLastT;
      var endT = lastT !== null ? lastT : prevLastT;
      var count = 0;
      for (var r = a; r < b; r++) count++;
      var step = {
        key: meta[s].key, name: meta[s].name, sub: meta[s].sub,
        alg: algToks.join(' '),
        fromMove: a, toMove: b, count: count,
        startMs: Math.round(activeStart), endMs: Math.round(endT),
        durMs: Math.round(Math.max(0, endT - prevLastT)),
        activeMs: Math.round(Math.max(0, endT - activeStart)),
        pauseMs: Math.round(Math.max(0, activeStart - prevLastT)),
        cases: []
      };
      steps.push(step);
      if (lastT !== null) prevLastT = lastT;
      else if (b > a) prevLastT = endT;
    }
    return steps;
  }

  function fmtSolution(tokens) { return (tokens || []).join(' '); }

  /* ---------- 2D net (unfolded) SVG ---------- */

  function netSVG(state, opts) {
    opts = opts || {};
    var cell = opts.cell || 12, gap = opts.gap || 1.5;
    var w = cell * 4 + gap * 5, h = cell * 3 + gap * 4;
    var pos = {
      U: [1, 0], L: [0, 1], F: [1, 1], R: [2, 1], B: [3, 1], D: [1, 2]
    };
    var out = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' ' + h + '" width="100%" height="100%" role="img" aria-label="魔方展开图">';
    out += '<rect width="' + w + '" height="' + h + '" fill="#0b1110"/>';
    FACES.forEach(function (F) {
      var org = pos[F];
      for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) {
        var col = state[idxOf(F, r, c)];
        var x = gap + (org[0] * (cell + gap)) + c * cell + (c ? gap * 0.15 : 0);
        var y = gap + (org[1] * (cell + gap)) + r * cell + (r ? gap * 0.15 : 0);
        out += '<rect x="' + x.toFixed(2) + '" y="' + y.toFixed(2) + '" width="' + (cell - 1.5).toFixed(2) + '" height="' + (cell - 1.5).toFixed(2) + '" rx="1.4" fill="' + (COLORS[col] || '#555') + '"/>';
      }
    });
    out += '</svg>';
    return out;
  }

  /* ---------- exports ---------- */

  var api = {
    FACES: FACES, FACE_INDEX: FACE_INDEX, NORMALS: NORMALS, OPPOSITE: OPPOSITE, AXIS: AXIS,
    COLORS: COLORS, COLOR_NAMES: COLOR_NAMES,
    SOLVED: SOLVED,
    STICKER_POS: STICKER_POS, STICKER_NORMAL: STICKER_NORMAL, STICKER_FACE: STICKER_FACE,
    STICKER_ROW: STICKER_ROW, STICKER_COL: STICKER_COL, STICKER_CUBIE: STICKER_CUBIE,
    idxOf: idxOf, faceletPos: faceletPos,
    MOVE_PERM: MOVE_PERM, parseAlg: parseAlg, applyAlg: applyAlg, applyPerm: applyPerm,
    invertTokens: invertTokens, invToken: invToken,
    isSolved: isSolved, faceCenters: faceCenters,
    crossSolved: crossSolved, f2lSolved: f2lSolved, f2lCount: f2lCount, llOriented: llOriented, llSolved: llSolved, llCornersSolved: llCornersSolved,
    CUBIES: CUBIES, EDGE_KEYS: EDGE_KEYS, CORNER_KEYS: CORNER_KEYS,
    OLL_ALGS: OLL_ALGS, PLL_ALGS: PLL_ALGS, OLL_NAMES: OLL_NAMES, PLL_NAMES: PLL_NAMES,
    OLL_TABLE: OLL_TABLE, PLL_TABLE: PLL_TABLE, TABLE_DIAG: TABLE_DIAG, sigFromState: sigFromState, OLL_VARIANTS: OLL_VARIANTS, PLL_VARIANTS: PLL_VARIANTS,
    recognizeOLL: recognizeOLL, recognizePLL: recognizePLL,
    analyzeSolution: analyzeSolution, buildSteps: buildSteps, tokensWithTimes: tokensWithTimes,
    netSVG: netSVG, fmtSolution: fmtSolution,
    rotateStateToD: rotateStateToD,
    _blockBoxes: BLOCK_BOXES, ALL_ROTS: ALL_ROTS,
    countSolvedBlocks: countSolvedBlocks, twoBlocksSolved: twoBlocksSolved, llCornersSolved: llCornersSolved, rouxLeftSolved: rouxLeftSolved, rouxRightSolved: rouxRightSolved
  };

  root.CubeLib = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
