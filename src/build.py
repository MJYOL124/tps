#!/usr/bin/env python3
"""CubeTPS 构建脚本：把 src/ 与站点资源（models / vendor / assets）装配成可部署的静态站点。

仓库布局（本脚本默认输出到仓库根目录，可直接用 GitHub Pages 托管）：
  index.html / sw.js / vision-worker.js / manifest.webmanifest  构建产物
  models/ vendor/ icons/ licenses/                              运行时资源（模型、ORT WASM、图标、许可证）
  src/                                                          源码与模板
  assets/licenses/                                              许可证全文
运行：python3 src/build.py
"""
import base64
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
TEST = PROJ / "test"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJ

# 仅清理这些构建产物，src/ assets/ docs/ icons/ 等源码与静态资源目录保持不动
GENERATED = (
    "index.html", "sw.js", "vision-worker.js", "manifest.webmanifest", "LICENSE",
)

FONTS = [
    "barlow-condensed-700.woff2",
    "barlow-condensed-800.woff2",
    "space-grotesk.woff2",
]
ORT_FILES = [
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
]
MODELS = ["finder.onnx", "refiner.onnx", "palm.onnx", "face.onnx"]

SW_TEMPLATE = r"""/* CubeTPS service worker — 离线缓存（版本随构建自动变化） */
const VERSION = 'cubetps-__VERSION__';
const PRECACHE = [
  './',
  './index.html',
  './manifest.webmanifest',
  './vision-worker.js',
  './vendor/ort.wasm.min.js',
  './vendor/ort-wasm-simd-threaded.mjs',
  './vendor/ort-wasm-simd-threaded.wasm',
  './models/finder.onnx',
  './models/refiner.onnx',
  './models/palm.onnx',
  './models/face.onnx',
  './icons/favicon-32.png',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-maskable-512.png',
  './icons/apple-touch-icon.png'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(VERSION)
      .then((cache) => cache.addAll(PRECACHE))
      .then(() => self.skipWaiting())
      .catch(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((key) => key.startsWith('cubetps-') && key !== VERSION).map((key) => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(VERSION).then((cache) => cache.put('./index.html', copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match('./index.html').then((hit) => hit || caches.match('./')).then((hit) => hit || Response.error()))
    );
    return;
  }

  event.respondWith(
    caches.match(req, { ignoreSearch: true }).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        if (res && res.ok && res.type === 'basic') {
          const copy = res.clone();
          caches.open(VERSION).then((cache) => cache.put(req, copy)).catch(() => {});
        }
        return res;
      });
    })
  );
});
"""

MANIFEST = {
    "name": "CubeTPS · 魔方 TPS 实时追踪",
    "short_name": "CubeTPS",
    "description": "打开摄像头自动框选魔方，手势计时，离线逐帧识别招式并给出 CFOP / Roux 分步、打乱展开图与 3D 复盘，统计 TPS。画面只在本机处理。",
    "lang": "zh-CN",
    "id": "./",
    "start_url": "./",
    "scope": "./",
    "display": "standalone",
    "display_override": ["standalone", "minimal-ui"],
    "orientation": "any",
    "background_color": "#06090a",
    "theme_color": "#06090a",
    "categories": ["sports", "utilities"],
    "icons": [
        {"src": "./icons/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "./icons/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {"src": "./icons/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
    ],
}


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def inline_css() -> str:
    css = read_text(ROOT / "styles.css")
    for name in FONTS:
        raw = (ROOT / "fonts" / name).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        needle = f'url("fonts/{name}")'
        if needle not in css:
            raise SystemExit(f"styles.css 缺少字体引用: {needle}")
        css = css.replace(needle, f'url("data:font/woff2;base64,{b64}")')
    if "fonts/" in css and ".woff2" in css:
        raise SystemExit("styles.css 仍有未内联的字体引用")
    return css


def find_res(rel: str, *roots: Path) -> Path:
    """按候选根目录查找运行时资源；优先 test/（开发环境），其次站点目录本身（仓库内构建）。"""
    for base in roots:
        p = base / rel
        if p.exists():
            return p
    raise SystemExit(f"缺少运行时资源: {rel}（已查找 {', '.join(str(r) for r in roots)}）")


def copy_if_needed(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in GENERATED:
        target = OUT / name
        if target.is_file():
            target.unlink()

    # 1) 拷贝运行时资源（已存在则跳过，支持仓库内原地重建）
    for name in ORT_FILES:
        copy_if_needed(find_res(f"vendor/{name}", TEST / "ort_test", OUT), OUT / "vendor" / name)
    for name in MODELS:
        copy_if_needed(find_res(f"models/{name}", TEST, OUT), OUT / "models" / name)

    # 2) 组装 index.html
    template = read_text(ROOT / "index.template.html")
    for marker in ("/*__FONTS__*/", "/*__STYLES__*/", "/*__CUBELIB__*/", "/*__CUBE3D__*/", "/*__VISION__*/", "/*__PALM_ANCHORS__*/", "/*__PALM__*/", "/*__APP__*/"):
        if template.count(marker) != 1:
            raise SystemExit(f"模板占位符异常: {marker}")
    cubelib = read_text(ROOT / "cubelib.js")
    cube3d = read_text(ROOT / "cube3d.js")
    vision = read_text(ROOT / "vision.js")
    palm_anchors = "var PALM_ANCHORS = " + read_text(ROOT / "palm_anchors.json") + ";"
    palm = read_text(ROOT / "palm.js")
    app = read_text(ROOT / "app.js")
    worker = read_text(ROOT / "vision-worker.js")
    for name, code in (("cubelib.js", cubelib), ("cube3d.js", cube3d), ("vision.js", vision), ("palm.js", palm), ("app.js", app)):
        if "</script" in code.lower():
            raise SystemExit(f"{name} 含有 </script> 字面量，不能直接内联")
    html = template
    html = html.replace("/*__FONTS__*/", "/* 字体已内联为 base64 woff2，见下方 @font-face */")
    html = html.replace("/*__STYLES__*/", inline_css())
    html = html.replace("/*__CUBELIB__*/", cubelib)
    html = html.replace("/*__CUBE3D__*/", cube3d)
    html = html.replace("/*__VISION__*/", vision)
    html = html.replace("/*__PALM_ANCHORS__*/", palm_anchors)
    html = html.replace("/*__PALM__*/", palm)
    html = html.replace("/*__APP__*/", app)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    (OUT / "vision-worker.js").write_text(worker, encoding="utf-8")

    # 3) manifest
    import json
    (OUT / "manifest.webmanifest").write_text(
        json.dumps(MANIFEST, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 4) service worker（版本号由构建内容哈希得出）
    h = hashlib.sha256()
    h.update(html.encode("utf-8"))
    h.update(worker.encode("utf-8"))
    h.update(json.dumps(MANIFEST, ensure_ascii=False).encode("utf-8"))
    h.update(read_text(ROOT / "styles.css").encode("utf-8"))
    for p in sorted((OUT / "icons").glob("*.png")):
        h.update(p.read_bytes())
    version = h.hexdigest()[:10]
    (OUT / "sw.js").write_text(SW_TEMPLATE.replace("__VERSION__", version), encoding="utf-8")

    # 5) 许可证与说明
    lic_dir = OUT / "licenses"
    lic_dir.mkdir(exist_ok=True)
    lic_src = PROJ / "assets" / "licenses"
    copy_if_needed(lic_src / "AGPL-3.0.txt", OUT / "LICENSE")
    copy_if_needed(lic_src / "MIT-ONNXRuntime.txt", lic_dir / "MIT-ONNXRuntime.txt")
    copy_if_needed(lic_src / "MIT-YuNet.txt", lic_dir / "MIT-YuNet.txt")
    copy_if_needed(lic_src / "Apache-2.0.txt", lic_dir / "Apache-2.0.txt")
    copy_if_needed(lic_src / "OFL-SpaceGrotesk.txt", lic_dir / "OFL-SpaceGrotesk.txt")
    copy_if_needed(lic_src / "OFL-BarlowCondensed.txt", lic_dir / "OFL-BarlowCondensed.txt")
    # 说明文档：仓库里根目录即最终位置，docs/ 存在时以其为准
    for name in ("NOTICE.md", "README.md"):
        src = PROJ / "docs" / name
        if src.exists() and src.resolve() != (OUT / name).resolve():
            shutil.copy2(src, OUT / name)

    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"build ok -> {OUT}")
    print(f"  version: {version}  |  index.html: {len(html) / 1024:.1f} KB  |  total: {total / 1048576:.2f} MB")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            rel = p.relative_to(OUT)
            print(f"  {str(rel):42s} {p.stat().st_size / 1024:9.1f} KB")


if __name__ == "__main__":
    main()
