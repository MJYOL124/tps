# 第三方声明（NOTICE）

CubeTPS 页面代码以 **AGPL-3.0**（GNU Affero General Public License v3.0）发布，完整许可见 `LICENSE`，各组件许可见 `licenses/`。

## 1. CubeCheck 魔方定位模型（AGPL-3.0）

- 项目：[darshanvss/cubecheck](https://github.com/darshanvss/cubecheck)
- 版权：© darshanvss
- 许可：GNU Affero General Public License v3.0
- 使用方式：`models/finder.onnx`（整帧角点检测）与 `models/refiner.onnx`（角点精修）为 CubeCheck 发布的 ONNX 模型原文件，未经修改地随本站点分发，并在浏览器本地通过 ONNX Runtime Web 推理。
- 依据 AGPL-3.0，本页面（`index.html` 内联的界面、字体与识别逻辑，以及 `vision-worker.js`、`sw.js`）同样以 AGPL-3.0 发布；如你修改并公开部署本页面，需同样公开对应源代码。

## 2. MediaPipe Palm Detection（Apache-2.0）

- 原始模型：Google MediaPipe Hands / Palm Detection（© Google LLC，Apache-2.0）
- ONNX 转换：`opencv/palm_detection_mediapipe` → `palm_detection_mediapipe_2023feb.onnx`（© OpenCV Zoo contributors，Apache-2.0）
- 许可：Apache License 2.0（全文见 `licenses/Apache-2.0.txt`）
- 使用方式：`models/palm.onnx` 原样分发，在浏览器本地通过 ONNX Runtime Web 对 0° / 90° / 180° / 270° 四个旋转视角推理，用于区分真实手掌与暖色背景、脸部，驱动手势自动计时；模型不可用时回退到肤色启发式。

## 2.1 YuNet 人脸检测（MIT）

- 项目：[opencv/opencv_zoo — face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- 模型：[face_detection_yunet_2023mar.onnx](https://huggingface.co/opencv/opencv_zoo)（© 2020 Shiqi Yu，MIT License，全文见 `licenses/MIT-YuNet.txt`）
- 使用方式：`models/face.onnx` 原样分发，在浏览器本地通过 ONNX Runtime Web 以 640×640 推理，得到人脸框后用于否决落在人脸/耳朵区域的手掌候选，避免把脸或暖色背景误判成手；该模型为可选组件，加载失败时手掌检测仍可独立工作。

## 3. ONNX Runtime Web 1.31.1（MIT）

- 项目：[microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)
- 版权：© Microsoft Corporation
- 许可：MIT License（全文见 `licenses/MIT-ONNXRuntime.txt`）
- 使用方式：`vendor/ort.wasm.min.js`、`vendor/ort-wasm-simd-threaded.mjs`、`vendor/ort-wasm-simd-threaded.wasm` 为 npm 包 `onnxruntime-web` 的 wasm-only 发行文件原样分发。

## 4. 字体（SIL Open Font License 1.1）

- **Barlow Condensed**（700 / 800）：© The Barlow Project Authors，[github.com/jpt/barlow](https://github.com/jpt/barlow) —— 全文见 `licenses/OFL-BarlowCondensed.txt`
- **Space Grotesk**（可变字重 300–700）：© The Space Grotesk Project Authors，[github.com/floriankarsten/space-grotesk](https://github.com/floriankarsten/space-grotesk) —— 全文见 `licenses/OFL-SpaceGrotesk.txt`

两款字体均以 base64 woff2 形式内联在 `index.html` 中，未做字形修改。

## 5. 说明

- 用户摄像头的画面、录像、推理与统计数据全部留在访问者本机浏览器中（复用记录与录像保存在本机 IndexedDB），站点不包含任何服务端上传或统计逻辑。
- 动作计数（转动次数）为基于画面运动峰值的估算，与 WCA 官方打乱/计时口径不同。
