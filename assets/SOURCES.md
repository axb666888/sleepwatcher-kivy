# 外部资产获取源（已实测验证）

> 本文档记录四类外部资产的**确切下载地址、许可证、体积、契约匹配度**。
> 链接均已联网验证；不下载大文件，只提供获取方式。
> 契约定义见 [README.md](README.md)。验证日期：2026-12-18。

## 结论速览

| 资产 | 有完全匹配的现成品？ | 许可证 | 大小 | 建议 |
| --- | --- | --- | --- | --- |
| `ced_tiny.tflite`（4 类） | ❌ 无，需映射或微调 | Apache-2.0 + AudioSet CC BY-SA 4.0 | 4.13 MB | 先做 YAMNet 521→4 映射 |
| `pose.tflite`（33 点单模型） | ❌ 无，需改架构 | Apache-2.0 | 5.78 MB | **暂缓**，保留帧差备用 |
| `ggml-tiny-q5_1.bin` | ✅ 完全匹配 | MIT | 31 MiB | 直接下载 |
| Android FFmpeg（arm64） | ⚠️ 接近，需真机验证编码器 | LGPL-2.1 | 15.7 MB | 下载 PIE 版本验证 |

---

## 1. 音频分类：YAMNet（替代 ced_tiny 的最短路径）

公开的 `mispeech/ced-tiny` 是 527 类 PyTorch 权重，**没有官方 4 类 TFLite**。
最短路径是用 Google 官方 YAMNet TFLite + 类索引映射，不改数据契约、不动 UI。

**下载地址**
- 官方：`https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite`
- 镜像：`https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet/resolve/main/yamnet.tflite`
- 分类版：`https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/audio_classification/android/lite-model_yamnet_classification_tflite_1.tflite`

**元数据**
- 大小：4,126,810 B
- SHA-256：`4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf`
- 许可证：模型 Apache-2.0（Google LLC）；521 类标签来自 AudioSet（CC BY-SA 4.0），App 若展示类名需在许可页署名

**契约匹配**
- ✅ 输入：`[1, 15600]` float32（16 kHz / 0.975 s / [-1,1]）。`pipeline_audio.py` 的 waveform 模式（`shape[-1] >= 8001`）会自动截断/补零到 15600，**完全对齐**。
- ❌ 输出：`[1, 521]` 而非 `[1,4]`，当前校验会拒绝加载。

**改造方案 A：零训练映射（推荐，约 30 行代码）**

新增 `YamnetMapperClassifier`，读 `[1,521]` 后按 AudioSet 类索引聚合到 4 类：

| 目标类 | YAMNet 索引（音频事件） |
| --- | --- |
| `silence` | 494 `Silence` |
| `snore` | 38 `Snoring`，可并入 36 `Breathing` / 37 `Wheeze` / 41 `Snort` |
| `speech` | max(0:45)，重点 0 `Speech` / 2 `Conversation` / 12 `Whispering` |
| `noise` | 507 `Noise` / 508 `Environmental noise` / 510 `Mains hum` / 514 `White noise` / 279 `Wind noise` |

注意：YAMNet 是多标签独立输出（非 softmax），需先设阈值/归一化再送现有 `_softmax` 逻辑。
缺点：夜间低信噪比下鼾声细分有限，阈值需按真机数据校准。

**改造方案 B：微调 4 类（2–4 天，效果最好）**

用 YAMNet 的 1024 维 embedding 作特征提取器，采公开鼾声数据集
（Khan 数据集 / Kaggle snoring / ESC-50 + 自采）训练 4 类浅层头，导出 `[1,15600] → [1,4]` TFLite，
命名为 `ced_tiny.tflite` 即符合现有契约。参考：
- TensorFlow Lite Model Maker 音频分类教程：<https://www.tensorflow.org/lite/models/modify/model_maker/audio_classification>
- 可复现的 2 类 168 KB 鼾声模型：<https://github.com/donhathuy/snore-recognition>
- 4 类训练范式：<https://adrianarotaru.github.io/files/snoring.pdf>

---

## 2. 姿态模型：MediaPipe Pose Landmarker（建议暂缓）

**下载地址**
- 官方：`https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`
- 固定版本：把 URL 中的 `latest` 换成 `1`（推荐 pin）

**元数据**
- 大小：5,777,746 B
- SHA-256：`59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`
- 许可证：Apache-2.0（Google LLC），Model Card: BlazePose GHUM 3D

**为什么不能直接当 `pose.tflite` 用（三重障碍）**
1. `.task` 是 ZIP 包，内含 `pose_detector.tflite`（输入 `[1,224,224,3]`）和 `pose_landmarks_detector.tflite`（输入 `[1,256,256,3]`），是**两阶段**流程：先检测人 → ROI 裁剪 → 关键点。整帧直接喂 landmark 模型会严重失准。
2. landmark 输出 `[1,195]`（39 点 × 5），而现有校验要求 `output_numel % 33 == 0`，195 % 33 = 30 → 直接拒绝。
3. 输入固定 256×256 且需 ROI 裁剪，不是普通整帧 resize。

**若一定要接**
- 解压：`python -m zipfile -e pose_landmarker_lite.task ./pose_unpacked/`
- 取 landmark 子模型，用 flatbuffer 图改写加 `SLICE` + `RESHAPE`：`[1,195]` → 取前 165 → `[1,33,5]`（前 33 组是标准关键点，33/34 为辅助跟踪点，见 MediaPipe issue #5622）
- `_preprocess` 里必须补 ROI 检测/中心裁剪，否则精度不可用
- 或走 Java `com.google.mediapipe:tasks-vision` 的 `PoseLandmarker`，通过桥接调用（架构改动，2–3 天）

**建议**：暂缓。当前帧差体动检测已可用且零依赖，姿态模型对"翻身"的增量收益有限。

---

## 3. 梦话转写：whisper.cpp（完全匹配，可直接下载）

**下载地址**
- <https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin>

**元数据**
- 大小：31 MiB（32,152,673 B）
- SHA-256：`818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7`
- 许可证：MIT（OpenAI Whisper 权重 © OpenAI；ggml 转换 © whisper.cpp）
- 中文改进可选：`ggml-base-q5_1.bin`（57 MiB）或 `ggml-small-q5_1.bin`（181 MiB），同许可证

**接入步骤**
1. 放 `assets/whisper/ggml-tiny-q5_1.bin`（`locate_whisper_model()` 自动识别 `*.bin`）
2. PC 端立即可测
3. 真机还需用 NDK 交叉编译 whisper.cpp（<https://github.com/ggml-org/whisper.cpp>）为 arm64-v8a 可执行 PIE，重命名为 `libwhisper.so` 放 `assets/ffmpeg-android/arm64-v8a/`。调用参数已对齐：`-m <模型> -f <wav> -l zh -nt -t 2`

---

## 4. Android FFmpeg（LGPL 优先）

**推荐（纯 LGPL，可商用）**
- 下载：`https://raw.githubusercontent.com/hzw1199/Android-FFmpeg-Prebuilt/main/ffmpeg-9.0/bin/ffmpeg`
- 大小：15,713,352 B（~15 MB）
- 构建：arm64-v8a，NDK r28，minSdk 28，16 KB page 兼容，`--disable-gpl --disable-nonfree`
- 许可证：LGPL-2.1。需在许可页附 FFmpeg 源码获取方式与构建配置

**必须真机验证（README 未明确列出 libvpx / libopus）**

```bash
adb shell 'LD_LIBRARY_PATH=<nativeLibraryDir> <path>/libffmpeg.so -hide_banner -encoders' | grep -E 'libvpx|libopus'
adb shell '... -muxers' | grep webm
adb shell '... -protocols' | grep tcp
```

三项都有才能产出含视频的 WebM。

**⚠️ 关键陷阱**：仓库根目录的 `libffmpeg.so`（76 MB）是真正的 ELF **共享库**（DYN，不可执行），
不能当 CLI 用。必须下载 `bin/ffmpeg` 这个 **PIE 可执行文件**，再重命名为 `libffmpeg.so` 放入资产目录。

**备选（许可证更重，不推荐）**
- `https://github.com/hoanghiephui/ffmpeg-binary-android`：静态可执行、含 libopus/webm，但 `--enable-gpl` → GPL
- `https://github.com/AlLHHH/ALH-Frame/blob/main/docs/THIRD-PARTY.md`：GPLv3，含 libvpx/libopus，~39 MB

许可证原则：只要 libvpx(BSD-3) + libopus(BSD-3) + webm，可保持纯 LGPL；一旦链 libx264/libx265 且 `--enable-gpl`，整体变 GPL，APK 分发可能要求开源整个 App。

---

## 最小可行接入顺序（收益 / 工作量比）

1. **Whisper 模型落地（0.5 天）**：下载 `ggml-tiny-q5_1.bin` → PC 端梦话转写闭环。真机 CLI 另需 NDK 编译（+1 天）。
2. **FFmpeg LGPL 版（0.5 天）**：下 `bin/ffmpeg` 重命名 → 真机验证编码器 → 不再降级 WAV，产出含视频 WebM。
3. **YAMNet 零训练映射（1 天）**：下 `yamnet.tflite` + 加适配器 → 鼾声/人声分类质量的最大单点提升。
4. **YAMNet 微调 4 类（2–4 天）**：embedding + 鼾声数据集训练 → 准确率与鲁棒性明显提升。
5. **Pose（暂缓）**：无现成匹配模型，需改架构，增量收益有限。

**诚实标注**：`ced_tiny` 与 `pose` 均**没有完全符合契约的现成模型**，只能方案 A 映射或自行训练/微调；
`whisper` 完全匹配；`FFmpeg` 接近匹配但编码器需实测。本文档未下载任何大文件。
