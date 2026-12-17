# SleepWatcher 外部资产说明（必须阅读）

本工程**源代码完整、可直接在 PC 运行/测试**；但 TFLite 模型、whisper.cpp 可执行文件与
Android FFmpeg 属于第三方编译产物/权重，受体积与许可证限制，默认不随源码仓库提交。
缺少它们时 App 不会崩溃，而是显示「备用模式」提示并降级：

| 资产 | 缺失后的行为 |
| --- | --- |
| `tflite/ced_tiny.tflite` | 音频分类降级为启发式（频谱/周期性）备用算法，仍可产生打鼾/人声候选 |
| `tflite/pose.tflite` | 体动检测降级为帧差备用算法，体动曲线/翻身仍可用 |
| `whisper/ggml-*.bin` + `libwhisper.so` | 不做梦话文字转写，不产生「梦话」事件；打鼾/翻身不受影响 |
| `arm64-v8a/libffmpeg.so` | 音频片段自动降级为 16kHz WAV（事件与片段仍正常写入 JSON，可回放）；不产出含视频的 WebM |

> 本项目**仅作娱乐参考，非医疗设备**。不要将识别结果用于任何医疗诊断或治疗。

---

## 1. 音频分类模型 `tflite/ced_tiny.tflite`

代码实现见 `pipeline_audio.py::CedTinyClassifier`。模型必须是**4 类输出**：

- 输出：`[1, 4]`，类别顺序固定为 `silence, noise, snore, speech`，输出 logits 或概率均可（代码自动判断 softmax）。
- 输入（二选一）：
  1. **log-mel（推荐）**：`[1, 1, n_mels, n_frames]` 或 `[1, 1, n_frames, n_mels]`，
     `n_mels ∈ {32,40,48,64,80,96,128}`，`n_frames >= 20`。
     特征：16 kHz / 25 ms 窗 / 10 ms hop / 512 FFT / 64 维（或模型声明的维度）log-mel。
     - float32 输入：特征按整体均值方差标准化后送入；
     - int8 输入：特征 min-max 到 `[0,1]` 后按模型量化参数（scale/zero_point）量化。
     1 秒音频（默认分类窗）对应 `n_frames=101`。
  2. **波形**：`[1, N]` 且 `N >= 8000`，输入 16 kHz 归一化 float（int8 时映射到 `[0,1]`）。
- 量化：float32 或 int8；TFLite 自带量化参数（`quantizationParams`）会被读取并用于反量化。

**为什么不能直接下载官方 CED-tiny 就用？**
公开的 `mispeech/ced-tiny` 是 AudioSet 527 类、PyTorch 权重，没有官方 4 类 TFLite。
你需要将自己微调/导出的 4 类 CED-tiny（或同契约轻量分类器）转为 TFLite 并命名为 `ced_tiny.tflite`。

PC 调试可安装 Python 推理后端：`pip install ai-edge-litert` 或 `tflite-runtime`；
Android 端通过 Gradle 依赖 `org.tensorflow:tensorflow-lite:2.16.1` + PyJNIus 调用 Java `Interpreter`。

## 2. 姿态模型 `tflite/pose.tflite`

代码实现见 `pipeline_motion.py::PoseTFLiteEstimator`。

- 输入：`[1, H, W, 3]`，RGB，`H,W >= 32`，值域 `[0,1]`（float32 或 int8 量化）。
- 输出：`33 × 3`、`33 × 4` 或 `33 × 5` 个值（形状 `[1,33,3]` 等）：
  - 第 1、2 列：`x, y` 归一化到 `[0,1]`（若输出像素坐标，代码按输入尺寸自动归一化）；
  - 第 3 列：`z`（不参与判定，可填 0）；
  - 第 4 列（可选）：visibility；
  - 第 5 列（可选）：presence，会与 visibility 相乘。
- 动作分数 = 有效关键点（visibility ≥ 0.25，至少 4 个）逐帧位移的**中位数 × 100**（相当于画面宽高的百分比），
  连续 3 帧 ≥ `motion_threshold`（默认 12.0）才判定为 `turn`；中位数天然抑制单点抖动。
- 官方 `pose_landmarker_lite.task` 是「检测器 + ROI + 关键点」的多模型任务包，不能直接当单模型 `pose.tflite` 用。
  可使用自己导出的单阶段 BlazePose/关键点模型（满足上述张量契约），或保持本文件缺失使用帧差备用。

## 3. 梦话转写 whisper.cpp

放置位置：

```
assets/whisper/ggml-tiny-q5_1.bin       # 量化模型（约 31 MB，也可放其它 *.bin，自动识别）
assets/ffmpeg-android/arm64-v8a/libwhisper.so   # Android 可执行文件（见下）
```

- 模型可从 whisper.cpp 官方仓库下载，例如：
  `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin`
- Android 端需要一个 arm64 的 whisper.cpp CLI（`whisper-cli` 或旧版 `main`），静态编译并**重命名为
  `libwhisper.so`** 放入 `assets/ffmpeg-android/arm64-v8a/`。`buildozer.spec` 会把它放进 APK
  nativeLibraryDir 以便直接执行（Android 10+ 禁止执行 App 私有目录里的普通文件）。
  调用参数：`libwhisper.so -m ggml-tiny-q5_1.bin -f tmp.wav -l zh -nt -t 2`。
- PC 调试：安装/编译 whisper.cpp 后设置环境变量
  `SLEEPWATCHER_WHISPER=/path/to/whisper-cli`（可选 `SLEEPWATCHER_WHISPER_MODEL=/path/to/ggml-tiny-q5_1.bin`）。
- 只有 whisper 输出通过 `clean_transcript()` 的有效文字（汉字/字母、非空、非乱码、非常见幻觉句）才生成「梦话」事件。

## 4. Android FFmpeg

- 放置位置：`assets/ffmpeg-android/arm64-v8a/libffmpeg.so`
- 要求：Android arm64 静态可执行文件（PIE），包含 `libvpx`、`libopus` 编码器与 `webm` muxer，以及 `tcp` 协议。
  推荐基于 FFmpeg 6.x 用 NDK 25b 交叉编译后去掉 `.exe` 并重命名为 `libffmpeg.so`（**必须是可执行 ELF，不是动态库**）。
- `buildozer.spec` 的 `android.add_libs_arm64_v8a` 把该 `.so` 放入 nativeLibraryDir；
  `recorder.py::locate_ffmpeg_binary` 在 Android 上优先查找 `nativeLibraryDir/libffmpeg.so`。
- 验证命令（PC Linux/Android 均可）：`ffmpeg -hide_banner -encoders | grep -E "libvpx|libopus"`。
  FFmpeg 缺失或缺少任一编码器时自动降级为 WAV 音频片段，不会中断事件识别与保存。
- PC 调试不需要 Android 二进制：安装系统 FFmpeg 即可（`ffmpeg -version` 可运行）。

## 5. 字体

工程已内置 `assets/fonts/NotoSansSC-Regular.otf`（SIL OFL 1.1，许可证 `assets/fonts/OFL.txt`），优先用于中文界面；
如删除则自动回退到系统字体（Android `/system/fonts/NotoSansCJK-Regular.ttc` 等，Windows `msyh.ttc`/`simhei.ttf`）。
