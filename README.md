# SleepWatcher

> 仅作娱乐参考，**非医疗设备**，不能用于诊断、治疗或预防任何疾病。

Android 本地离线睡眠监测 App（Python 3.11 + Kivy + 本地 TFLite + whisper.cpp + FFmpeg）。
对标 SleepSnaps / SnoreCam 的核心体验：识别**打鼾 / 梦话 / 翻身**并支持片段回放，但**所有音视频、事件、转写都在设备本地处理，不上传云端**。

## 功能清单

- **采集**：麦克风 16 kHz 流式 PCM、摄像头低帧率（7 fps）预览 + 低光 gamma 增强；音频/视频使用同一系统时钟打时间戳。音频事件识别默认使用内置的 Google YAMNet 模型（`assets/tflite/yamnet.tflite`，Apache-2.0），把 521 个真实声学类别映射到 silence/noise/snore/speech，避免启发式规则把任何低频声都误判成鼾声；无模型时才降级到启发式算法。Android 摄像头走 `ci/recipes/camerabridge` 的 `CameraBridge.java`（Camera2 + `ImageReader` 拿 YUV_420_888 → NV21），由 `camera_bridge.py` 转成 BGR 帧并按 `SENSOR_ORIENTATION` 做方向补偿（App 固定竖屏，Kivy/SDL 的 `PythonActivity` 声明为 landscape，其 `getDefaultDisplay().getRotation()` 会虚报 90° 而抵消传感器角度，故不参与计算），绕过 p4a OpenCV 无 java bindings 的 videoio。设置页可分别开关「音频监测」「视频监测」「保存视频片段」，只开一路时另一路不启动。
- **10 秒环境校准**：启动监测前采集环境底噪，计算噪声门限用于降噪与降低误报；校准期间不产生事件、不写媒体。
- **音频 AI 管线**：
  - CED-tiny TFLite 4 分类（`silence / noise / snore / speech`），置信阈值可调（默认 0.6）；缺失模型时降级为频谱/周期性启发式。
  - 打鼾需连续 2 个 1s 窗超阈值才输出，再交给事件引擎合并。
  - `speech` 候选（开启梦话转写时）送入 whisper.cpp（每新增约 2s 增量转写 + 语句结束最终转写），仅当 `clean_transcript()` 判定为有效文字才生成「梦话」事件（空、标记、乱码、常见幻觉句丢弃）。
- **视频动作管线**：Pose TFLite 33 关键点（缺失时帧差备用）→ 关键点位移**中位数** ×100 作为动作分数 → 连续 3 帧 ≥ 阈值（默认 12.0）判定「体动 / 翻身」，过滤单点抖动。
- **事件引擎**：同类型重叠或间隔 ≤ `min_event_gap_seconds` 的检测合并、去抖动；不同类型（如同时打鼾+翻身）独立；统一 JSON 字段（起止时间戳、类型、置信度、媒体路径、梦话文本）。
- **双录制模式（单选）**：
  - **模式 A · 事件触发**：音频/视频内存环形预缓冲（1~5s 可配）→ 事件触发后写出「预缓冲 + 触发后 5s」独立 `.webm`（VP8 + Opus），安静时不写视频。**无 FFmpeg 时自动降级为纯 Python WAV**：每个事件写一条 16kHz/单声道/PCM16 `.wav` 并回填 `media_path`。**开启「保存视频片段」时**同一事件的 JPEG 帧另行封装为纯 Python 的 MJPEG/AVI（`video_clips.py` 手写 RIFF/AVI 容器），回填 `video_media_path`，不依赖任何外部二进制；可在报告页点「视频」回放、导出与删除。
  - **模式 B · 整夜连续**：单个 FFmpeg 进程持续写一条 `.webm`（视频 MJPEG 走 stdin、音频 PCM 走 `127.0.0.1` 临时 TCP，两路使用一致的起始时间轴）；事件只写入 JSON 标记，不切分视频。**无 FFmpeg 时降级为一条连续 WAV**。报告页按扩展名自动选择后端：`.webm` 走 Kivy core video（ffpyplayer 纹理），`.wav` 走 `audio_player.py` 的独立音频后端（Android 用 `android.media.MediaPlayer`，桌面/降级用 Kivy SDL2），并绘制真实 WAV 波形与播放进度。
- **声音活动标记**：每秒分类结果中，声音超过噪声门但未达到打鼾/梦话/翻身事件阈值的窗口，会合并成「声音活动」区间写入 `sound_activity` 索引。报告页时间轴用琥珀竖线标出这些时刻，点击直接跳到底稿对应时间回放；CSV 导出也包含这些行。设置页可开关。波形有声音但事件计数为 0 时，用这个功能精确定位「什么时候有异常声音」。
- **全程底稿（完整性兜底）**：无论事件检测是否命中，监测全程持续写一条低码率 WAV + 低帧率 MJPEG/AVI，默认每 5 分钟分片落盘，写入 `baseline_clips` 独立索引（不占事件片段序号，删除事件不受影响）。漏检时原始音视频仍完整保留，报告页新增「底稿音频 / 底稿视频」按钮可直接回放（多次点击轮换各分片）；设置页可关闭。监测页实时显示底稿状态，零事件停止时明确提示「底稿已保存」。
- **存储管理**：App 私有目录按 `data/YYYY-MM-DD/` 存放 `events.json` 与 `clips/`；原子写入；损坏元数据自动隔离（`events.corrupt.*.json`）；可关闭媒体保存；自动清理（3/7/14/30 天或关闭）；剩余空间预估；可用空间低于 80 MB 时自动停止并提示。
- **四个页面**：
  1. 监测主页：状态/模式/统计 → 摄像头预览 → 滚动波形 + 体动曲线 + 时间标尺 → 横向时间轴色块 → 灵敏度滑块 → 开始/停止、报告、设置。
  2. 报告 & 回放：摘要卡片、自绘播放器（视频纹理 / WAV 波形）、带彩色事件标记的进度条（点击标记/色块跳转）、事件列表（勾选、置信度、转写文本、音频回放/视频回放）、导出 CSV、导出选中媒体、**删除选中事件及关联媒体**（二次确认）。
  3. 历史记录：日期卡片列表 + 近 7 天打鼾/翻身频次折线图。
  4. 设置：默认模式、预缓冲、最小事件间隔、自动清理、梦话转写/媒体保存开关、存储占用与清理、权限入口、忽略电池优化、保活风险提示、免责声明。
- **Android 适配**：动态申请录音/相机/媒体/通知权限；`monitor` 前台服务常驻通知（`foregroundServiceType=microphone|camera`）；PARTIAL_WAKE_LOCK；忽略电池优化与系统应用设置跳转；厂商省电策略风险提示。

## 目录结构

```
sleepwatcher/
├── main.py                     # Kivy 入口、四页 Screen、自绘控件、Modal、App/控制器整合
├── foreground_service.py       # 前台服务入口 + 权限/通知/WakeLock/系统设置跳转
├── pipeline_audio.py           # 音频采集源、TFLiteRunner、CED 适配、启发式备用、whisper、波形
├── pipeline_motion.py          # 视频管线、低光增强、Pose 适配、帧差备用、体动判定
├── camera_bridge.py            # Android Camera2 帧源（Java 桥接 NV21 → BGR）
├── ci/recipes/camerabridge/    # CameraBridge.java（Camera2 + ImageReader + HandlerThread）
├── event_engine.py             # 事件合并/去抖动与标准化
├── recorder.py                 # 环形缓冲、FFmpeg 片段/连续录制、全程底稿（漏检兜底）、故障降级
├── sound_activity.py           # 声音活动记录（有声音但未成事件的时间标记）
├── storage_manager.py          # 配置、数据目录、指数/导出、清理、回放计划
├── audio_player.py             # WAV 音频回放后端与波形包络（Android MediaPlayer / Kivy SDL2）
├── video_clips.py               # 纯 Python MJPEG/AVI 事件视频片段写入
├── ui/{monitor,report,history,settings}.kv
├── assets/
│   ├── icon.png                # 应用图标
│   ├── README.md               # ★ 外部模型/二进制契约与放置方法
│   ├── tflite/                 # ced_tiny.tflite, pose.tflite（需自行放入）
│   ├── whisper/                # ggml-tiny-q5_1.bin（需自行放入）
│   ├── ffmpeg-android/arm64-v8a/  # libffmpeg.so, libwhisper.so（需自行放入）
│   └── fonts/                  # 内置 Noto Sans SC 字体 + OFL 许可证
├── tests/                      # 141 个 pytest 用例（存储/事件/管线/FFmpeg 录制/WAV 回放/视频片段/删除/方向/Camera2/Android 契约/CI）
├── config.yaml
├── requirements.txt            # PC 依赖
├── buildozer.spec              # Android 打包配置
└── README.md
```

数据流固定为：`音频流 + 视频帧 → 统一时间戳 → 音频/姿态管线 → EventEngine → Recorder/Storage → UI`。

> ⚠️ **外部资产未随源码附带**：4 类 CED-tiny / 单模型 33 关键点 `pose.tflite` / whisper 量化模型 /
> arm64 FFmpeg 与 whisper.cpp 可执行文件因体积、许可证与仓库限制未包含。缺少时 App 会显示「备用模式」
> 并继续工作（启发式音频、帧差体动）；**音频片段录制自动降级为 WAV，不需要 FFmpeg**。补齐资产后按 [`assets/README.md`](assets/README.md) 可获得 WebM 视频片段与梦话文字转写。
> 本仓库已在 PC 用真实 FFmpeg + 合成/注入数据验证全链路。Android 端已提供 **GitHub Actions 自动构建 APK**（`.github/workflows/android-build.yml`，Ubuntu 22.04 + buildozer 1.6.0 + p4a 固定提交）；本机 Windows 虽有完整 Android SDK（`D:\dev\android-sdk`），但 buildozer/p4a 不支持 Windows 构建主机，故未在本机直接编包；**真机功能测试仍需安装构建产物后按下方 8 条执行**。

## PC 调试

环境：Python 3.11~3.13（已验证 3.13.14 + Windows 10/11 + Kivy 2.3.2）。

```bash
cd sleepwatcher
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest
python -m pytest -q            # 141 passed
python main.py                 # 启动桌面窗口调试
```

说明：

- 首次启动后点击「开始监测」→ 允许权限（PC 无权限弹窗）→ 约 10 秒环境校准（按实际采集音频时长计）→「监测中」。
- PC 无摄像头时会自动提示「摄像头不可用 · 仅音频监测中」，仍可验证音频管线与界面；PC 无麦克风时降级为微弱合成底噪，不会伪造事件。
- **视频回放**依赖 `ffpyplayer`（`requirements.txt` 已包含）；**WAV 音频回放**走独立后端：Android 用系统 `MediaPlayer`，PC 用 Kivy SDL2/ffpyplayer，并在播放器区域绘制真实波形。两者都不可用时显示「播放器组件不可用」，事件列表与导出仍可用。
- 可用 `SLEEPWATCHER_DATA_DIR=/tmp/sw_data python main.py` 把私有数据目录指向别处；`SLEEPWATCHER_FFMPEG=/path/to/ffmpeg`、`SLEEPWATCHER_WHISPER=/path/to/whisper-cli` 可覆盖二进制路径。
- PC 导出默认写到 `~/Downloads/SleepWatcher`（可用 `SLEEPWATCHER_DATA_DIR` 隔离调试数据）。
- 验证 TFLite 真实模型时安装 `pip install ai-edge-litert`（或 `tflite-runtime`）并按 `assets/README.md` 放入模型。

### 自动化测试覆盖（tests/）

```bash
python -m pytest -q
```

- `test_event_engine.py`：同类合并/间隔阈值/跨类型独立/桥接合并/转写文本更新。
- `test_storage.py`：配置边界、会话与事件 JSON、片段保留、清理、周趋势、容量预估、CSV/媒体导出、模式 A/B 回放计划。
- `test_pipelines.py`：转写清洗、启发式分类（鼾声/语音/噪声/静音）、log-mel、阈值生效、连续两窗打鼾、增量+最终转写、无效文本丢弃、模型缺失降级。
- `test_motion.py`：低光增强、关键点位移中位数与单点抖动过滤、帧差分数、连续 3 帧确认、无摄像头/推理失败的降级。
- `test_pipelines.py`：YAMNet 521→4 类映射正确性（人声/噪声/纯音不误判鼾声）、分类器优先级、非 521 输出拒绝。
- `test_sound_activity.py`：声音活动窗口合并/静音与事件过滤/中文标签/存储自愈/回放标记/CSV 导出/UI 契约。
- `test_baseline_recording.py`：零事件底稿留存、分片滚动、独立序号、删除事件不影响底稿、连续模式无 FFmpeg 视频兜底、UI 可观测性契约。
- `test_recorder.py`：环形缓冲、FFmpeg 命令构造、真实 FFmpeg 的模式 A 片段（音视频/纯音频）、模式 B 连续录制（音视频/无摄像头纯音频）、FFmpeg 缺失降级。
- `test_camera_bridge.py`：NV21→BGR 双路径一致性、Camera2 帧源读循环/错误/启动失败、预热、Android 选源。
- `test_android_contract.py`：buildozer.spec 权限/服务/依赖契约、GitHub Actions 工作流契约（buildozer 命令/产物上传/Python 版本锁定/p4a 提交固定）、前台服务文件自包含、Android 原生库目录/资产目录二进制查找、PC 降级返回。
- 依赖系统 `ffmpeg`（含 libvpx、libopus）；缺失时相关用例自动 skip。

## 打包 Android APK

> **为什么本机 `D:\dev\android-sdk` 不能直接用？**
> 该 SDK 是完整的原生 Android SDK（platforms 33–36、build-tools 34–36、NDK 27.0.12077973、cmdline-tools），配合 `D:\dev\jdk17` 可供 Flutter / Gradle 项目使用。
> 但本工程是 Kivy + python-for-android（p4a），其官方构建工具 buildozer 仅支持 **Linux / macOS 主机**：
> 交叉编译 CPython、SDL2、OpenCV、FFmpeg recipe 依赖 POSIX shell、autotools 与 Linux 版 NDK 工具链，
> Windows 上的 SDK 路径即使写进 `android.sdk_path` 也无法被 p4a 驱动。因此推荐用 GitHub Actions（Ubuntu runner）自动编译，或在 WSL2/Ubuntu 中手动编译。

### 方式一（推荐）：GitHub Actions 自动构建

工作流文件：`.github/workflows/android-build.yml`（Ubuntu 22.04 + JDK 17 + buildozer 1.6.0 + p4a 固定提交）。

1. 在 GitHub 新建一个空仓库（例如 `sleepwatcher`）。
2. 把本目录推送到 `main` 分支：
   ```bash
   cd sleepwatcher
   git remote add origin https://github.com/<你的账号>/sleepwatcher-kivy.git   # 或 git@github.com:<你的账号>/sleepwatcher-kivy.git
   git push -u origin main
   ```
3. 触发方式：
   - push 到 `main` / `master` 或向它们提 PR 时自动运行（单元测试 → 构建 APK）；
   - 也可以在仓库 **Actions → Android APK CI → Run workflow** 手动触发；
   - 推送 `v*` 标签（如 `git tag v1.0.0 && git push origin v1.0.0`）时，构建成功后会额外创建 GitHub Release 并附上 APK。
4. 下载产物：进入对应运行记录，在 **Artifacts** 中下载 `sleepwatcher-debug-apk`（压缩包内为 `dist/*.apk`）；构建日志在 `buildozer-log`。
5. 安装到真机（开启 USB 调试）：
   ```bash
   adb install -r sleepwatcherapp-1.0.0-arm64-v8a-debug.apk
   ```
   若从浏览器/微信下载 APK，请允许“安装未知应用”。

说明：

- 工作流先用 `pytest` 跑单元测试，通过后才开始编包；首次构建会下载 SDK/NDK 并编译 Python、SDL2、Kivy、numpy、opencv、ffmpeg、ffpyplayer 等 recipe，通常需 40–90 分钟；命中缓存后后续构建会快很多。
- `buildozer.spec` 已固定 `python3==3.11.9,hostpython3==3.11.9`、`kivy==2.3.2` 与 `p4a.commit`，避免上游漂移；`android.api = 34`、`android.ndk = 25b`。
- 外部模型/二进制（`assets/tflite/*.tflite`、`assets/whisper/*.bin`、`assets/ffmpeg-android/arm64-v8a/libffmpeg.so`、`libwhisper.so`）不会被 `.gitignore` 排除：提交进仓库后 CI 会自动打进 APK（`android.add_libs_arm64_v8a` 打包 `.so`）。未提交时 APK 仍可安装运行，但会按 `assets/README.md` 的降级表显示「备用模式」（无模型/无转写/不保存媒体）。
- 工作流只构建 `debug` APK（debug 签名，适合真机测试）。如需分发给用户，请在仓库 Secrets 配置 release keystore 后改用 `buildozer android release`。

### 方式二：本地 Linux / WSL2 手动构建

```bash
# 1. 系统依赖（Ubuntu 22.04 示例）
sudo apt update
sudo apt install -y git zip unzip rsync openjdk-17-jdk python3-pip autoconf automake libtool \
  pkg-config zlib1g-dev libncurses-dev libtinfo6 cmake libffi-dev \
  libssl-dev libltdl-dev libbz2-dev liblzma-dev

python3 -m pip install "buildozer==1.6.0" "cython<3.1"

# 2. 放入外部资产（见 assets/README.md）：模型、whisper 模型、libffmpeg.so、libwhisper.so

# 3. 构建（首次会下载 SDK/NDK 并编译 numpy/opencv/ffpyplayer，耗时较长）
cd sleepwatcher
buildozer -v android debug

# 4. 产物与安装
ls bin/*.apk
adb install -r bin/sleepwatcherapp-1.0.0-arm64-v8a-debug.apk
```

`buildozer.spec` 关键点：

- `android.archs = arm64-v8a`、`android.api = 34`、`android.minapi = 24`、`android.ndk = 25b`。
- `requirements = python3==3.11.9,hostpython3==3.11.9,kivy==2.3.2,numpy,opencv,pyjnius,ffpyplayer,android,audiobridge`。
  PyYAML 不列入 Android 依赖（无 Android 纯 Python wheel），`storage_manager.load_config` 自带 `config.yaml` 解析兜底。
- `p4a.commit` 固定到已核对 recipe 的提交；p4a 自动下载的 SDK/NDK 位于 `~/.buildozer`（CI 已缓存），不依赖本机 `D:\dev\android-sdk`。
- `services = monitor:foreground_service.py:foreground:sticky:foregroundServiceType=microphone|camera`
  → 生成 `<运行时包名>.ServiceMonitor` 前台服务（`foreground_service.py` 通过 `getPackageName()` 动态定位）。
- `android.gradle_dependencies = org.tensorflow:tensorflow-lite:2.16.1` → 提供 Java TFLite `Interpreter`。
- `android.add_libs_arm64_v8a = assets/ffmpeg-android/arm64-v8a/*.so` → 将 `libffmpeg.so`、`libwhisper.so` 放进 nativeLibraryDir。
- 权限：`RECORD_AUDIO, CAMERA, FOREGROUND_SERVICE, FOREGROUND_SERVICE_MICROPHONE, FOREGROUND_SERVICE_CAMERA, POST_NOTIFICATIONS, WAKE_LOCK, REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, READ_MEDIA_AUDIO/VIDEO/IMAGES, READ/WRITE_EXTERNAL_STORAGE`。
- 音频采集不使用 `audiostream`：p4a develop 不会把 `org.audiostream.AudioIn` 编进 dex，`libaudiostream.so` 的 JNI `RegisterNatives` 会触发 ART `SIGABRT`；改由 `pyjnius` 直调 `android.media.AudioRecord`，并借助 `ci/recipes/audiobridge` 编入的 `org.sleepwatcher.AudioBridge` 在 Java 侧分配 `short[]`、回传 `byte[]`（pyjnius 1.7.0 无法把 Python 序列转成 `short[]` 参数）。`AudioBridge` 必须在 App 主线程经 `warmup_audio_bridge()` 预热：pyjnius 的 `autoclass` 用 JNI `FindClass`，其 ClassLoader 取自 Java 调用栈，纯 native 采集线程会回退到 system classloader 而报 `ClassNotFoundException`；预热结果注册进 `MetaJavaClass.jclass_register` 后子线程可直接命中。缺少 `ffpyplayer` 时事件/存储可用但播放页会显示播放器不可用。
- 如果不需要 Android 播放（仅识别+录制），可从 `requirements` 移除 `ffpyplayer`；不影响录制链路。

### 构建常见问题

- **TFLite 运行**：Python 端 `tflite-runtime` 没有 Android wheel，因此 Android 上 `TFLiteRunner` 走 Gradle 的 Java Interpreter（`pipeline_audio.py::_init_android`）。`ai-edge-litert` 等不属于 Android 依赖。
- **FFmpeg `.so` 不是动态库**：必须是可执行的 PIE 静态二进制，只是借 `lib*.so` 名字进入 nativeLibraryDir；构建前在 Linux 上 `file assets/ffmpeg-android/arm64-v8a/libffmpeg.so` 应显示 `ELF 64-bit LSB pie executable, ARM aarch64`。
- **`libwhisper.so` 参数**：调用形式 `libwhisper.so -m <ggml.bin> -f <wav> -l zh -nt -t 2`；若你的 whisper.cpp 版本输出格式不同，可调整 `WhisperCppTranscriber`。
- 本机为 Windows，未直接执行 `buildozer android debug`；已配置 GitHub Actions 工作流自动构建。若首次 CI 在某个 recipe 失败，请下载 `buildozer-log` artifact 查看具体步骤，并按日志调整 `buildozer.spec`（如 `p4a.commit`、requirements）。缓存键包含 `buildozer.spec` 哈希，修改后会自动重建。
- **本地 recipe 的 Java 源码必须每次同步**：p4a 命中缓存时会打印 `sleepwatcher has compatible recipes, using this one` 并跳过所有 `recipe.build_arch()`，Gradle 直接编译缓存 dist 里 `src/main/java` 的旧 `.java`。因此 `CameraBridge.java` / `AudioBridge.java` 的改动若只提交到仓库，不会进入 `classes*.dex`（真机表现为 `bridge.rotation()` 抛异常被吞掉、方向补偿恒为 0°）。工作流的 `Sync local Java bridges into cached dist` 步骤会在打包前把 `ci/recipes/*/java/org/sleepwatcher/` 覆盖到 `dists/sleepwatcher/src/main/java/sleepwatcher/org/sleepwatcher/`（注意 p4a 会按 dist 名多加一层 `sleepwatcher/`）与 `javaclasses/sleepwatcher/org/sleepwatcher/`，并清掉 Gradle 增量 javac 产物；误同步到 `src/main/java/org/sleepwatcher/` 会产生两份同包源码、javac 报 `duplicate class`。`test_workflow_syncs_cached_java_bridges` 守护这条契约。验证方式：`dexdump <apk>/classes*.dex` 中 `Lorg/sleepwatcher/CameraBridge;` 应含 `computeRotation` 与 `rotation()`。

## 真机测试步骤（对应验收 8 条）

1. **权限**：全新安装后首次点「开始监测」应依次弹出通知/录音/相机/媒体权限；录音或相机被拒绝时应用弹出说明且不启动；允许后进入「环境校准 10s」倒计时。
2. **前台通知**：监测期间通知栏常驻「SleepWatcher 睡眠监测」并显示「环境校准中… / 睡眠监测运行中」；点停止后通知消失。
3. **录制模式**：在设置中分别测试「事件触发」「整夜连续」，各完成一次包含至少 1 个事件的短监测；报告页应分别为独立片段或单条长视频，事件列表与进度条标记可用。
4. **可视化**：校准后对麦克风说话/拍手，波形实时滚动；缓慢起身/翻身（摄像头对准床面），绿色体动曲线变化并在连续 3 帧超阈值时出现绿色 `翻身` 色块；静音时事件不误触发。
5. **事件识别**：播放鼾声音频或真实打鼾应标记红色 `打鼾`；清醒说一句短话（模拟梦话）应显示蓝色 `梦话` 与转写文字（需 whisper 资产）；移动身体产生绿色 `翻身`。没有模型时底部会显示「备用模式」。
6. **回放**：报告页点播放/暂停、拖动进度条、点击彩色标记或时间轴色块应跳转到对应片段/时间；WAV 片段应显示波形并随播放高亮，能真正听到录到的声音；事件行的「视频」按钮应回放 MJPEG/AVI 画面；模式 A 可在事件列表切换不同片段；模式 B 顶部提示「整夜连续录制…」。
7. **删除/清理/导出**：报告页勾选事件→「删除选中」并二次确认后，事件、关联音频与视频片段、clips 索引一并移除；设置中切换保留周期后点「立即清理过期数据」，确认仅删除私有目录过期日期；报告页勾选事件→「导出选中媒体」，**视频**进入系统相册 `Movies/SleepWatcher`，**WAV 音频片段**进入 `Download/SleepWatcher`（按扩展名选 mime 与目录）；「导出 CSV」同样进入 `Download/SleepWatcher`（Android 10+ 通过 MediaStore，无需手动存储权限）。
8. **稳定性**：开启飞行模式（验证离线）、连接充电器整夜运行 6~8 小时；观察通知是否常驻、锁屏后是否持续写入事件/媒体、存储预估是否变化、是否因低存储自动停止并弹窗。若被厂商省电策略杀进程，请按设置页风险提示设置「自启动/不限制后台耗电」。

调试命令：

```bash
adb logcat -s python:D SleepWatcher:D
adb shell run-as org.sleepwatcher.app ls -l files/data
adb shell dumpsys activity services org.sleepwatcher.app | grep -i Monitor
```

## 关键实现约定

### 配置 `config.yaml`（默认值）

```yaml
audio_conf_threshold: 0.6      # 音频分类置信阈值
motion_threshold: 12.0         # 体动分数阈值（画面尺寸百分比，0~100）
pre_buffer_seconds: 3          # 事件前预缓冲 1~5s
min_event_gap_seconds: 2       # 同类事件合并间隔
auto_clean_days: 14            # 3/7/14/30；0=关闭
enable_speech_transcribe: true
save_media: true
default_record_mode: "event"   # event / continuous
```

设置在 App 私有目录 `preferences.json` 持久化（不修改源码内 `config.yaml`）。

- 灵敏度滑块与阈值换算：`audio_threshold = clamp(1.10 - 0.625 × audio_sens, 0.25, 0.95)`，
  `motion_threshold = clamp(60 × (1 - motion_sens), 1.5, 45.0)`；默认灵敏度 80% ↔ 0.60 / 12.0。
- 滑块/转写开关/事件间隔/预缓冲可运行中热更新；默认模式与保存媒体开关下次开始监测生效。

### 数据目录（App 私有）

```
<root>/data/2026-12-17/
  events.json          # 事件 + 片段元数据；原子替换写入
  clips/
    clip_0001_snore.webm             # 模式 A（有 FFmpeg）
    clip_0001_snore.wav              # 模式 A（无 FFmpeg，WAV 降级）
    continuous_<epoch_ms>.webm       # 模式 B（有 FFmpeg）
    continuous_<epoch_ms>.wav        # 模式 B（无 FFmpeg，WAV 降级）
<root>/tmp/            # 编码临时文件（启动时清理 6 小时前遗留）
<root>/logs/           # FFmpeg 日志（密码/隐私内容不写入）
```

`events.json` 事件字段：`id, type(snore|sleep_talk|turn), start_ts, end_ts, confidence, media_path, transcript, clip_start_ts, clip_end_ts`（及派生的 `duration`、`label`）。
`clips[]`：`{path, kind(clip|continuous), start_ts, end_ts, size_bytes, event_id?}`。

容量预估：模式 B 按 420 kbps、模式 A 按 140 kbps 估算（实际取决于画面复杂度）；可用空间低于 **80 MB** 时自动停止监测并保存已完成数据。

### 回放映射

- 模式 A：事件 `media_path` 指定独立片段，计划时取该片段 `clip_start_ts..clip_end_ts`；事件开始时刻映射到片段内偏移。
- 模式 B：整夜单文件 `continuous_*.webm` / `continuous_*.wav` 为唯一轨道；标记位置 = `(event.start_ts - clip.start_ts) / duration`；播放器加载后按真实时长重算。
- 媒体类型由扩展名判定（`media_kind`）；`.wav` 的时长直接取 WAV 头帧数，用于校准标记与进度条分母，避免 wallclock 漂移。
- 读取当天数据时按 `clips[].event_id` + 文件存在性自愈补全事件的 `media_path`，避免异步编码与停止监测的竞态导致「片段已保存但事件显示无媒体」。
- 正在监测的当天允许查看摘要/事件，但播放器提示「监测进行中…」，停止后自动刷新可回放。

### 事件合并规则

- 仅合并**相同类型**；`new.start <= existing.end + gap` 时合并，并吸收被桥接的同类事件。
- 置信度取最大；转写文本优先采用结束时间更新的非空结果，空文本不会抹掉已有梦话；媒体路径只补全不覆盖。

## 已知限制与风险

- **非医疗设备**；不能替代多导睡眠监测（PSG）或专业建议。鼾声/梦话/翻身识别为启发式/轻量模型结果，存在漏报误报。
- 开源仓库默认**不含**训练权重与 Android 二进制（见 `assets/README.md`）；需要自备满足契约的模型/二进制才能获得完整 AI、录制与转写能力。`CED-tiny` 公开权重为 527 类 AudioSet，需要微调导出为 4 类；官方 `pose_landmarker_lite.task` 是多模型任务包，不能直接当单模型 `pose.tflite`。
- 无资产时 App 会自动降级（启发式音频 / 帧差体动 / 无梦话文本 / **媒体保存为 WAV 音频片段**），并在监测页底部如实提示。
- 本机（Windows 11）已实际验证：141 项 pytest（含真实 FFmpeg 编码模式 A/B、无 FFmpeg 的 WAV 降级、WAV 回放与导出契约）、Kivy 桌面端真实启动/10 秒校准/停止、WAV 音频回放闭环（波形/播放/暂停/拖动/重播/结束）、导出、历史趋势与设置页。
- **真机（2209129SC / 6c00c97c）已验证**：`AudioRecord` 真实采集、启发式声学分类（speech/snore 概率输出）、事件写入、WAV 片段落盘与媒体回填、WAV 回放与 MediaStore 导出、Camera2 真实预览出画（640×480、`实时预览`/低光增强、帧差体动曲线）、MJPEG/AVI 片段在报告页「视频」按钮解码回放、崩溃日志为空。**#31 追加验证**：设置页「音频监测 / 视频监测 / 保存视频片段」三开关分别生效——仅视频时日志只有 `Camera2` 且不再索要麦克风权限，仅音频时只有 `AudioRecord 读线程启动` 与 `声学诊断` 且完全无 `Camera2`；关闭「保存视频片段」后低阈值（3.6）下 35s 内产生 3 个 `turn` 事件但 `video_media_path` 均为 `None`、clips 索引与 AVI 文件数不变（只预览不落盘）；报告页勾选 1 条事件→「删除选中」→「确认删除」后 events/clips/文件同步 50→49，`clip_0001_snore.wav` 与事件一并移除；帧差减去全局均值后静止环境 35s 内 0 次误判 `turn`（#30 同期为数十次）。**仍待补齐**：TFLite/whisper.cpp/Android FFmpeg 外部资产（目前为启发式音频 + 帧差体动 + WAV 片段）；MIUI 等 ROM 在系统播放器占用音频时会把后台录音静音，需保持 App 前台或配置后台白名单。
- **CI 缓存曾导致方向修复「看似提交、实则未打包」并已修复**：#31 之前 `CameraBridge.java` 的 `rotation()` / `computeRotation()` 始终没进 `classes*.dex`（`dexdump` 确认），pyjnius 调用抛异常被 `except` 吞掉，日志恒为 `方向补偿 0°`。根因是 p4a 复用缓存 dist 跳过 `recipe.build_arch()`，Gradle 编译缓存里的旧 Java；已由 `Sync local Java bridges into cached dist` 步骤修复（见「构建常见问题」）。#32 因同步目标写成 `src/main/java/org/sleepwatcher/` 触发 `duplicate class`，#33 改为 `src/main/java/sleepwatcher/org/sleepwatcher/` 后构建成功。
- **#33 真机方向验收通过**：`dexdump` 显示 `classes4.dex` 的 `CameraBridge` 已含 `rotation` 字段、`rotation()`、`computeRotation(Context, CameraCharacteristics)I` 与 `SENSOR_ORIENTATION`；启动日志为 `Camera2 采集已启动: 640x480 方向补偿 90°` 与 `首个摄像头帧到达: 640x480 -> 480x640`，实时预览中显示器/键盘/桌面全部正立；新落盘 `clip_0054_turn.avi` 经 ffprobe 为 `mjpeg/MJPG 480x640 7fps 57 帧 8.14s`，抽帧同样正立（#30 的同场景片段为侧躺 `640x480`）。音视频同开时同一事件同时产出 `clip_0053_turn.wav` 与 `clip_0054_turn.avi`，报告页「视频」回放触发 ffpyplayer `yuv420p -> rgba` 逐帧解码。
- Android 10+ 私有目录与 scoped storage 限制下，媒体导出通过 MediaStore 写入公共目录；个别 ROM 的 MediaStore 行为差异可能需要按日志调整（失败时会退回 App 私有 `exports/` 目录并返回路径）。
- 国内厂商省电/自启动策略可能在熄屏后终止进程，无法 100% 保证整夜连续运行；请按设置页提示设置后台白名单并保持充电。
- 不包含助眠音乐、闹钟、社交、广告、账号、云上传、睡眠分期或穿戴设备对接（按需求明确禁止）。

## 开发备注

- 所有 `canvas` 自绘控件（波形、体动曲线、时间轴、进度条、周趋势、播放器）均使用**窗口绝对坐标**（`self.x + …`, `self.y + …`），Kivy 的 canvas 指令不会自动按控件位置平移。
- 隐藏的 `Screen` 若保留默认 100×100 尺寸，内部自适应横向布局（`width: texture_size`）可能在 Clock 中持续振荡；`App.build()` 已统一把四个 Screen 设为窗口尺寸并监听窗口缩放。
- 播放器直接驱动 `kivy.core.video.Video` 并自绘纹理，避免 `kivy.uix.video.Video` 继承 `Image` 带来的空 Provider/加载报错与已废弃属性问题；缺少 `ffpyplayer`/`gstreamer` 时显示占位提示而不是崩溃。
