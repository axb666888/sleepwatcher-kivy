"""Android 打包契约与前台服务 PC 降级测试（无需 Android 设备）。"""
import configparser
from pathlib import Path

import foreground_service as fg
import pipeline_audio as pa
import recorder as rec_mod

ROOT = Path(__file__).resolve().parents[1]


def test_buildozer_spec_contract():
    cfg = configparser.RawConfigParser()
    assert cfg.read(ROOT / "buildozer.spec", encoding="utf-8")
    app = cfg["app"]
    assert app["package.name"] == "sleepwatcher"
    assert app["package.domain"] == "org"
    assert app["android.archs"].strip() == "arm64-v8a"
    assert int(app["android.api"]) >= 34
    assert int(app["android.minapi"]) >= 24
    reqs = [r.strip() for r in app["requirements"].split(",")]
    assert "kivy" in app["requirements"] and "pyjnius" in reqs
    # audiostream 的 Java 类进不了 dex，JNI RegisterNatives 会 SIGABRT 杀进程
    assert "audiostream" not in reqs
    assert "audiobridge" in reqs  # Java 辅助类 recipe，负责 short[]/byte[] 桥接
    assert "camerabridge" in reqs  # Camera2 + ImageReader Java 辅助类 recipe
    assert "ffpyplayer" in reqs and "opencv" in reqs
    assert "tensorflow-lite" in app["android.gradle_dependencies"]
    perms = {p.strip() for p in app["android.permissions"].split(",")}
    for needed in ("RECORD_AUDIO", "CAMERA", "FOREGROUND_SERVICE", "FOREGROUND_SERVICE_MICROPHONE",
                   "FOREGROUND_SERVICE_CAMERA", "POST_NOTIFICATIONS", "WAKE_LOCK",
                   "REQUEST_IGNORE_BATTERY_OPTIMIZATIONS", "READ_MEDIA_VIDEO"):
        assert needed in perms, needed
    services = app["services"].strip()
    assert services.startswith("monitor:foreground_service.py:foreground")
    assert "foregroundServiceType=microphone|camera" in services
    assert "android.add_libs_arm64_v8a" in app and "assets/ffmpeg-android/arm64-v8a" in app["android.add_libs_arm64_v8a"]
    # 关键源码/资产文件存在
    for rel in ("main.py", "foreground_service.py", "config.yaml", "requirements.txt",
                "assets/icon.png", "ui/monitor.kv", "ui/report.kv", "ui/history.kv", "ui/settings.kv",
                "assets/README.md"):
        assert (ROOT / rel).is_file(), rel


def test_github_actions_workflow_contract():
    wf = ROOT / ".github" / "workflows" / "android-build.yml"
    assert wf.is_file()
    text = wf.read_text(encoding="utf-8")
    assert "buildozer -v android debug" in text
    assert "actions/upload-artifact@v4" in text
    assert "bin/*.apk" in text
    assert "dist/*.apk" in text
    # p4a 需要 python3 与 hostpython3 版本一致；PyYAML 无 Android wheel，不应作为依赖
    cfg = configparser.RawConfigParser()
    cfg.read(ROOT / "buildozer.spec", encoding="utf-8")
    app = cfg["app"]
    reqs = [r.strip() for r in app["requirements"].split(",")]
    assert "python3==3.11.9" in reqs and "hostpython3==3.11.9" in reqs
    assert "pyyaml" not in reqs
    assert len(app["p4a.commit"].strip()) == 40
    assert app["p4a.local_recipes"].strip() == "./ci/recipes"
    recipe = ROOT / "ci" / "recipes" / "python3" / "__init__.py"
    assert recipe.is_file()
    recipe_text = recipe.read_text(encoding="utf-8")
    assert "ac_cv_func_getgrgid=no" in recipe_text and "ac_cv_func_getgrgid_r=no" in recipe_text
    # libthorvg recipe 必须兼容 buildozer 默认 NDK r25b 的 lib64/clang 布局
    thorvg = ROOT / "ci" / "recipes" / "libthorvg" / "__init__.py"
    assert thorvg.is_file()
    thorvg_text = thorvg.read_text(encoding="utf-8")
    assert "lib64/clang" in thorvg_text and "lib/clang" in thorvg_text
    assert "glob(pattern)[0]" not in thorvg_text
    assert (ROOT / "ci" / "recipes" / "libthorvg" / "meson.patch").is_file()
    # numpy 2.3.x 在 NDK r25b 的 libc++ 下缺少 <unordered_map> 间接包含
    numpy_recipe = ROOT / "ci" / "recipes" / "numpy" / "__init__.py"
    assert numpy_recipe.is_file()
    assert "-include unordered_map" in numpy_recipe.read_text(encoding="utf-8")
    # FFmpeg 8 移除了 libavcodec/avfft.h，ffpyplayer 需要兼容头
    ffpy = ROOT / "ci" / "recipes" / "ffpyplayer" / "__init__.py"
    assert ffpy.is_file()
    ffpy_text = ffpy.read_text(encoding="utf-8")
    assert "AVFFT_COMPAT_HEADER" in ffpy_text and "libavcodec/avfft.h" in ffpy_text
    assert (ROOT / "ci" / "recipes" / "ffpyplayer" / "setup.py.patch").is_file()
    assert "version = 'v4.5.4'" in ffpy_text
    # FFmpeg 8 与 ffpyplayer 不兼容：本地 recipe 固定 FFmpeg n6.1.2
    ffmpeg_recipe = ROOT / "ci" / "recipes" / "ffmpeg" / "__init__.py"
    assert ffmpeg_recipe.is_file()
    assert "version = 'n6.1.2'" in ffmpeg_recipe.read_text(encoding="utf-8")
    assert (ROOT / "ci" / "recipes" / "ffmpeg" / "patches" / "configure.patch").is_file()
    assert "Refresh cached FFmpeg artifacts" in text
    assert "removed stale audiostream build artifacts" in text


def test_foreground_service_file_is_self_contained():
    text = (ROOT / "foreground_service.py").read_text(encoding="utf-8")
    assert "org.kivy.android.PythonService" in text
    assert "startForeground" in text
    assert "FOREGROUND_SERVICE_TYPE_MICROPHONE" in text
    assert "setAutoRestartService" in text
    # 服务文件顶层不导入 Kivy / main，避免服务进程拉起整个 UI
    for bad in ("from kivy", "import kivy", "import main", "from main"):
        assert bad not in text
    # 服务类必须与运行时包名一致（p4a 生成在 --package 下，写死会找不到类）
    assert "getPackageName()" in text and "_service_class()" in text
    assert fg._service_class().endswith(".ServiceMonitor")


def test_crash_guard_and_safe_start_contract():
    guard = ROOT / "crash_guard.py"
    assert guard.is_file()
    guard_text = guard.read_text(encoding="utf-8")
    assert "sys.excepthook" in guard_text and "threading.excepthook" in guard_text
    assert "def brief(" in guard_text and "def clear_crash(" in guard_text
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "crash_guard.install()" in main_text
    assert "_report_last_crash" in main_text
    # 崩溃摘要必须短小，能被无滚动条的模态框完整显示
    import crash_guard as cg
    assert cg.brief.__defaults__[0] <= 600


def test_permission_groups_and_camera_fallback():
    fg_text = (ROOT / "foreground_service.py").read_text(encoding="utf-8")
    # 核心权限与可选权限分组串行，避免一次性弹出多个系统对话框导致 ROM 杀进程
    assert "optional = [p for p in required_permissions()" in fg_text
    assert "_after_core" in fg_text
    assert fg.required_permissions()[:2] == fg.core_permissions()
    motion_text = (ROOT / "pipeline_motion.py").read_text(encoding="utf-8")
    assert "camera_disabled" in motion_text and "_is_android" in motion_text
    assert "Android 摄像头采集未启用" in motion_text  # 打开失败时的可读降级提示
    assert "AndroidCameraSource" in motion_text and "warmup_camera_bridge" in motion_text
    # Android 分支不碰无 java bindings 的 videoio（PC 仍保留 VideoCapture）
    assert "elif _is_android():" in motion_text
    assert "AndroidCameraSource(camera_width, camera_height, self.fps)" in motion_text
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "warmup_camera_bridge" in main_text
    java = (ROOT / "ci/recipes/camerabridge/java/org/sleepwatcher/CameraBridge.java").read_text(encoding="utf-8")
    assert "CameraManager" in java and "ImageReader" in java and "YUV_420_888" in java
    assert "public static byte[] read()" in java and "HandlerThread" in java
    # Java 侧必须真的提供方向补偿 API；否则 pyjnius 调用抛异常被吞掉，
    # AndroidCameraSource.rotation 恒为 0，预览画面侧躺。
    assert "public static int rotation()" in java
    assert "computeRotation(ctx, cc)" in java
    assert "return (sensorDeg + 360) % 360;" in java
    assert "getDefaultDisplay()" not in java
    recipe = (ROOT / "ci/recipes/camerabridge/__init__.py").read_text(encoding="utf-8")
    assert 'name = "camerabridge"' in recipe and "javaclass_dir" in recipe


def test_workflow_syncs_cached_java_bridges():
    """p4a 复用缓存 dist 会跳过 recipe build_arch，Gradle 编译的是缓存里的旧 Java。

    没有同步步骤时，CameraBridge.java 的改动永远进不了 classes*.dex
    （真机上表现为 rotation() 缺失、方向补偿恒为 0）。
    """
    wf = ROOT / ".github" / "workflows" / "android-build.yml"
    text = wf.read_text(encoding="utf-8")
    assert "- name: Sync local Java bridges into cached dist" in text
    assert 'DIST="$PLATFORM/dists/sleepwatcher"' in text
    # p4a 把 javaclass_dir 复制成 src/main/java/<dist_name>/，
    # 目标必须是带 sleepwatcher/ 段的路径，否则会出现两份同包源码。
    assert '"$DIST/src/main/java/sleepwatcher/org/sleepwatcher"' in text
    assert '"$JAVACLASSES/org/sleepwatcher"' in text
    assert 'rm -rf "$DIST/src/main/java/org/sleepwatcher"' in text
    assert "cp -a ci/recipes/audiobridge/java/org/sleepwatcher/." in text
    assert "cp -a ci/recipes/camerabridge/java/org/sleepwatcher/." in text
    assert 'rm -f "$dest"/*.java "$dest"/*.class' in text
    # 同步必须发生在 buildozer 打包之前，否则仍会用到旧 dex
    assert text.index("Sync local Java bridges into cached dist") < text.index("buildozer -v android debug")


def test_android_audio_source_uses_audiorecord():
    text = (ROOT / "pipeline_audio.py").read_text(encoding="utf-8")
    assert "android.media.AudioRecord" in text
    assert "org.sleepwatcher.AudioBridge" in text
    # pyjnius 1.7.0 没有 jarray，也不能把 Python 序列转成 short[] 参数
    assert 'jarray("h")' not in text
    assert "from audiostream import" not in text
    assert "JNI" in text and "SIGABRT" in text
    assert pa.AndroidAudioStreamSource().name == "audiorecord"
    # FindClass 依赖 Java 调用栈：纯 native 采集线程拿不到 app classloader，
    # 必须在主线程预热 autoclass 让其命中 MetaJavaClass 全局缓存。
    assert "def warmup_audio_bridge" in text and "jclass_register" in text
    assert "warmup_audio_bridge()" in text
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "warmup_audio_bridge" in main_text
    assert pa.warmup_audio_bridge() is False  # PC 上安全降级


def test_audiobridge_recipe_bundles_java_helper():
    recipe = ROOT / "ci" / "recipes" / "audiobridge" / "__init__.py"
    java = ROOT / "ci" / "recipes" / "audiobridge" / "java" / "org" / "sleepwatcher" / "AudioBridge.java"
    assert recipe.is_file() and java.is_file()
    recipe_text = recipe.read_text(encoding="utf-8")
    assert "IncludedFilesBehaviour" in recipe_text and "javaclass_dir" in recipe_text
    java_text = java.read_text(encoding="utf-8")
    assert "public static byte[] read(AudioRecord rec, int shorts)" in java_text
    assert "rec.read(buf, 0, shorts)" in java_text
    assert "package org.sleepwatcher;" in java_text
    # 采集失败与采集进度必须可见，避免再次出现「静默无数据」
    audio_text = (ROOT / "pipeline_audio.py").read_text(encoding="utf-8")
    assert "首个音频块到达" in audio_text and "已采集音频累计" in audio_text
    assert "audio_bytes" in audio_text and "audio_source_error" in audio_text


def test_pc_fallbacks_for_android_helpers(monkeypatch):
    for key in ("ANDROID_ARGUMENT", "ANDROID_PRIVATE"):
        monkeypatch.delenv(key, raising=False)
    results = []
    fg.request_runtime_permissions(lambda ok, denied: results.append((ok, denied)))
    assert results == [(True, [])]
    assert fg.start_foreground_service() is False
    fg.stop_foreground_service()
    assert fg.update_monitor_notification("测试") is None
    assert fg.acquire_wakelock() is False
    fg.release_wakelock()
    assert fg.is_ignoring_battery_optimizations() is None
    assert fg.request_ignore_battery_optimizations() is False
    assert fg.open_app_settings() is False


def test_android_binary_lookup_prefers_native_lib_dir(tmp_path, monkeypatch):
    native = tmp_path / "native"
    native.mkdir()
    assets = tmp_path / "assets"
    (assets / "ffmpeg-android" / "arm64-v8a").mkdir(parents=True)
    (assets / "whisper").mkdir(parents=True)
    # Android 原生库目录里的可执行文件
    ff = native / "libffmpeg.so"
    ff.write_bytes(b"\x7fELF" + b"0" * 64)
    wh = native / "libwhisper.so"
    wh.write_bytes(b"\x7fELF" + b"0" * 64)
    monkeypatch.setenv("SLEEPWATCHER_FFMPEG", "")
    monkeypatch.delenv("SLEEPWATCHER_FFMPEG", raising=False)
    monkeypatch.delenv("SLEEPWATCHER_WHISPER", raising=False)
    monkeypatch.delenv("SLEEPWATCHER_WHISPER_MODEL", raising=False)
    monkeypatch.setattr(rec_mod, "_is_android", lambda: True)
    monkeypatch.setattr(rec_mod, "_android_native_dir", lambda: native)
    monkeypatch.setattr(pa, "_android_native_dir", lambda: native)
    assert rec_mod.locate_ffmpeg_binary(assets, tmp_path) == ff
    assert pa.locate_whisper_binary(assets, tmp_path) == wh
    # 模型文件（>1KB）被识别
    model = assets / "whisper" / "ggml-tiny-q5_1.bin"
    model.write_bytes(b"m" * 4096)
    assert pa.locate_whisper_model(assets) == model
    transcriber = pa.WhisperCppTranscriber(assets, tmp_path)
    assert transcriber.binary == wh and transcriber.model == model and transcriber.available


def test_android_assets_dir_fallback_lookup(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    for rel in ("ffmpeg-android/arm64-v8a", "whisper"):
        (assets / rel).mkdir(parents=True)
    fallback_ff = assets / "ffmpeg-android" / "arm64-v8a" / "libffmpeg.so"
    fallback_ff.write_bytes(b"\x7fELF" + b"0" * 64)
    fallback_wh = assets / "whisper" / "whisper-cli"
    fallback_wh.write_bytes(b"\x7fELF" + b"0" * 64)
    monkeypatch.delenv("SLEEPWATCHER_FFMPEG", raising=False)
    monkeypatch.delenv("SLEEPWATCHER_WHISPER", raising=False)
    monkeypatch.setattr(rec_mod, "_is_android", lambda: True)
    monkeypatch.setattr(rec_mod, "_android_native_dir", lambda: None)
    monkeypatch.setattr(pa, "_android_native_dir", lambda: None)
    # assets 里的二进制在移动平台没有执行位时会先暂存到 root/bin 并 chmod
    found_ff = rec_mod.locate_ffmpeg_binary(assets, tmp_path)
    assert found_ff is not None and found_ff.name == "libffmpeg.so" and found_ff.is_file()
    found_wh = pa.locate_whisper_binary(assets, tmp_path)
    assert found_wh is not None and found_wh.is_file()
    if found_wh != fallback_wh:
        assert found_wh.parent == tmp_path / "bin"


def test_wav_fallback_contract():
    """Android 包不含 FFmpeg 二进制时，音频片段与连续录制都必须能保存。"""
    rec_text = (ROOT / "recorder.py").read_text(encoding="utf-8")
    assert "import wave" in rec_text
    assert "wav_fallback" in rec_text and "_encode_wav_job" in rec_text
    assert "_start_wav" in rec_text and "_write_wav_locked" in rec_text
    assert 'ext="wav"' in rec_text
    # FFmpeg 缺失时不再直接放弃片段收集
    assert "FFmpeg 缺失时不再直接放弃片段" in rec_text
    st_text = (ROOT / "storage_manager.py").read_text(encoding="utf-8")
    assert "def reserve_continuous_path(self, date_str: str, started_at: float, ext: str =" in st_text
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "音频片段 WAV" in main_text
    assert "已采集" in main_text
    audio_text = (ROOT / "pipeline_audio.py").read_text(encoding="utf-8")
    assert "声学诊断" in audio_text and "audio_seconds" in audio_text
    # WAV 保存之后必须能在报告页回放：core.video 对纯音频不会 on_load，需独立后端
    assert "create_audio_backend" in main_text and "wave_envelope" in main_text
    assert "def _draw_envelope" in main_text and "warmup_audio_player" in main_text
    player = (ROOT / "audio_player.py").read_text(encoding="utf-8")
    assert "android.media.MediaPlayer" in player and "audio_sdl2" in player
    assert "def wav_duration_seconds" in player
    assert 'plan["media_kind"]' in st_text and "media_mime(rel)" in st_text
    # pyjnius 1.7 不会自动装箱 int，ContentValues.put 必须显式传 Java 包装对象
    assert "def content_values_put" in st_text and "java.lang.Integer" in st_text


def test_baseline_recording_contract():
    """完整性兜底：默认配置必须开启底稿，存储层必须有独立索引。"""
    from storage_manager import DEFAULT_CONFIG, sanitize_config
    assert DEFAULT_CONFIG["enable_baseline_recording"] is True
    assert DEFAULT_CONFIG["baseline_segment_seconds"] == 5
    cfg = sanitize_config({})
    assert cfg["enable_baseline_recording"] is True
    storage_text = (ROOT / "storage_manager.py").read_text(encoding="utf-8")
    assert "baseline_clips" in storage_text
    assert "def attach_baseline_clip" in storage_text
    recorder_text = (ROOT / "recorder.py").read_text(encoding="utf-8")
    assert "class BaselineRecorder" in recorder_text
    assert "BASELINE_SEGMENT_SECONDS" in recorder_text
    # 底稿不得占用事件片段序号空间
    assert "_next_segment_no_locked" in recorder_text


def test_baseline_native_compatibility():
    """底稿必须能在 Android 上纯 Python 运行：不依赖 FFmpeg、不用 jarray。"""
    recorder_text = (ROOT / "recorder.py").read_text(encoding="utf-8")
    cls = recorder_text[recorder_text.index("class BaselineRecorder"):]
    cls = cls[:cls.index("\nclass Recorder")]
    assert "wave.open" in cls  # 标准库 WAV
    assert "write_mjpeg_avi" in cls  # 纯 Python AVI
    assert "locate_ffmpeg_binary" not in cls  # 不探测/不依赖外部二进制
    assert "jarray" not in cls
    # 1fps 抽帧避免手机 OOM
    assert "BASELINE_VIDEO_FPS" in cls


def test_baseline_native_compatibility():
    """底稿必须能在 Android 上纯 Python 运行：不依赖 FFmpeg、不用 jarray。"""
    recorder_text = (ROOT / "recorder.py").read_text(encoding="utf-8")
    cls = recorder_text[recorder_text.index("class BaselineRecorder"):]
    cls = cls[:cls.index("\nclass Recorder")]
    assert "wave.open" in cls  # 标准库 WAV
    assert "write_mjpeg_avi" in cls  # 纯 Python AVI
    assert "locate_ffmpeg_binary" not in cls  # 不探测/不依赖外部二进制
    assert "jarray" not in cls
    # 1fps 抽帧避免手机 OOM
    assert "BASELINE_VIDEO_FPS" in cls


def test_sound_activity_android_contract():
    """声音活动记录必须是纯 Python，且配置契约完整。"""
    from sound_activity import SoundActivityTracker
    from storage_manager import DEFAULT_CONFIG, sanitize_config
    assert DEFAULT_CONFIG["enable_sound_activity"] is True
    assert sanitize_config({'enable_sound_activity': False})['enable_sound_activity'] is False
    tracker = SoundActivityTracker()
    assert tracker.is_activity('noise', {'silence': 0.1, 'noise': 0.8}) is True
    assert tracker.is_activity('silence', {'silence': 0.95}) is False
    storage_text = (ROOT / "storage_manager.py").read_text(encoding="utf-8")
    assert "sound_activity" in storage_text and "upsert_sound_activity" in storage_text


def test_yamnet_model_bundled_and_preferred():
    """声音识别必须用 YAMNet 真模型，禁止退化为误判严重的启发式规则。"""
    from pathlib import Path
    root = ROOT
    # 模型必须随仓库提交（开箱即用，不要求用户手动放）
    assert (root / "assets" / "tflite" / "yamnet.tflite").is_file()
    assert (root / "assets" / "tflite" / "yamnet.tflite").stat().st_size > 1_000_000
    # buildozer 必须打包 tflite
    spec = (root / "buildozer.spec").read_text(encoding="utf-8")
    assert "tflite" in spec.split("source.include_exts")[1].split("\n")[0]
    # 分类器优先级：YAMNet → CED → 启发式
    text = (root / "pipeline_audio.py").read_text(encoding="utf-8")
    assert "YamnetMapperClassifier" in text
    assert "yamnet.tflite" in text
    # 映射只把明确鼾声类算 snore，其余归 noise/speech/silence
    assert "SNORE_IDS" in text and "38" in text.split("SNORE_IDS")[1][:60]
    # 启发式仍存在但仅作最终降级
    assert "HeuristicAudioClassifier" in text


def test_yamnet_not_treated_as_fallback_notice():
    """YAMNet 是真模型，UI 不能把它误标成「备用信号识别」。"""
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert '"yamnet"' in main_text and "音频 YAMNet" in main_text
    assert 'audio_model in ("ced_tiny", "yamnet", "custom")' in main_text


def test_yamnet_not_treated_as_fallback_notice():
    """YAMNet 是真模型，UI 不能把它误标成「备用信号识别」。"""
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert '"yamnet"' in main_text and "音频 YAMNet" in main_text
    assert 'audio_model in ("ced_tiny", "yamnet", "custom")' in main_text
