[app]

# ---------------------------------------------------------------------------
# SleepWatcher — Android arm64-v8a 打包配置（buildozer + python-for-android）
# 使用前请阅读 README.md 的「打包与真机部署」以及 assets/README.md
# ---------------------------------------------------------------------------
title = SleepWatcher
package.name = sleepwatcher
package.domain = org

source.dir = .
source.include_exts = py,kv,yaml,json,tflite,task,bin,so,ttf,otf,md,txt,png,csv
# tests 与开发期数据不进 APK；FFmpeg/whisper 二进制由 native libs 通道打包，不重复进 assets
source.exclude_dirs = tests, ci, .git, .github, .workbuddy, __pycache__, bin, data, exports, logs, tmp, .pytest_cache, _preview
source.exclude_patterns = assets/ffmpeg-android/arm64-v8a/*.so, assets/ffmpeg-android/arm64-v8a/*.a

version = 1.0.0
# 固定 App 内 Python 运行时为 3.11.9（p4a 需要 python3 与 hostpython3 版本一致；Kivy 2.3.2/Cython 兼容）
# PyYAML 不列入 Android 依赖：无 Android 纯 Python wheel，运行时 storage_manager 自带解析器兜底
# audiostream 不再列入：p4a develop 不会把 org.audiostream.AudioIn 编进 dex，
# libaudiostream.so 的 JNI RegisterNatives 会触发 ART SIGABRT；音频改由 pyjnius 直调 AudioRecord
requirements = python3==3.11.9,hostpython3==3.11.9,kivy==2.3.2,numpy,opencv,pyjnius,ffpyplayer,android,audiobridge,camerabridge

orientation = portrait
fullscreen = 0
presplash.color = #08111F
android.presplash_color = #08111F
icon.filename = %(source.dir)s/assets/icon.png

# ---------------------------------------------------------------------------
# Android SDK / NDK
# ---------------------------------------------------------------------------
android.api = 34
android.minapi = 24
android.ndk = 25b
android.archs = arm64-v8a
android.accept_sdk_license = True
android.allow_backup = False
android.debug_artifact = apk

# 同时录制与识别所需的运行时权限、前台服务与保活权限
android.permissions = RECORD_AUDIO, CAMERA, FOREGROUND_SERVICE, FOREGROUND_SERVICE_MICROPHONE, FOREGROUND_SERVICE_CAMERA, POST_NOTIFICATIONS, WAKE_LOCK, REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, READ_MEDIA_AUDIO, READ_MEDIA_VIDEO, READ_MEDIA_IMAGES, READ_EXTERNAL_STORAGE, WRITE_EXTERNAL_STORAGE

# 前台服务（Android 14+ 必须声明 foregroundServiceType）：monitor -> org.sleepwatcher.app.ServiceMonitor
services = monitor:foreground_service.py:foreground:sticky:foregroundServiceType=microphone|camera

# TFLite Java Interpreter（app 通过 PyJNIus 调用，避免依赖无法在 Android 上 pip 安装的 tflite-runtime）
android.gradle_dependencies = org.tensorflow:tensorflow-lite:2.16.1

# FFmpeg / whisper.cpp 必须编译为 arm64 PIE 可执行文件，并以 lib*.so 命名：
#   assets/ffmpeg-android/arm64-v8a/libffmpeg.so   （含 libvpx + libopus + webm muxer）
#   assets/ffmpeg-android/arm64-v8a/libwhisper.so  （whisper.cpp CLI）
# 它们会被打包进 APK 的 nativeLibraryDir，app 通过 lib*.so 路径直接 exec。
# 文件不存在时本行不添加任何 lib，APK 仍可构建，但录制不可用（会提示并继续识别事件）。
android.add_libs_arm64_v8a = assets/ffmpeg-android/arm64-v8a/*.so

android.logcat_filters = *:S python:D
# 如需把源码打到 logcat：adb logcat -s python

# 固定 python-for-android 提交，保证本地与 GitHub Actions 构建可复现
# （包含 services 的 foregroundServiceType 支持，以及 opencv 4.12 / ffmpeg 8.0.1 / ffpyplayer 4.5.1 recipe）
p4a.branch = develop
p4a.commit = 9205f9f4ba8596f55dd2842750b42f3b5729ca2f
# 本地 recipe 覆盖：python3 recipe 关闭 grp 模块探测，规避 Android API < 26 的 grp.h 隐式声明编译错误
p4a.local_recipes = ./ci/recipes

[buildozer]
log_level = 2
warn_on_root = 1
