# assets/ffmpeg-android

把 Android arm64（PIE）可执行文件放在 `arm64-v8a/` 下并命名为 `lib*.so`，`buildozer.spec` 的
`android.add_libs_arm64_v8a = assets/ffmpeg-android/arm64-v8a/*.so` 会把它们放进 APK 的 nativeLibraryDir：

| 文件 | 要求 |
| --- | --- |
| `arm64-v8a/libffmpeg.so` | 静态 FFmpeg CLI（不要带 `.exe` 后缀，需 `chmod +x`），启用 `libvpx`、`libopus`、`webm` muxer、`tcp` 协议 |
| `arm64-v8a/libwhisper.so` | whisper.cpp CLI（静态、arm64 PIE），支持 `-m -f -l -nt -t` 参数 |

说明：

- 文件名以 `lib` 开头、`.so` 结尾是 Android 把可执行文件放进 nativeLibraryDir 的常规做法；它们实际是**可执行程序**。
- `recorder.py::locate_ffmpeg_binary` 在 Android 上优先读取 `nativeLibraryDir/libffmpeg.so`；
  也兼容 `<App 私有目录>/assets/ffmpeg-android/ffmpeg`（会尝试复制到 `bin/` 并 chmod，部分 ROM 可能禁止执行）。
- `pipeline_audio.py::locate_whisper_binary` 同理查找 `nativeLibraryDir/libwhisper.so`。
- 没有这两个文件也能构建 APK：仍可识别事件并写入 `events.json`/CSV，但不能保存媒体或转写梦话。
