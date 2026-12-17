# assets/whisper

放置 whisper.cpp 量化模型：推荐 `ggml-tiny-q5_1.bin`（本目录任意 `*.bin` 也可被自动识别）。

下载（约 31 MB）：

```bash
curl -L -o ggml-tiny-q5_1.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin
```

Android 端还需要 whisper.cpp CLI（arm64 静态可执行文件），重命名为 `libwhisper.so` 并放到
`../ffmpeg-android/arm64-v8a/libwhisper.so`（见 `../ffmpeg-android/README.md`）。
PC 调试可设置 `SLEEPWATCHER_WHISPER` / `SLEEPWATCHER_WHISPER_MODEL` 指向本机二进制与模型。
