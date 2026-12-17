# assets/tflite

请将以下模型放在本目录（详细张量契约见 `../README.md`）：

| 文件名 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| `ced_tiny.tflite` | 音频 4 分类：silence / noise / snore / speech | `[1,1,n_mels,n_frames]` 或 `[1,N]` → `[1,4]` |
| `pose.tflite` | 33 关键点姿态估计 | `[1,H,W,3]` RGB → `[1,33,3/4/5]` |

- 模型缺失或不符合契约时 App 自动使用备用算法，并在监测页底部显示「备用模式：…」。
- Android 端 TFLite 运行时来自 `buildozer.spec` 的 Gradle 依赖
  `org.tensorflow:tensorflow-lite:2.16.1`（`pipeline_audio.py::TFLiteRunner` 用 PyJNIus 调用 Java Interpreter）。
- PC 端需安装 `ai-edge-litert` 或 `tflite-runtime` 才能加载真实模型做验证。
