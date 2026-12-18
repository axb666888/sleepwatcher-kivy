# assets/tflite

本目录存放音频 / 姿态识别的 TFLite 模型。

## 当前已内置

| 文件名 | 作用 | 来源 | 许可证 | 输入 → 输出 |
| --- | --- | --- | --- | --- |
| `yamnet.tflite` | 音频 521 类预分类（已映射到 silence/noise/snore/speech） | Google MediaPipe Audio Classifier YAMNet | Apache-2.0（521 类标签来自 AudioSet，CC BY-SA 4.0） | `[15600]` 波形 → `[1,521]` |
| `yamnet_class_map.csv` | AudioSet 类别索引参考（运行时硬编码索引，不读此文件） | tensorflow/models | Apache-2.0 | — |

## 为什么用 YAMNet 而不是纯启发式

无模型时的 `HeuristicAudioClassifier` 只看「低频占比 + 周期性」两个特征，
会把**任何持续低频声**（人声基频、呼吸声、风扇声、纯音）误判成鼾声——
实测 `sine100 → snore=0.96`、`voice → snore=0.95`、`breath → snore=0.77`。

YAMNet 是在 AudioSet 上万小时真实音频上训练的大模型，第 38 类就是专门的
`Snoring`。`YamnetMapperClassifier` 只把明确的鼾声类（38 Snoring / 41 Snort /
36 Breathing / 37 Wheeze）映射为 snore，其余一律归人声 / 噪声 / 静音，
从根上消除「任何声音都判打鼾」的假识别。

## 可选增强（非必需）

| 文件名 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| `ced_tiny.tflite` | 若你微调了专属 4 类模型，可覆盖 YAMNet（4 类输出更精准） | `[1,1,n_mels,n_frames]` 或 `[1,N]` → `[1,4]` |
| `pose.tflite` | 33 关键点姿态估计（暂缓，帧差体动已可用） | `[1,H,W,3]` RGB → `[1,33,3/4/5]` |

模型加载优先级：`yamnet.tflite` → `ced_tiny.tflite` → 启发式降级。

- 模型缺失或不符合契约时 App 自动使用备用算法，并在监测页底部显示「备用模式：…」。
- Android 端 TFLite 运行时来自 `buildozer.spec` 的 Gradle 依赖
  `org.tensorflow:tensorflow-lite:2.16.1`（`pipeline_audio.py::TFLiteRunner` 用 PyJNIus 调用 Java Interpreter）。
- PC 端需安装 `ai-edge-litert` 或 `tflite-runtime` 才能加载真实模型做验证。
