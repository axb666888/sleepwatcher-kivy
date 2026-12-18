"""音频采集与本地识别管线。

音频流：麦克风 -> 0.1s PCM 分片 -> 波形 level / 录音单元
         -> 1s 窗口 -> CED-Tiny TFLite（缺失时启发式备用）-> 检测结果
         -> speech 候选 -> whisper.cpp 本地转写 -> 有效文本才算「梦话」
"""

from __future__ import annotations

import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SECONDS = 0.1
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)
CHUNK_BYTES = CHUNK_SAMPLES * 2
WINDOW_SECONDS = 1.0
WINDOW_BYTES = int(SAMPLE_RATE * WINDOW_SECONDS) * 2
CALIBRATION_SECONDS = 10.0
AUDIO_LABELS = ("silence", "noise", "snore", "speech")
DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# 送入 whisper.cpp 的完整性保护
MAX_UTTERANCE_SECONDS = 12.0
INCREMENTAL_TRANSCRIBE_CHUNKS = 2  # 每新增约 2s 人声增量转写一次，保证模式 A 能及时触发

HALLUCINATION_PHRASES = (
    "请不吝点赞", "字幕由", "字幕志愿者", "amara.org", "谢谢观看", "感谢观看",
    "thank you for watching", "thanks for watching", "subtitles by", "subscribe",
    "www.", "http://", "https://", "blank_audio", "[silence]", "未完待续",
)


class AudioPipelineError(RuntimeError):
    pass


class AudioSourceError(RuntimeError):
    pass


class TFLiteUnavailable(RuntimeError):
    pass


def _log(message: str) -> None:
    """低频诊断日志：Android 上经 Kivy Logger 输出到 logcat 的 python tag。

    音频源的失败此前被静默吞掉，导致「App 不崩但永远没有数据」。
    """
    try:
        from kivy.logger import Logger  # type: ignore

        Logger.info("SleepWatcher: " + message)
    except Exception:
        pass


def _is_android() -> bool:
    return bool(os.environ.get("ANDROID_ARGUMENT") or os.environ.get("ANDROID_PRIVATE"))


# pyjnius 的 autoclass 内部是 JNI FindClass，其 ClassLoader 取自当前 Java 调用栈。
# threading.Thread 创建的纯 native 线程没有 Java 栈帧，会回退到 system classloader
# （DexPathList[[directory "."]]），看不到 APK dex 里的自定义类 —— 表现为
# ClassNotFoundException 且音频采集线程静默退出。autoclass 结果会注册到
# MetaJavaClass.jclass_register 全局缓存，主线程预热后子线程 autoclass 直接命中。
_AUDIO_BRIDGE_CLASS = None
_BRIDGE_WARMUP_ERROR = None


def warmup_audio_bridge() -> bool:
    """在主 Python 线程（有 Java 栈帧）预加载 org.sleepwatcher.AudioBridge。

    必须在 App 主线程调用一次；重复调用幂等。返回是否可用。
    """
    global _AUDIO_BRIDGE_CLASS, _BRIDGE_WARMUP_ERROR
    if _AUDIO_BRIDGE_CLASS is not None:
        return True
    if not _is_android():
        return False
    try:
        from jnius import autoclass  # type: ignore

        _AUDIO_BRIDGE_CLASS = autoclass("org.sleepwatcher.AudioBridge")
        _BRIDGE_WARMUP_ERROR = None
        _log("AudioBridge 预热成功")
        return True
    except Exception as exc:
        _BRIDGE_WARMUP_ERROR = str(exc)
        _log(f"AudioBridge 预热失败: {exc}")
        return False


# =========================================================================== TFLite
class TFLiteRunner:
    """单输入/单输出 TFLite 运行器。

    PC：tflite_runtime / ai_edge_litert / tensorflow.lite 任一可用即可。
    Android：通过 PyJNIus 调用 org.tensorflow:tensorflow-lite 的 Java Interpreter。
    """

    def __init__(self, model_path):
        self.model_path = str(model_path)
        path = Path(self.model_path)
        if not path.is_file() or path.stat().st_size < 64:
            raise TFLiteUnavailable(f"模型文件缺失或为空: {self.model_path}")
        self._backend = "android" if _is_android() else "python"
        if self._backend == "android":
            self._init_android()
        else:
            self._init_python()
        self.input_numel = int(np.prod(self.input_shape))
        self.output_numel = int(np.prod(self.output_shape))
        if self.input_numel <= 0 or self.output_numel <= 0:
            raise TFLiteUnavailable("模型张量形状非法")

    # ------------------------------------------------------------ Python 后端
    def _init_python(self):
        interpreter_cls = None
        try:
            from ai_edge_litert.interpreter import Interpreter as interpreter_cls  # type: ignore
        except Exception:
            interpreter_cls = None
        if interpreter_cls is None:
            try:
                from tflite_runtime.interpreter import Interpreter as interpreter_cls  # type: ignore
            except Exception:
                interpreter_cls = None
        if interpreter_cls is None:
            try:
                from tensorflow.lite import Interpreter as interpreter_cls  # type: ignore
            except Exception:
                interpreter_cls = None
        if interpreter_cls is None:
            raise TFLiteUnavailable("未安装 Python TFLite 运行时（tflite_runtime / ai_edge_litert）")
        try:
            self._interp = interpreter_cls(model_path=self.model_path)
            self._interp.allocate_tensors()
        except Exception as exc:
            raise TFLiteUnavailable(f"TFLite 模型加载失败: {exc}") from exc
        in_detail = self._interp.get_input_details()[0]
        out_detail = self._interp.get_output_details()[0]
        self.input_shape = tuple(int(v) for v in in_detail["shape"])
        self.output_shape = tuple(int(v) for v in out_detail["shape"])
        self.input_dtype = str(in_detail["dtype"])
        self.output_dtype = str(out_detail["dtype"])
        in_q = in_detail.get("quantization", (1.0, 0))
        out_q = out_detail.get("quantization", (1.0, 0))
        self.input_scale, self.input_zero_point = self._clean_quant(in_q)
        self.output_scale, self.output_zero_point = self._clean_quant(out_q)
        self._in_index = in_detail.get("index", 0)
        self._out_index = out_detail.get("index", 0)

    @staticmethod
    def _clean_quant(q):
        try:
            scale = float(q[0])
            zero = int(q[1])
            if not math.isfinite(scale) or scale <= 0:
                scale, zero = 1.0, 0
            return scale, zero
        except Exception:
            return 1.0, 0

    # ------------------------------------------------------------ Android 后端
    def _init_android(self):
        try:
            from jnius import autoclass  # type: ignore
        except Exception as exc:
            raise TFLiteUnavailable(f"PyJNIus 不可用: {exc}") from exc
        try:
            File = autoclass("java.io.File")
            Interpreter = autoclass("org.tensorflow.lite.Interpreter")
            self._interp = Interpreter(File(self.model_path))
            self._interp.allocateTensors()
            in_tensor = self._interp.getInputTensor(0)
            out_tensor = self._interp.getOutputTensor(0)
            self.input_shape = tuple(int(v) for v in in_tensor.shape())
            self.output_shape = tuple(int(v) for v in out_tensor.shape())
            self.input_dtype = self._android_dtype(in_tensor)
            self.output_dtype = self._android_dtype(out_tensor)
            in_q = in_tensor.quantizationParams()
            out_q = out_tensor.quantizationParams()
            self.input_scale, self.input_zero_point = self._clean_quant(
                (float(in_q.getScale()), int(in_q.getZeroPoint()))
            )
            self.output_scale, self.output_zero_point = self._clean_quant(
                (float(out_q.getScale()), int(out_q.getZeroPoint()))
            )
        except TFLiteUnavailable:
            raise
        except Exception as exc:
            raise TFLiteUnavailable(f"Android TFLite 初始化失败: {exc}") from exc

    @staticmethod
    def _android_dtype(tensor) -> str:
        try:
            text = str(tensor.dtype()).upper()
            if "." in text:
                text = text.split(".")[-1]
            if "INT8" in text:
                return "int8"
            if "UINT8" in text:
                return "uint8"
            return "float32"
        except Exception:
            return "float32"

    # ------------------------------------------------------------ 推理
    def _is_quantized(self, dtype_name: str) -> bool:
        return "int8" in dtype_name.lower()

    def _quantize_input(self, x: np.ndarray) -> np.ndarray:
        if not self._is_quantized(self.input_dtype):
            return x.astype(np.float32)
        scale = self.input_scale if self.input_scale > 0 else 1.0
        q = np.round(x.astype(np.float32) / scale + self.input_zero_point)
        return np.clip(q, -128, 127).astype(np.int8)

    def _dequantize_output(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y)
        if not self._is_quantized(self.output_dtype):
            return y.astype(np.float32)
        return (y.astype(np.float32) - self.output_zero_point) * self.output_scale

    def predict(self, array: np.ndarray) -> np.ndarray:
        x = np.asarray(array, dtype=np.float32).reshape(self.input_shape)
        xq = self._quantize_input(x)
        if self._backend == "android":
            raw = self._run_android(xq)
        else:
            self._interp.set_tensor(self._in_index, xq)
            self._interp.invoke()
            raw = self._interp.get_tensor(self._out_index)
        return self._dequantize_output(raw).reshape(self.output_shape)

    def _run_android(self, xq: np.ndarray) -> np.ndarray:
        from jnius import autoclass, jarray  # type: ignore

        ByteBuffer = autoclass("java.nio.ByteBuffer")
        ByteOrder = autoclass("java.nio.ByteOrder")
        flat = np.ascontiguousarray(xq).reshape(-1)
        in_raw = flat.astype(np.float32).astype("<f4").tobytes() if xq.dtype == np.float32 else flat.astype(np.int8).tobytes()
        in_buf = ByteBuffer.allocateDirect(len(in_raw)).order(ByteOrder.nativeOrder())
        try:
            jbytes = jarray("b")(in_raw)
        except Exception:
            jbytes = jarray("b")(np.frombuffer(in_raw, dtype=np.int8).tolist())
        in_buf.put(jbytes)
        in_buf.rewind()

        quant_out = self._is_quantized(self.output_dtype)
        item_size = 1 if quant_out else 4
        out_buf = ByteBuffer.allocateDirect(self.output_numel * item_size).order(ByteOrder.nativeOrder())
        self._interp.run(in_buf, out_buf)
        out_buf.rewind()
        n = self.output_numel
        if quant_out:
            values = [int(out_buf.get()) for _ in range(n)]
            return np.asarray(values, dtype=np.int8).reshape(self.output_shape)
        values = [float(out_buf.getFloat()) for _ in range(n)]
        return np.asarray(values, dtype=np.float32).reshape(self.output_shape)


# =========================================================================== 特征与分类器
def _softmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    total = float(np.sum(exp))
    return exp / total if total > 0 else np.ones_like(exp) / len(exp)


def _hz_to_mel(freq):
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


class LogMelExtractor:
    """无第三方音频库依赖的 64 维 log-mel 特征提取（16 kHz / 25 ms / 10 ms hop）。"""

    def __init__(self, n_mels: int, n_frames: int, sample_rate: int = SAMPLE_RATE,
                 n_fft: int = 512, win_length: int = 400, hop_length: int = 160,
                 fmin: float = 20.0, fmax: float = 7600.0):
        self.n_mels = int(n_mels)
        self.n_frames = int(n_frames)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.pad = win_length // 2
        self.target_samples = (self.n_frames - 1) * self.hop_length + self.win_length
        self.window = np.hanning(self.win_length + 1)[:-1].astype(np.float64)
        self.mel_bank = self._build_mel_bank(fmin, fmax)

    def _build_mel_bank(self, fmin, fmax):
        n_freq = self.n_fft // 2 + 1
        fft_freqs = np.linspace(0.0, self.sample_rate / 2.0, n_freq)
        mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), self.n_mels + 2)
        hz_points = _mel_to_hz(mel_points)
        bank = np.zeros((self.n_mels, n_freq), dtype=np.float64)
        for m in range(self.n_mels):
            left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
            up = (fft_freqs - left) / max(center - left, 1e-6)
            down = (right - fft_freqs) / max(right - center, 1e-6)
            bank[m] = np.maximum(0.0, np.minimum(up, down))
        # 保证每个 mel 带至少有一个非零权重，避免极端参数导致空带
        for m in range(self.n_mels):
            if not np.any(bank[m] > 0):
                idx = int(np.clip(round((m + 1) / (self.n_mels + 1) * (n_freq - 1)), 0, n_freq - 1))
                bank[m, idx] = 1.0
        return bank

    def transform(self, pcm_bytes: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm_bytes[: (len(pcm_bytes) // 2) * 2], dtype="<i2").astype(np.float64)
        samples = samples / 32768.0
        needed = self.target_samples
        if len(samples) < needed:
            pad_total = needed - len(samples)
            pad_mode = "reflect" if len(samples) > 1 else "constant"
            samples = np.pad(samples, (pad_total // 2, pad_total - pad_total // 2), mode=pad_mode)
        else:
            samples = samples[:needed]
        # 居中帧：额外 pad 半窗，取 n_frames 帧
        samples = np.pad(samples, (self.pad, self.pad), mode="constant")
        mel = np.empty((self.n_frames, self.n_mels), dtype=np.float64)
        for frame_index in range(self.n_frames):
            start = frame_index * self.hop_length
            frame = samples[start:start + self.win_length]
            if len(frame) < self.win_length:
                frame = np.pad(frame, (0, self.win_length - len(frame)))
            spectrum = np.fft.rfft(frame * self.window, n=self.n_fft)
            power = (spectrum.real ** 2 + spectrum.imag ** 2)[: self.n_fft // 2 + 1]
            mel[frame_index] = self.mel_bank @ power
        log_mel = np.log(mel + 1e-6)  # [frames, mels]
        return log_mel.T  # [mels, frames]


class CedTinyClassifier:
    """CED-tiny TFLite 适配器（4 类输出：silence / noise / snore / speech）。

    模型契约见 assets/tflite/README.md。模型缺失或输出不是 4 类时抛
    TFLiteUnavailable，由 AudioPipeline 降级到启发式分类器并上报状态。
    """

    source = "ced_tiny"

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.runner = TFLiteRunner(self.model_path)
        shape = self.runner.input_shape
        self.mode = "mel"
        self.transpose_features = False
        standard_mels = (32, 40, 48, 64, 80, 96, 128)
        if len(shape) >= 3 and shape[-2] >= 8 and shape[-1] >= 20:
            second_last, last = int(shape[-2]), int(shape[-1])
            if second_last in standard_mels:
                n_mels, n_frames = second_last, last
            elif last in standard_mels:
                # 个别导出为 [1, frames, mels]
                n_frames, n_mels = second_last, last
                self.transpose_features = True
            else:
                n_mels, n_frames = second_last, last
        elif len(shape) >= 3:
            second_last, last = int(shape[-2]), int(shape[-1])
            if second_last >= last:
                n_mels, n_frames = second_last, last
            else:
                n_frames, n_mels = second_last, last
                self.transpose_features = True
        elif len(shape) == 2 and int(shape[-1]) >= SAMPLE_RATE // 2 + 1:
            self.mode = "waveform"
            n_mels = n_frames = 0
        else:
            raise TFLiteUnavailable(f"不支持的 CED 输入形状: {shape}")
        if self.runner.output_numel != len(AUDIO_LABELS):
            raise TFLiteUnavailable(
                f"CED 模型输出应为 4 类 {AUDIO_LABELS}，实际输出 {self.runner.output_shape}"
            )
        self.n_mels, self.n_frames = n_mels, n_frames
        if self.mode == "mel":
            if not (8 <= self.n_mels <= 256 and 8 <= self.n_frames <= 1024):
                raise TFLiteUnavailable(f"不支持的 mel 形状: {shape}")
            if self.n_frames < 20:
                raise TFLiteUnavailable(f"帧数过少，无法对应 1s 音频: {shape}")
            self.extractor = LogMelExtractor(self.n_mels, self.n_frames)
        self.quantized_input = self.runner._is_quantized(self.runner.input_dtype)

    def classify(self, pcm_bytes: bytes, gate_rms: float = 0.0) -> dict:
        if self.mode == "waveform":
            samples = np.frombuffer(pcm_bytes[: (len(pcm_bytes) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
            target = self.runner.input_numel
            if len(samples) < target:
                samples = np.pad(samples, (0, target - len(samples)), mode="constant")
            else:
                samples = samples[:target]
            features = samples
            if self.quantized_input:
                features = (features + 1.0) * 0.5
        else:
            features = self.extractor.transform(pcm_bytes).astype(np.float32)
            if self.transpose_features:
                features = features.T
            if self.quantized_input:
                low, high = float(features.min()), float(features.max())
                features = (features - low) / max(high - low, 1e-5)
            else:
                features = (features - float(features.mean())) / (float(features.std()) + 1e-5)
        output = self.runner.predict(features.reshape(self.runner.input_shape)).reshape(-1)
        output = np.asarray(output, dtype=np.float64)
        total = float(np.sum(output))
        if np.all(output >= -1e-6) and abs(total - 1.0) < 0.08:
            probs = np.clip(output, 0.0, 1.0)
            probs = probs / max(float(probs.sum()), 1e-9)
        else:
            probs = _softmax(output)
        return {label: float(prob) for label, prob in zip(AUDIO_LABELS, probs)}


class YamnetMapperClassifier:
    """Google AudioSet/YAMNet TFLite 分类器（521 类 → 4 类映射）。

    用真实训练的分类器替代启发式规则，从根上消除「任何低频持续声都误判成打鼾」的问题。

    YAMNet 输入 [15600] 波形（16 kHz / 0.975 s），输出 [1, 521] 的各类概率。
    本类把 521 类按语义聚合到 AUDIO_LABELS（silence / noise / snore / speech）：
    - snore：只取明确鼾声类（Snoring 38、Snort 41、Breathing 36、Wheeze 37 的加权最大值）。
      其余任何声音（人声、音乐、低频噪声、纯音）都不算鼾声。
    - speech：Speech 0、Conversation 2、Whispering 12 等说话类。
    - silence：Silence 494。
    - noise：其余（Noise 507、各类环境噪声、音乐、纯音等）。
    """

    source = "yamnet"

    # AudioSet 类别索引（与 yamnet_class_map.csv 对齐）
    SNORE_IDS = (38, 41, 36, 37)          # Snoring / Snort / Breathing / Wheeze
    SNORE_WEIGHTS = {38: 1.0, 41: 0.8, 36: 0.5, 37: 0.5}
    SPEECH_IDS = (0, 2, 12, 1, 5, 65)      # Speech / Conversation / Whispering / Child speech / Synth speech / babble
    SILENCE_ID = 494
    # 其余均为 noise（含 Noise 507 / Environmental noise 508 / White noise 514 / 音乐 / 纯音等）

    def __init__(self, model_path, threshold: float = 0.6):
        self.model_path = str(model_path)
        self.runner = TFLiteRunner(self.model_path)
        shape = self.runner.input_shape
        if self.runner.output_numel != 521:
            raise TFLiteUnavailable(
                f"YAMNet 模型输出应为 521 类，实际 {self.runner.output_shape}"
            )
        if int(np.prod(shape)) < SAMPLE_RATE // 2:
            raise TFLiteUnavailable(f"YAMNet 输入应为波形，实际 {shape}")
        self.target_samples = int(np.prod(shape))
        self.threshold = threshold

    def _map(self, y: np.ndarray, gate_rms: float) -> dict:
        y = np.asarray(y, dtype=np.float64)
        # 静音门：先看能量是否低于噪底，低于则直接判 silence（与启发式一致的门逻辑）
        if gate_rms > 0 and float(np.max(y)) < 1e-6:
            return {"silence": 0.97, "noise": 0.01, "snore": 0.01, "speech": 0.01}
        sil = float(y[self.SILENCE_ID]) if y.size > self.SILENCE_ID else 0.0
        snore_vals = [float(y[i]) for i in self.SNORE_IDS if i < y.size]
        snore = max(snore_vals) if snore_vals else 0.0
        speech = max((float(y[i]) for i in self.SPEECH_IDS if i < y.size), default=0.0)
        # 其余类别作为噪声（取非静音、非鼾声、非说话的剩余概率）
        rest = y.copy()
        for i in self.SNORE_IDS + self.SPEECH_IDS + (self.SILENCE_ID,):
            if i < rest.size:
                rest[i] = 0.0
        noise = float(np.max(rest))
        # 归一化到 4 类概率
        raw = np.array([sil, noise, snore, speech], dtype=np.float64)
        raw = np.clip(raw, 0.0, None)
        if float(raw.sum()) <= 0:
            raw = np.array([1.0, 0.0, 0.0, 0.0])
        probs = raw / float(raw.sum())
        return {label: float(p) for label, p in zip(AUDIO_LABELS, probs)}

    def classify(self, pcm_bytes: bytes, gate_rms: float = 0.0) -> dict:
        samples = np.frombuffer(pcm_bytes[: (len(pcm_bytes) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
        target = self.target_samples
        if len(samples) < target:
            samples = np.pad(samples, (0, target - len(samples)), mode="constant")
        else:
            samples = samples[:target]
        output = self.runner.predict(samples.reshape(self.runner.input_shape)).reshape(-1)
        return self._map(output, gate_rms)


class HeuristicAudioClassifier:
    """无模型时的降级分类器（频谱/周期性/过零率），仅用于保证工程可运行与 PC 调试。"""

    source = "heuristic"

    @staticmethod
    def classify(pcm_bytes: bytes, gate_rms: float = 0.0) -> dict:
        count = len(pcm_bytes) // 2
        if count < 256:
            return {"silence": 1.0, "noise": 0.0, "snore": 0.0, "speech": 0.0}
        samples = np.frombuffer(pcm_bytes[: count * 2], dtype="<i2").astype(np.float64)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        gate = max(float(gate_rms or 0.0), 50.0)
        if rms < gate:
            return {"silence": 0.97, "noise": 0.01, "snore": 0.01, "speech": 0.01}

        x = samples / 32768.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8))))) if len(x) > 1 else 0.0
        windowed = x * np.hanning(len(x))
        n_fft = 1 << int(math.ceil(math.log2(max(len(windowed), 2))))
        spectrum = np.fft.rfft(windowed, n_fft)
        power = (spectrum.real ** 2 + spectrum.imag ** 2)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
        total = float(np.sum(power)) + 1e-12
        low_ratio = float(np.sum(power[(freqs >= 40) & (freqs <= 400)])) / total
        mid_ratio = float(np.sum(power[(freqs >= 300) & (freqs <= 3400)])) / total
        high_ratio = float(np.sum(power[freqs > 3400])) / total
        mean_power = float(np.mean(power)) + 1e-12
        flatness = float(np.exp(np.mean(np.log(power + 1e-12))) / mean_power)

        # 自相关周期峰（鼾声基频约 40~300 Hz -> lag 53~400）
        seg = x[: min(len(x), 4096)]
        seg = seg - float(np.mean(seg))
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        periodic = 0.0
        if ac[0] > 1e-12 and len(ac) > 60:
            max_lag = min(len(ac) - 1, int(SAMPLE_RATE / 35))
            min_lag = max(1, int(SAMPLE_RATE / 300))
            if max_lag > min_lag:
                periodic = float(np.max(ac[min_lag:max_lag + 1]) / ac[0])
        periodic = max(0.0, min(1.0, periodic))
        energy_gain = max(0.0, min(1.0, (rms - gate) / max(gate * 2.0, 1.0)))

        def clip01(v):
            return max(0.0, min(1.0, float(v)))

        low_gate = clip01((low_ratio - 0.28) / 0.25)
        snore_raw = low_gate * (
            0.50 + 0.35 * periodic + 0.10 * clip01(1.0 - zcr / 0.15) + 0.05 * energy_gain
        ) + 0.12 * periodic * energy_gain
        speech_raw = (
            0.68 * clip01((mid_ratio - 0.35) / 0.35)
            + 0.22 * (1.0 - periodic)
            + 0.08 * clip01(1.0 - high_ratio * 1.6)
        ) * (0.55 + 0.45 * energy_gain)
        noise_raw = (
            0.58 * clip01(flatness / 0.50)
            + 0.32 * high_ratio
            + 0.15 * (1.0 - low_gate)
        ) * (0.55 + 0.45 * energy_gain)
        # 频带分布明确时压低混淆项
        if mid_ratio > 0.55 and periodic < 0.30:
            speech_raw += 0.12
            noise_raw *= 0.75
        if low_ratio > 0.5 and periodic > 0.35:
            speech_raw *= 0.35
            noise_raw *= 0.5
        if mid_ratio > 0.65 and high_ratio < 0.12:
            snore_raw *= 0.35
        raws = np.array([0.10, noise_raw, snore_raw, speech_raw], dtype=np.float64) * 4.0
        probs = _softmax(raws)
        return {label: float(prob) for label, prob in zip(AUDIO_LABELS, probs)}


# =========================================================================== 梦话文本清洗 / whisper.cpp
def clean_transcript(raw: Optional[str]) -> str:
    """只保留有效文字；空串、标记、乱码、常见幻觉句一律丢弃。"""
    if not raw or not isinstance(raw, str):
        return ""
    text = raw.replace("\x00", " ")
    # 去掉 [BLANK_AUDIO]、(music)、[00:00:00.000 --> 00:00:02.000] 之类标记
    text = re.sub(r"\[[^\]\n]{0,80}\]", " ", text)
    text = re.sub(r"\([^)\n]{0,80}\)", " ", text)
    text = re.sub(r"（[^）\n]{0,80}）", " ", text)
    text = re.sub(
        r"\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}",
        " ",
        text,
    )
    text = re.sub(r"^\s*[-–—]\s*", "", text, flags=re.MULTILINE)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    text = " ".join(line for line in lines if line).strip()
    if not text:
        return ""
    lowered = text.lower()
    for phrase in HALLUCINATION_PHRASES:
        if phrase in lowered:
            return ""
    # 只保留汉字、字母、数字用于有效性判断
    meaningful = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)
    if not meaningful:
        return ""
    if not any(("\u4e00" <= ch <= "\u9fff") or ch.isalpha() for ch in meaningful):
        return ""
    if len(meaningful) > 120:
        return ""
    if len(meaningful) >= 4 and len(set(meaningful.lower())) <= 1:
        return ""
    # 极端重复的噪声串，例如 "ababababab..."，只保留正常文本
    if len(meaningful) >= 12:
        pairs = {meaningful[i:i + 2].lower() for i in range(0, len(meaningful) - 1, 2)}
        if len(pairs) <= 1:
            return ""
    return text[:120]


def _android_native_dir() -> Optional[Path]:
    if not _is_android():
        return None
    try:
        from android import mActivity  # type: ignore

        info = mActivity.getApplicationInfo()
        return Path(str(info.nativeLibraryDir))
    except Exception:
        return None


def _executable_ok(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 16:
        return False
    if os.name == "nt":
        return path.suffix.lower() in (".exe", ".bat", ".cmd") or os.access(path, os.X_OK)
    return os.access(path, os.X_OK)


def _stage_executable(src: Path, root: Path, name: str) -> Optional[Path]:
    """assets 里的二进制没有执行位时，复制到私有 bin 目录并 chmod。"""
    try:
        dest_dir = Path(root) / "bin"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / name
        if not dest.is_file() or dest.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dest)
        os.chmod(dest, 0o755)
        return dest
    except OSError:
        return None


def locate_whisper_binary(assets_dir=None, root=None) -> Optional[Path]:
    assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    env_bin = os.environ.get("SLEEPWATCHER_WHISPER")
    if env_bin and _executable_ok(Path(env_bin)):
        return Path(env_bin)
    native_dir = _android_native_dir()
    if native_dir:
        for name in ("libwhisper.so", "whisper-cli", "libwhisper-cli.so"):
            candidate = native_dir / name
            if candidate.is_file() and candidate.stat().st_size > 16:
                return candidate
    root_path = Path(root) if root else Path.home() / ".sleepwatcher"
    for name in ("whisper-cli.exe", "whisper-cli", "main.exe", "libwhisper.so"):
        candidate = assets_dir / "whisper" / name
        if candidate.is_file() and candidate.stat().st_size > 16:
            if _executable_ok(candidate):
                return candidate
            if os.name != "nt":
                staged = _stage_executable(candidate, root_path, name)
                if staged:
                    return staged
            return candidate
    if os.name != "nt":
        for name in ("whisper-cli", "whisper-cpp", "whisper"):
            found = shutil.which(name)
            if found and _executable_ok(Path(found)):
                return Path(found)
    return None


def locate_whisper_model(assets_dir=None) -> Optional[Path]:
    env_model = os.environ.get("SLEEPWATCHER_WHISPER_MODEL")
    if env_model and Path(env_model).is_file() and Path(env_model).stat().st_size > 1024:
        return Path(env_model)
    assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    whisper_dir = assets_dir / "whisper"
    preferred = (
        "ggml-tiny-q5_1.bin", "ggml-tiny-q5_0.bin", "ggml-tiny-q8_0.bin",
        "ggml-base-q5_1.bin", "ggml-tiny.bin",
    )
    for name in preferred:
        candidate = whisper_dir / name
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    if whisper_dir.is_dir():
        for candidate in sorted(whisper_dir.glob("*.bin")):
            if candidate.is_file() and candidate.stat().st_size > 1024:
                return candidate
    return None


class WhisperCppTranscriber:
    """whisper.cpp CLI 封装：每次转写写入临时 16k WAV，调用本地二进制。"""

    def __init__(self, assets_dir=None, root=None, binary_path=None, model_path=None,
                 language: str = "zh", timeout: float = 30.0, tmp_dir=None):
        assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.root = Path(root) if root else Path.home() / ".sleepwatcher"
        self.tmp_dir = Path(tmp_dir) if tmp_dir else self.root / "tmp"
        self.binary = Path(binary_path) if binary_path else locate_whisper_binary(assets_dir, self.root)
        self.model = Path(model_path) if model_path else locate_whisper_model(assets_dir)
        self.language = language
        self.timeout = float(timeout)
        self.last_error = ""
        self._lock = threading.Lock()
        self._proc = None

    @property
    def available(self) -> bool:
        return bool(self.binary and self.model and Path(self.binary).is_file() and Path(self.model).is_file())

    @property
    def reason(self) -> str:
        if not self.binary:
            return "缺少 whisper.cpp 可执行文件"
        if not self.model:
            return "缺少 whisper 量化模型 (*.bin)"
        return ""

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> Optional[str]:
        if not self.available or len(pcm_bytes) < 2 * 800:  # 至少 0.05s
            return ""
        tmp_path = None
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=str(self.tmp_dir), prefix="whisper_", suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            with wave.open(str(tmp_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(int(sample_rate))
                wav.writeframes(pcm_bytes)
            cmd = [
                str(self.binary), "-m", str(self.model), "-f", str(tmp_path),
                "-l", self.language, "-nt", "-t", "2",
            ]
            with self._lock:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                )
                self._proc = proc
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                self.last_error = "whisper 转写超时"
                return ""
            finally:
                with self._lock:
                    self._proc = None
            if proc.returncode != 0:
                self.last_error = (stderr or "").strip()[-300:] or f"whisper 退出码 {proc.returncode}"
                return ""
            return clean_transcript(stdout or "")
        except Exception as exc:
            self.last_error = str(exc)
            return ""
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def close(self):
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


# =========================================================================== 音频输入源
class BaseAudioSource:
    name = "base"

    def start(self, on_data: Callable[[bytes], None]):
        raise NotImplementedError

    def stop(self):
        pass


class AndroidAudioStreamSource(BaseAudioSource):
    """Android 用 android.media.AudioRecord 直接采集 PCM16 单声道。

    不使用 audiostream：p4a develop 的 audiostream recipe 不会把
    org.audiostream.AudioIn 编进 dex，libaudiostream.so 在 JNI_OnLoad 里
    RegisterNatives 会因 ClassNotFoundException 触发 ART SIGABRT 杀掉整个进程。
    """

    name = "audiorecord"

    def __init__(self, sample_rate: int = SAMPLE_RATE, buffersize: int = 2048):
        self.sample_rate = sample_rate
        self.buffersize = buffersize
        self._rec = None
        self._thread = None
        self._running = threading.Event()
        self._on_data = None
        self._error = None

    def start(self, on_data):
        self._on_data = on_data
        try:
            from jnius import autoclass  # type: ignore

            AudioRecord = autoclass("android.media.AudioRecord")
            AudioSource = autoclass("android.media.MediaRecorder$AudioSource")
            AudioFormat = autoclass("android.media.AudioFormat")
            channel = int(AudioFormat.CHANNEL_IN_MONO)
            encoding = int(AudioFormat.ENCODING_PCM_16BIT)
            min_buf = int(AudioRecord.getMinBufferSize(self.sample_rate, channel, encoding))
            buf_bytes = max(min_buf * 2, self.buffersize * 2, 4096)
            rec = AudioRecord(AudioSource.MIC, self.sample_rate, channel, encoding, buf_bytes)
            if int(rec.getState()) != int(AudioRecord.STATE_INITIALIZED):
                try:
                    rec.release()
                except Exception:
                    pass
                raise AudioSourceError("AudioRecord 初始化失败（麦克风被占用或未授权）")
            rec.startRecording()
        except AudioSourceError:
            raise
        except Exception as exc:
            raise AudioSourceError(f"Android 麦克风启动失败: {exc}") from exc
        self._rec = rec
        # 若 start() 恰好在主 Python 线程，此处即可完成类解析；否则由 App.on_start 预热。
        warmup_audio_bridge()
        self._running.set()
        self._thread = threading.Thread(target=self._read_loop, name="audiorecord-read", daemon=True)
        self._thread.start()

    def _read_loop(self):
        """用 org.sleepwatcher.AudioBridge 读取 PCM16。

        不能直接用 pyjnius 调 ``AudioRecord.read(short[], int, int)``：
        pyjnius 1.7.0 没有 ``jarray``（且数组参数转换会构造 Object[]），
        无法传入 short[]，也无法把 Java 侧写入的采样读回 Python。
        AudioBridge 在 Java 侧分配 short[] 并返回 byte[]，pyjnius 会把
        byte[] 转成原生 ByteArray，其 tostring() 即小端 PCM16。
        """
        size = int(self.buffersize)
        # 幂等；主线程预热后 autoclass 会命中 MetaJavaClass 全局缓存，
        # 不再走依赖 Java 调用栈的 FindClass。
        warmup_audio_bridge()
        try:
            from jnius import autoclass  # type: ignore

            bridge = autoclass("org.sleepwatcher.AudioBridge")
        except Exception as exc:
            self._error = f"AudioBridge 加载失败: {exc}; 预热诊断: {_BRIDGE_WARMUP_ERROR}"
            _log(self._error)
            self._running.clear()
            return
        _log(f"AudioRecord 读线程启动, buffersize={size}")
        reported = False
        total = 0
        while self._running.is_set():
            try:
                raw = bridge.read(self._rec, size)
            except Exception as exc:
                self._error = f"AudioRecord 读取失败: {exc}"
                _log(self._error)
                self._running.clear()
                break
            if raw is None:
                time.sleep(0.01)
                continue
            try:
                data = raw.tostring()
            except Exception:
                continue
            if not data:
                continue
            total += len(data)
            if not reported:
                reported = True
                _log(f"首个音频块到达: {len(data)} bytes")
            # 每约 10 秒音频输出一次，既能验证采集又不会刷屏
            if total >= SAMPLE_RATE * 2 * 10:
                _log(f"已采集音频累计 {total // (SAMPLE_RATE * 2)}s")
                total = 0
            if self._on_data is not None:
                try:
                    self._on_data(data)
                except Exception as exc:
                    self._error = str(exc)
                    _log(f"音频回调异常: {exc}")
                    self._running.clear()
                    break

    def pop_error(self) -> Optional[str]:
        err, self._error = self._error, None
        return err

    def stop(self):
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        rec, self._rec = self._rec, None
        if rec is not None:
            try:
                rec.stop()
            except Exception:
                pass
            try:
                rec.release()
            except Exception:
                pass


class SoundDeviceAudioSource(BaseAudioSource):
    """PC 调试：sounddevice 采集真实麦克风。"""

    name = "sounddevice"

    def __init__(self, sample_rate: int = SAMPLE_RATE, blocksize: int = 1024):
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._stream = None
        self._on_data = None
        self._queue = queue.Queue(maxsize=200)
        self._thread = None
        self._running = threading.Event()

    def _callback(self, indata, frames, time_info, status):
        if not self._running.is_set():
            return
        try:
            self._queue.put_nowait(bytes(indata))
        except queue.Full:
            pass

    def _forward_loop(self):
        while self._running.is_set() or not self._queue.empty():
            try:
                data = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if data and self._on_data:
                self._on_data(data)

    def start(self, on_data):
        self._on_data = on_data
        try:
            import sounddevice as sd  # type: ignore
            stream = sd.RawInputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                blocksize=self.blocksize, callback=self._callback,
            )
            stream.start()
            self._stream = stream
        except Exception as exc:
            raise AudioSourceError(f"PC 麦克风不可用: {exc}") from exc
        self._running.set()
        self._thread = threading.Thread(target=self._forward_loop, name="sounddevice-forward", daemon=True)
        self._thread.start()

    def stop(self):
        self._running.clear()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class SyntheticAudioSource(BaseAudioSource):
    """PC 无麦克风时的降级音源：仅生成微弱环境底噪，不伪造任何事件。"""

    name = "synthetic"

    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_seconds: float = 0.064):
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self._running = threading.Event()
        self._thread = None
        self._on_data = None
        self._rng = np.random.default_rng(20261217)
        self._phase = 0.0

    def _loop(self):
        block = int(self.sample_rate * self.chunk_seconds)
        while self._running.is_set():
            noise = self._rng.normal(0.0, 12.0, block)
            self._phase += 2.0 * math.pi * 50.0 * block / self.sample_rate
            hum = 3.0 * math.sin(self._phase)
            samples = np.clip(noise + hum, -32768, 32767).astype("<i2")
            data = samples.tobytes()
            if self._on_data:
                self._on_data(data)
            time.sleep(self.chunk_seconds)

    def start(self, on_data):
        self._on_data = on_data
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="synthetic-audio", daemon=True)
        self._thread.start()

    def stop(self):
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def create_default_audio_source() -> BaseAudioSource:
    if _is_android():
        return AndroidAudioStreamSource()
    try:
        return SoundDeviceAudioSource()
    except AudioSourceError as exc:
        source = SyntheticAudioSource()
        source.fallback_reason = str(exc)  # type: ignore[attr-defined]
        return source


# =========================================================================== 音频管线
class AudioPipeline:
    def __init__(
        self,
        config: dict,
        assets_dir=None,
        on_audio_unit: Optional[Callable[[bytes, float, float], None]] = None,
        on_level: Optional[Callable[[float, float, float], None]] = None,
        on_detection: Optional[Callable[[dict], None]] = None,
        on_calibrated: Optional[Callable[[dict], None]] = None,
        on_calibration_progress: Optional[Callable[[float, float], None]] = None,
        on_classification: Optional[Callable[[float, str, dict], None]] = None,
        on_status: Optional[Callable[[dict], None]] = None,
        source: Optional[BaseAudioSource] = None,
        classifier=None,
        transcriber=None,
        clock: Callable[[], float] = time.time,
        calibration_seconds: float = CALIBRATION_SECONDS,
        tmp_dir=None,
        root=None,
    ):
        self.config = dict(config or {})
        self.assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.root = Path(root) if root else Path.home() / ".sleepwatcher"
        self.tmp_dir = Path(tmp_dir) if tmp_dir else self.root / "tmp"
        self.clock = clock
        self.calibration_seconds = max(0.0, float(calibration_seconds))

        self.on_audio_unit = on_audio_unit
        self.on_level = on_level
        self.on_detection = on_detection
        self.on_calibrated = on_calibrated
        self.on_calibration_progress = on_calibration_progress
        self.on_classification = on_classification
        self.on_status = on_status

        self._threshold = float(self.config.get("audio_conf_threshold", 0.6))
        self._transcribe_enabled = bool(self.config.get("enable_speech_transcribe", True))
        self._lock = threading.RLock()
        self._running = threading.Event()
        self._raw_q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._source = None
        self._source_fallback_reason = ""
        self.model_reason = ""
        self.whisper_reason = ""

        # ---- 输入源
        if source is not None:
            self._source = source
        else:
            try:
                self._source = create_default_audio_source()
            except Exception as exc:
                raise AudioPipelineError(f"无法创建音频输入: {exc}") from exc
        self.source_name = getattr(self._source, "name", "unknown")
        self._source_fallback_reason = str(getattr(self._source, "fallback_reason", "") or "")

        # ---- 分类器（YAMNet 优先 → CED-tiny → 启发式备用）
        if classifier is not None:
            self.classifier = classifier
        else:
            # 1) YAMNet：真实训练模型，最可靠；即使无 CED 微调，也能正确区分鼾声/人声/噪声
            yamnet_path = self.assets_dir / "tflite" / "yamnet.tflite"
            ced_path = self.assets_dir / "tflite" / "ced_tiny.tflite"
            self.classifier = None
            for candidate in (yamnet_path, ced_path):
                try:
                    if candidate.name == "yamnet.tflite":
                        self.classifier = YamnetMapperClassifier(candidate)
                    else:
                        self.classifier = CedTinyClassifier(candidate)
                    self.model_reason = ""
                    break
                except Exception as exc:
                    self.model_reason = str(exc)
            if self.classifier is None:
                self.classifier = HeuristicAudioClassifier()
        self.model_source = str(getattr(self.classifier, "source", "custom"))

        # ---- whisper 转写器（构造失败不阻塞监测，只影响梦话文本）
        if transcriber is not None:
            self.transcriber = transcriber
        else:
            try:
                self.transcriber = WhisperCppTranscriber(self.assets_dir, self.root, tmp_dir=self.tmp_dir)
            except Exception as exc:
                self.transcriber = None
                self.whisper_reason = f"转写器初始化失败: {exc}"
        if self.transcriber is not None and not self.whisper_reason:
            try:
                available = bool(self.transcriber.available)
            except Exception:
                available = False
            if not available:
                self.whisper_reason = str(getattr(self.transcriber, "reason", "") or "whisper.cpp 不可用")

        # 运行期状态
        self.noise_floor_rms = 0.0
        self.gate_rms = 0.0
        self._calibrated = False
        self._cal_rms: list[float] = []
        self._buf = bytearray()
        self._class_buf = bytearray()
        self._class_buf_start_sample = 0
        self._samples_done = 0
        self._sample_epoch = 0.0
        self._snore_streak = 0
        self._snore_start_ts: Optional[float] = None
        self._utt_pcm: Optional[bytearray] = None
        self._utt_start = 0.0
        self._utt_end = 0.0
        self._utt_conf = 0.0
        self._utt_new_chunks = 0
        self._last_progress_bucket = -1
        self.last_probs: dict = {}
        self._audio_bytes = 0
        self._class_window_count = 0
        self.source_error = ""

    # ------------------------------------------------------------- 状态查询
    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def transcribe_enabled(self) -> bool:
        return self._transcribe_enabled

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def classifier_source(self) -> str:
        return self.model_source

    def status_info(self) -> dict:
        whisper_ok = bool(
            self._transcribe_enabled and self.transcriber is not None
            and getattr(self.transcriber, "available", True)
        )
        if not self._transcribe_enabled:
            whisper_state = "off"
            whisper_reason = "梦话转写已在设置中关闭"
        elif whisper_ok:
            whisper_state = "ready"
            whisper_reason = ""
        else:
            whisper_state = "unavailable"
            whisper_reason = self.whisper_reason or "whisper.cpp 不可用"
        return {
            "audio_source": self.source_name,
            "audio_model": self.model_source,
            "audio_model_reason": self.model_reason,
            "audio_fallback_reason": self._source_fallback_reason,
            "whisper": whisper_state,
            "whisper_reason": whisper_reason,
            "calibrated": self._calibrated,
            "audio_bytes": self._audio_bytes,
            "audio_seconds": self._samples_done / SAMPLE_RATE,
            "audio_source_error": self.source_error,
            "noise_floor_rms": self.noise_floor_rms,
            "gate_rms": self.gate_rms,
        }

    def _emit_status(self):
        if self.on_status:
            try:
                self.on_status(self.status_info())
            except Exception:
                pass

    # ------------------------------------------------------------- 控制
    def set_threshold(self, value: float):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if math.isfinite(value):
            self._threshold = max(0.05, min(0.99, value))

    def set_transcribe_enabled(self, enabled: bool):
        self._transcribe_enabled = bool(enabled)
        self._emit_status()

    def start(self):
        with self._lock:
            if self._running.is_set():
                return
            self._reset_runtime()
            self._running.set()
            try:
                self._source.start(self._on_raw_data)
            except Exception as exc:
                self._running.clear()
                raise AudioPipelineError(f"音频采集启动失败: {exc}") from exc
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
            self._worker = threading.Thread(target=self._worker_loop, name="audio-worker", daemon=True)
            self._worker.start()
        self._emit_status()

    def stop(self):
        with self._lock:
            if not self._running.is_set() and self._worker is None:
                return
            self._running.clear()
            source, worker, executor = self._source, self._worker, self._executor
            self._worker = None
            self._executor = None
        try:
            source.stop()
        except Exception:
            pass
        try:
            self._raw_q.put_nowait(None)
        except Exception:
            pass
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=4.0)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        transcriber = self.transcriber
        if isinstance(transcriber, WhisperCppTranscriber):
            try:
                transcriber.close()
            except Exception:
                pass

    def _reset_runtime(self):
        self.noise_floor_rms = 0.0
        self.gate_rms = 0.0
        self._calibrated = False
        self._cal_rms = []
        self._buf = bytearray()
        self._class_buf = bytearray()
        self._class_buf_start_sample = 0
        self._samples_done = 0
        self._sample_epoch = float(self.clock())
        self._snore_streak = 0
        self._snore_start_ts = None
        self._utt_pcm = None
        self._utt_new_chunks = 0
        self._last_progress_bucket = -1
        self._raw_q = queue.Queue()
        self.last_probs = {}
        self._audio_bytes = 0
        self._class_window_count = 0
        self.source_error = ""

    # ------------------------------------------------------------- 数据链路
    def _on_raw_data(self, data: bytes):
        if not self._running.is_set() or not data:
            return
        try:
            self._raw_q.put_nowait(bytes(data))
        except Exception:
            pass

    def _worker_loop(self):
        while True:
            try:
                data = self._raw_q.get(timeout=0.25)
            except queue.Empty:
                if not self._running.is_set():
                    # 退出前把队列剩余数据按 stop 处理
                    if self._raw_q.empty():
                        break
                    continue
                src = self._source
                pop_error = getattr(src, "pop_error", None)
                if callable(pop_error):
                    err = pop_error()
                    if err:
                        self.source_error = str(err)
                        _log(f"音频源错误: {err}")
                        self._emit_status()
                continue
            if data is None:
                break
            if not self._running.is_set():
                # 停止后不再消费，避免产生迟到事件
                break
            try:
                self._feed(data)
            except Exception:
                # 单块处理异常不应终止整夜采集
                continue

    def _feed(self, data: bytes):
        self._buf.extend(data)
        while len(self._buf) >= CHUNK_BYTES:
            if not self._running.is_set():
                return
            chunk = bytes(self._buf[:CHUNK_BYTES])
            del self._buf[:CHUNK_BYTES]
            self._process_chunk(chunk)

    def _process_chunk(self, chunk: bytes):
        n_before = self._samples_done
        n_after = n_before + CHUNK_SAMPLES
        self._samples_done = n_after
        self._audio_bytes += len(chunk)
        ts_start = self._sample_epoch + n_before / SAMPLE_RATE
        ts_end = self._sample_epoch + n_after / SAMPLE_RATE

        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float64)
        rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
        db = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
        level = max(0.0, min(1.0, (db + 60.0) / 60.0))
        if self.on_level:
            try:
                self.on_level(ts_end, level, rms)
            except Exception:
                pass

        if not self._calibrated:
            self._cal_rms.append(rms)
            cal_samples = int(round(self.calibration_seconds * SAMPLE_RATE))
            if self.calibration_seconds <= 0 or n_after >= cal_samples:
                self._finish_calibration(ts_end, n_after, chunk, ts_start)
            else:
                elapsed = n_after / SAMPLE_RATE
                progress = max(0.0, min(1.0, elapsed / max(self.calibration_seconds, 1e-6)))
                bucket = int(progress * 10)
                if bucket != self._last_progress_bucket:
                    self._last_progress_bucket = bucket
                    if self.on_calibration_progress:
                        try:
                            self.on_calibration_progress(progress, max(0.0, self.calibration_seconds - elapsed))
                        except Exception:
                            pass
            return

        self._after_calibration_chunk(chunk, ts_start, ts_end, n_before, n_after)

    def _finish_calibration(self, ts_end, n_after, chunk, ts_start):
        if self._cal_rms:
            floor = float(np.percentile(np.asarray(self._cal_rms, dtype=np.float64), 30))
        else:
            floor = 0.0
        self.noise_floor_rms = floor
        self.gate_rms = max(55.0, floor * 2.2 + 25.0)
        self._calibrated = True
        self._cal_rms = []
        self._class_buf = bytearray()
        self._class_buf_start_sample = n_after  # 下一个分片开始累积 1s 分类窗
        self._snore_streak = 0
        self._snore_start_ts = None
        self._utt_pcm = None
        self._utt_new_chunks = 0
        # 先通知控制器开始录制（保证当前分片可进入环形缓冲），再发送音频单元
        if self.on_calibrated:
            try:
                self.on_calibrated({
                    "ts": ts_end,
                    "noise_floor_rms": self.noise_floor_rms,
                    "gate_rms": self.gate_rms,
                    "calibration_seconds": self.calibration_seconds,
                })
            except Exception:
                pass
        self._emit_status()
        if self.on_audio_unit:
            try:
                self.on_audio_unit(chunk, ts_start, ts_end)
            except Exception:
                pass

    def _after_calibration_chunk(self, chunk, ts_start, ts_end, n_before, n_after):
        if self.on_audio_unit:
            try:
                self.on_audio_unit(chunk, ts_start, ts_end)
            except Exception:
                pass
        if len(self._class_buf) == 0:
            self._class_buf_start_sample = n_before
        self._class_buf.extend(chunk)
        while len(self._class_buf) >= WINDOW_BYTES:
            window = bytes(self._class_buf[:WINDOW_BYTES])
            del self._class_buf[:WINDOW_BYTES]
            win_start = self._sample_epoch + self._class_buf_start_sample / SAMPLE_RATE
            win_end = win_start + WINDOW_SECONDS
            self._class_buf_start_sample += int(WINDOW_SECONDS * SAMPLE_RATE)
            self._classify_window(window, win_start, win_end)

    # ------------------------------------------------------------- 分类判定
    def _classify_window(self, window: bytes, win_start: float, win_end: float):
        try:
            probs = self.classifier.classify(window, self.gate_rms)
        except Exception as exc:
            # 模型推理失败时自动切换备用分类器并继续
            self.model_reason = f"分类器推理失败，已切换备用: {exc}"
            if self.model_source != "heuristic":
                self.classifier = HeuristicAudioClassifier()
                self.model_source = "heuristic"
                self._emit_status()
            try:
                probs = self.classifier.classify(window, self.gate_rms)
            except Exception:
                return
        probs = {k: float(v) for k, v in dict(probs or {}).items() if k in AUDIO_LABELS}
        for key in AUDIO_LABELS:
            probs.setdefault(key, 0.0)
        self.last_probs = probs
        top_label = max(AUDIO_LABELS, key=lambda k: probs.get(k, 0.0))
        # 每 10 个 1s 窗口输出一次诊断并刷新状态（UI 采集秒数也由此推进）
        self._class_window_count += 1
        if self._class_window_count % 10 == 0:
            summary = " ".join(f"{k}={probs.get(k, 0.0):.3f}" for k in AUDIO_LABELS)
            _log(f"声学诊断 #{self._class_window_count}: top={top_label} {summary} "
                 f"gate={self.gate_rms:.1f} 采集={self._samples_done / SAMPLE_RATE:.0f}s")
            self._emit_status()
        if self.on_classification:
            try:
                self.on_classification(win_end, top_label, probs)
            except Exception:
                pass

        threshold = self._threshold
        # ---- 打鼾：连续 2 个 1s 窗超过阈值才输出，降低单窗误报
        snore_conf = probs.get("snore", 0.0)
        if snore_conf >= threshold:
            if self._snore_streak == 0:
                self._snore_start_ts = win_start
            self._snore_streak += 1
            if self._snore_streak >= 2:
                self._emit_detection(
                    "snore", self._snore_start_ts if self._snore_start_ts is not None else win_start,
                    win_end, snore_conf,
                )
        else:
            self._snore_streak = 0
            self._snore_start_ts = None

        # ---- 人声候选：累积为一段话，增量/结束时送入 whisper 转写
        speech_conf = probs.get("speech", 0.0)
        if speech_conf >= threshold:
            if self._utt_pcm is None:
                self._utt_pcm = bytearray()
                self._utt_start = win_start
                self._utt_conf = speech_conf
                self._utt_new_chunks = 0
            self._utt_pcm.extend(window)
            self._utt_end = win_end
            self._utt_conf = max(self._utt_conf, speech_conf)
            self._utt_new_chunks += 1
            max_bytes = int(MAX_UTTERANCE_SECONDS * SAMPLE_RATE) * 2
            if len(self._utt_pcm) >= max_bytes:
                self._submit_transcription(final=True)
            elif self._utt_new_chunks >= INCREMENTAL_TRANSCRIBE_CHUNKS:
                self._submit_transcription(final=False)
        elif self._utt_pcm is not None:
            self._submit_transcription(final=True)

    def _emit_detection(self, event_type: str, start_ts: float, end_ts: float,
                        confidence: float, transcript: Optional[str] = None):
        if not self.on_detection or not self._running.is_set():
            return
        payload = {
            "type": event_type,
            "start_ts": float(start_ts),
            "end_ts": float(end_ts),
            "confidence": float(max(0.0, min(1.0, confidence))),
            "source": "audio",
        }
        if transcript:
            payload["transcript"] = transcript
        try:
            self.on_detection(payload)
        except Exception:
            pass

    def _submit_transcription(self, final: bool):
        pcm = bytes(self._utt_pcm or b"")
        start_ts, end_ts, conf = self._utt_start, self._utt_end, self._utt_conf
        if final:
            self._utt_pcm = None
            self._utt_new_chunks = 0
        else:
            self._utt_new_chunks = 0
        if not pcm or not self._transcribe_enabled:
            return
        transcriber = self.transcriber
        if transcriber is None:
            return
        if not bool(getattr(transcriber, "available", True)):
            return
        executor = self._executor
        if executor is None or not self._running.is_set():
            return
        try:
            executor.submit(self._transcribe_job, transcriber, pcm, start_ts, end_ts, conf)
        except RuntimeError:
            pass

    def _transcribe_job(self, transcriber, pcm: bytes, start_ts: float, end_ts: float, conf: float):
        if not self._running.is_set():
            return
        try:
            raw = transcriber.transcribe(pcm)
        except Exception:
            return
        text = clean_transcript(raw)
        if not text or not self._running.is_set():
            return
        self._emit_detection("sleep_talk", start_ts, end_ts, conf, transcript=text)
