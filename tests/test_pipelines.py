import threading
import time
from collections import deque

import numpy as np
import pytest

import pipeline_audio as pa
from helpers import pcm_band_speech, pcm_noise, pcm_silence, pcm_snore
from pipeline_audio import (
    AudioPipeline, AudioPipelineError, BaseAudioSource, HeuristicAudioClassifier,
    LogMelExtractor, SAMPLE_RATE, TFLiteRunner, TFLiteUnavailable, CedTinyClassifier,
    clean_transcript,
)


class FakeAudioSource(BaseAudioSource):
    name = "fake_audio"

    def __init__(self, chunks, delay=0.001, fail=False):
        self.chunks = list(chunks)
        self.delay = delay
        self.fail = fail
        self._stop = threading.Event()
        self._thread = None

    def start(self, on_data):
        if self.fail:
            raise pa.AudioSourceError("fake mic failure")
        self._stop.clear()

        def _run():
            time.sleep(0.005)
            for chunk in self.chunks:
                if self._stop.is_set():
                    break
                on_data(chunk)
                time.sleep(self.delay)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()


class SeqClassifier:
    source = "custom"

    def __init__(self, probs_list):
        self.probs_list = list(probs_list)
        self.calls = 0
        self._lock = threading.Lock()

    def classify(self, pcm, gate_rms=0.0):
        with self._lock:
            idx = min(self.calls, len(self.probs_list) - 1)
            self.calls += 1
            return dict(self.probs_list[idx])


class FakeTranscriber:
    available = True
    reason = ""

    def __init__(self, result="不要走"):
        self.result = result
        self.calls = []

    def transcribe(self, pcm, sample_rate=SAMPLE_RATE):
        self.calls.append(len(pcm))
        time.sleep(0.005)
        return self.result


def _wait_until(predicate, timeout=5.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _probs(label, conf=0.95):
    result = {k: (1.0 - conf) / 3.0 for k in ("silence", "noise", "snore", "speech")}
    result[label] = conf
    return result


def _silence_probs():
    return {"silence": 0.98, "noise": 0.01, "snore": 0.005, "speech": 0.005}


# --------------------------------------------------------------------------- 文本 / 启发式
@pytest.mark.parametrize("raw,expected", [
    ("不要走", "不要走"),
    ("  [00:00:00.000 --> 00:00:01.000]  快跑  ", "快跑"),
    ("[BLANK_AUDIO]", ""),
    ("(music)", ""),
    ("字幕由Amara.org社区提供", ""),
    ("请不吝点赞 订阅 转发 打赏支持明镜与点点栏目", ""),
    ("谢谢观看", ""),
    ("Thank you for watching!", ""),
    ("。。。！！", ""),
    ("12345", ""),
    ("", ""),
    (None, ""),
    ("啊啊啊啊啊啊", ""),
    ("嗯", "嗯"),
    ("ababababababab", ""),
    ("x" * 130, ""),
])
def test_clean_transcript(raw, expected):
    assert clean_transcript(raw) == expected


def test_heuristic_classifier_clear_cases():
    gate = 40.0
    snore = HeuristicAudioClassifier.classify(pcm_snore(1.0), gate)
    speech = HeuristicAudioClassifier.classify(pcm_band_speech(1.0), gate)
    noise = HeuristicAudioClassifier.classify(pcm_noise(1.0), gate)
    silence = HeuristicAudioClassifier.classify(pcm_silence(1.0), gate)
    assert max(snore, key=snore.get) == "snore" and snore["snore"] > 0.8
    assert max(speech, key=speech.get) == "speech" and speech["speech"] > 0.6
    assert max(noise, key=noise.get) == "noise" and noise["noise"] > 0.6
    assert max(silence, key=silence.get) == "silence" and silence["silence"] > 0.9
    assert sum(snore.values()) == pytest.approx(1.0, abs=1e-6)
    # 静音阈值高于 RMS 时强制 quiet
    assert HeuristicAudioClassifier.classify(pcm_snore(1.0), gate_rms=20000.0)["silence"] > 0.9
    # 容错：过短数据
    assert HeuristicAudioClassifier.classify(b"\x00\x00", gate)["silence"] == 1.0


# --------------------------------------------------------------------------- YAMNet 映射
def _fake_yamnet_output(snore=0.0, speech=0.0, silence=0.0, noise=0.0, other=0.0):
    """构造 [521] 的 YAMNet 风格输出，覆盖关键类别索引。"""
    y = np.zeros(521, dtype=np.float64)
    y[38] = snore * 1.0            # Snoring
    y[41] = snore * 0.3            # Snort
    y[36] = snore * 0.2            # Breathing
    y[0] = speech * 1.0            # Speech
    y[2] = speech * 0.4            # Conversation
    y[12] = speech * 0.3           # Whispering
    y[494] = silence * 1.0         # Silence
    y[507] = noise * 1.0           # Noise
    y[508] = noise * 0.5           # Environmental noise
    y[514] = noise * 0.4           # White noise
    if other > 0:
        y[132] = other * 1.0       # Music（低频但非鼾声）
        y[495] = other * 0.5       # Sine wave
    return y


class _FakeYamnet:
    source = "yamnet"

    def __init__(self):
        self.runner = None

    def classify(self, pcm, gate_rms=0.0):
        # 绕过 TFLite，直接测映射逻辑
        from pipeline_audio import YamnetMapperClassifier
        return YamnetMapperClassifier._map(self, _fake_yamnet_output(), gate_rms)


def test_yamnet_map_snore_only_when_snoring():
    from pipeline_audio import YamnetMapperClassifier
    mapper = YamnetMapperClassifier.__new__(YamnetMapperClassifier)
    # 真实鼾声 → snore
    probs = mapper._map(_fake_yamnet_output(snore=0.9), gate_rms=0.0)
    assert max(probs, key=probs.get) == "snore" and probs["snore"] > 0.5
    # 人声 → speech（不再误判为 snore）
    probs = mapper._map(_fake_yamnet_output(speech=0.9), gate_rms=0.0)
    assert max(probs, key=probs.get) == "speech"
    assert probs["snore"] < 0.2, f"人声被误判为鼾声: {probs}"
    # 音乐/纯音（低频但有别于鼾声）→ noise，不是 snore
    probs = mapper._map(_fake_yamnet_output(other=0.9), gate_rms=0.0)
    assert max(probs, key=probs.get) == "noise"
    assert probs["snore"] < 0.2
    # 静音 → silence
    probs = mapper._map(_fake_yamnet_output(silence=0.9), gate_rms=0.0)
    assert max(probs, key=probs.get) == "silence"
    # 概率归一化
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)


def test_yamnet_map_rejects_low_frequency_non_snore():
    """核心回归：低频非鼾声（如纯音/音乐）绝不能判成 snore。"""
    from pipeline_audio import YamnetMapperClassifier
    mapper = YamnetMapperClassifier.__new__(YamnetMapperClassifier)
    # other=音乐+纯音，没有任何 snore 类别信号
    probs = mapper._map(_fake_yamnet_output(other=0.8, noise=0.1), gate_rms=0.0)
    assert probs["snore"] < 0.3, f"低频非鼾声被误判: {probs}"
    # 噪声也不能判成 snore
    probs = mapper._map(_fake_yamnet_output(noise=0.9), gate_rms=0.0)
    assert max(probs, key=probs.get) == "noise" and probs["snore"] < 0.2


def test_yamnet_classifier_reject_wrong_output_shape(tmp_path):
    """非 521 输出的模型应被拒绝，触发降级而非崩溃。"""
    from pipeline_audio import YamnetMapperClassifier, TFLiteUnavailable
    fake = tmp_path / "bad.tflite"
    fake.write_bytes(b"0" * 128)
    with pytest.raises(TFLiteUnavailable):
        YamnetMapperClassifier(fake)


def test_audio_pipeline_prefers_yamnet(monkeypatch, tmp_path):
    """初始化时应优先选 YAMNet，其次 CED，最后启发式。"""
    import pipeline_audio
    from pipeline_audio import HeuristicAudioClassifier, YamnetMapperClassifier, CedTinyClassifier

    captured = {}

    def fake_yamnet_init(self, path):
        captured["yamnet"] = path

    def fake_ced_init(self, path):
        raise pipeline_audio.TFLiteUnavailable("no ced")

    monkeypatch.setattr(YamnetMapperClassifier, "__init__", fake_yamnet_init)
    monkeypatch.setattr(CedTinyClassifier, "__init__", fake_ced_init)
    # 构造一个最小 pipeline，只检查分类器选择
    from pipeline_audio import AudioPipeline
    import os
    assets = tmp_path / "assets"
    (assets / "tflite").mkdir(parents=True)
    (assets / "tflite" / "yamnet.tflite").write_bytes(b"0" * 64)
    # 用 fake source 避免真实录音
    src = FakeAudioSource([pcm_silence(0.1)])
    pipe = AudioPipeline({"audio_conf_threshold": 0.6}, root=tmp_path, assets_dir=assets, source=src)
    assert "yamnet" in captured and "yamnet.tflite" in str(captured["yamnet"])


def test_log_mel_shape_and_range():
    extractor = LogMelExtractor(64, 101)
    feats = extractor.transform(pcm_snore(1.0))
    assert feats.shape == (64, 101)
    assert np.all(np.isfinite(feats))
    feats2 = extractor.transform(pcm_snore(0.3))  # 不足 1s 时自动 reflect pad
    assert feats2.shape == (64, 101) and np.all(np.isfinite(feats2))


def test_missing_model_raises_unavailable(tmp_path):
    with pytest.raises(TFLiteUnavailable):
        TFLiteRunner(tmp_path / "nope.tflite")
    with pytest.raises(TFLiteUnavailable):
        CedTinyClassifier(tmp_path / "nope.tflite")


# --------------------------------------------------------------------------- AudioPipeline
def test_pipeline_fails_when_source_cannot_start(tmp_path):
    src = FakeAudioSource([], fail=True)
    pipe = AudioPipeline({"audio_conf_threshold": 0.6}, root=tmp_path, assets_dir=tmp_path / "assets",
                         source=src, calibration_seconds=0.1)
    with pytest.raises(AudioPipelineError):
        pipe.start()
    assert pipe.calibrated is False


def test_pipeline_snore_detection_with_injected_classifier(tmp_path):
    # 2 个校准 chunk（底噪）+ 33 个鼾声 chunk（约 3.3 个 1s 窗）
    chunks = [pcm_silence(0.1)] * 2 + [pcm_snore(0.1)] * 33
    src = FakeAudioSource(chunks)
    detections, levels, units, statuses = [], [], [], []
    calibrated = threading.Event()
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": False},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        classifier=SeqClassifier([_probs("snore", 0.92)]),
        on_detection=detections.append, on_level=lambda ts, lv, rms: levels.append(lv),
        on_audio_unit=lambda pcm, a, b: units.append((len(pcm), b - a)),
        on_calibrated=lambda info: calibrated.set(), on_status=statuses.append,
        calibration_seconds=0.2,
    )
    pipe.start()
    assert calibrated.wait(3.0), "校准未在预期时间完成"
    assert _wait_until(lambda: len(detections) >= 2, 4.0), "打鼾事件未触发"
    info = pipe.status_info()
    assert info["calibrated"] is True and info["audio_model"] == "custom"
    pipe.stop()
    first = detections[0]
    assert first["type"] == "snore" and first["source"] == "audio"
    # 连续 2 个窗才输出：起点是第一个窗起点，终点是第二个窗终点
    assert first["end_ts"] - first["start_ts"] == pytest.approx(2.0, abs=0.05)
    assert first["confidence"] == pytest.approx(0.92)
    assert len(units) >= 10 and units[0][0] == 3200
    assert levels and max(levels) > 0.2
    assert statuses and statuses[0]["audio_source"] == "fake_audio"


def test_pipeline_threshold_controls_detection(tmp_path):
    src = FakeAudioSource([pcm_silence(0.1)] * 22)
    detections = []
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": False},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        classifier=SeqClassifier([_probs("snore", 0.5)]),
        on_detection=detections.append, calibration_seconds=0.1,
    )
    pipe.set_threshold(0.45)  # 启动前把阈值降到 0.45，0.5 的置信度应触发
    pipe.start()
    assert _wait_until(lambda: len(detections) >= 1, 3.0)
    pipe.stop()
    assert all(d["type"] == "snore" for d in detections)


def test_pipeline_speech_goes_through_transcriber(tmp_path):
    chunks = [pcm_silence(0.1)] * 50
    src = FakeAudioSource(chunks)
    transcriber = FakeTranscriber("不要走")
    # 校准 2 窗 + 3 个 speech 窗 + 2 个 silence 窗
    seq = [_probs("speech", 0.9)] * 3 + [_silence_probs()] * 3
    detections = []
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": True},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        classifier=SeqClassifier(seq), transcriber=transcriber,
        on_detection=detections.append, calibration_seconds=0.2,
    )
    pipe.start()
    assert _wait_until(lambda: any(d["type"] == "sleep_talk" for d in detections), 4.0), "梦话未输出"
    deadline = time.time() + 2.0
    while time.time() < deadline and not any(c >= 96000 for c in transcriber.calls):
        time.sleep(0.02)
    pipe.stop()
    talks = [d for d in detections if d["type"] == "sleep_talk"]
    assert talks and talks[0]["transcript"] == "不要走"
    # 增量转写 2s = 64000 字节，结束最终转写 3s = 96000 字节
    assert len(transcriber.calls) >= 2 and max(transcriber.calls) >= 96000
    assert all(d["type"] == "sleep_talk" for d in detections)
    assert all(d["transcript"] == "不要走" for d in detections)


def test_pipeline_speech_invalid_text_is_discarded(tmp_path):
    chunks = [pcm_silence(0.1)] * 46
    src = FakeAudioSource(chunks)
    transcriber = FakeTranscriber("[BLANK_AUDIO]")
    seq = [_probs("speech", 0.9)] * 3 + [_silence_probs()] * 3
    detections = []
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": True},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        classifier=SeqClassifier(seq), transcriber=transcriber,
        on_detection=detections.append, calibration_seconds=0.2,
    )
    pipe.start()
    assert _wait_until(lambda: len(transcriber.calls) >= 2, 4.0)
    wait_deadline = time.time() + 2.0
    while time.time() < wait_deadline and max(transcriber.calls) < 96000:
        time.sleep(0.02)
    time.sleep(0.15)
    pipe.stop()
    assert detections == []
    assert transcriber.calls, "speech 候选应已送入转写器"
    # 关闭转写时不应调用 transcriber
    transcriber.calls.clear()
    src2 = FakeAudioSource(chunks)
    pipe2 = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": False},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src2,
        classifier=SeqClassifier(seq), transcriber=FakeTranscriber("不要走"),
        on_detection=detections.append, calibration_seconds=0.2,
    )
    pipe2.start()
    time.sleep(0.35)
    pipe2.stop()
    assert detections == []


def test_pipeline_fallback_heuristic_when_models_missing(tmp_path):
    # 真实默认分类路径：模型缺失 -> 启发式；喂入连续 90Hz 鼾声 PCM
    snore_chunk = pcm_snore(0.1)
    chunks = [pcm_silence(0.1)] * 2 + [snore_chunk] * 45
    src = FakeAudioSource(chunks, delay=0.001)
    detections = []
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": False},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        on_detection=detections.append, calibration_seconds=0.2,
    )
    pipe.start()
    ok = _wait_until(lambda: any(d["type"] == "snore" for d in detections), 5.0)
    info = pipe.status_info()
    pipe.stop()
    assert ok, f"启发式备用路径未识别出鼾声: {detections} status={info}"
    assert info["audio_model"] == "heuristic" and info["audio_model_reason"]
    assert info["whisper"] == "off"


def test_pipeline_classifier_exception_falls_back(tmp_path):
    class BrokenClassifier:
        source = "ced_tiny"

        def classify(self, pcm, gate_rms=0.0):
            raise RuntimeError("boom")

    chunks = [pcm_silence(0.1)] * 2 + [pcm_snore(0.1)] * 45
    src = FakeAudioSource(chunks)
    detections, statuses = [], []
    pipe = AudioPipeline(
        {"audio_conf_threshold": 0.6, "enable_speech_transcribe": False},
        root=tmp_path, assets_dir=tmp_path / "assets", source=src,
        classifier=BrokenClassifier(), on_detection=detections.append,
        on_status=statuses.append, calibration_seconds=0.2,
    )
    pipe.start()
    ok = _wait_until(lambda: any(d["type"] == "snore" for d in detections), 5.0)
    info = pipe.status_info()
    pipe.stop()
    assert ok and info["audio_model"] == "heuristic"
