"""WAV 回放闭环、媒体类型判定与导出的回归测试（不依赖 Kivy / Android）。"""
import json
import math
import struct
import sys
import types
import wave
from datetime import datetime
from pathlib import Path

import pytest

import audio_player as ap
from storage_manager import StorageManager

ROOT = Path(__file__).resolve().parents[1]


def make_wav(path: Path, seconds: float = 2.0, rate: int = 16000, loud_from: float = 0.5) -> Path:
    """前半安静、后半正弦的 16kHz/单声道/PCM16 WAV。"""
    total = int(seconds * rate)
    frames = []
    for i in range(total):
        t = i / float(rate)
        amp = 0.02 if t < loud_from else 0.6
        frames.append(struct.pack("<h", int(32767 * amp * math.sin(2 * math.pi * 220 * t))))
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"".join(frames))
    return path


def test_media_kind_and_mime():
    assert ap.media_kind("clips/clip_0001_snore.wav") == "audio"
    assert ap.media_kind("clips/continuous_1000.WAV") == "audio"
    assert ap.media_kind("clips/clip.mp3") == "audio"
    assert ap.media_kind("clips/clip_0001_snore.webm") == "video"
    assert ap.media_kind("clips/continuous_1000.mp4") == "video"
    assert ap.media_kind("") == "video"  # 未知扩展名保守按视频处理
    assert ap.media_mime("clips/clip_0001_snore.wav") == "audio/wav"
    assert ap.media_mime("clips/continuous_1000.webm") == "video/webm"
    assert ap.media_mime("clips/unknown.xyz") == "application/octet-stream"


def test_wav_duration_and_envelope(tmp_path):
    path = make_wav(tmp_path / "clip.wav", seconds=2.0)
    assert ap.wav_duration_seconds(path) == pytest.approx(2.0, abs=0.001)
    assert ap.wav_duration_seconds(tmp_path / "missing.wav") == 0.0
    envelope = ap.wave_envelope(path, slots=64)
    assert len(envelope) == 64
    assert max(envelope) == pytest.approx(1.0, abs=1e-6)
    # 0.5 秒之前安静、之后响亮（64 槽 / 2 秒 => 前 16 槽安静），包络反映真实音频
    assert sum(envelope[:16]) / 16.0 < 0.1
    assert sum(envelope[16:]) / 48.0 > 0.8
    assert ap.wave_envelope(tmp_path / "missing.wav") == []
    (tmp_path / "bogus.wav").write_bytes(b"not a wav")
    assert ap.wave_envelope(tmp_path / "bogus.wav") == []


def test_warmup_audio_player_is_safe_on_pc(monkeypatch):
    for key in ("ANDROID_ARGUMENT", "ANDROID_PRIVATE"):
        monkeypatch.delenv(key, raising=False)
    assert ap._is_android() is False
    assert ap.warmup_audio_player() is False


class FakeSound:
    length = 3.0

    def __init__(self, source=""):
        self.source = source
        self.state = "stop"
        self._pos = 0.0
        self.play_calls = 0
        self.seek_calls = []
        self.unloaded = False

    def play(self):
        self.play_calls += 1
        self.state = "play"
        self._pos = 0.0

    def stop(self):
        self.state = "stop"

    def seek(self, pos):
        self.seek_calls.append(pos)
        self._pos = pos

    def get_pos(self):
        return self._pos if self.state == "play" else 0.0

    def unload(self):
        self.unloaded = True


def _install_fake_sdl2(monkeypatch, sound_holder):
    """注入假 kivy.core.audio.audio_sdl2，验证后端逻辑而无需安装 Kivy。"""
    kivy = types.ModuleType("kivy")
    core = types.ModuleType("kivy.core")
    audio = types.ModuleType("kivy.core.audio")
    sdl2 = types.ModuleType("kivy.core.audio.audio_sdl2")

    class SoundSDL2(FakeSound):
        def __init__(self, source=""):
            super().__init__(source)
            sound_holder.append(self)

    sdl2.SoundSDL2 = SoundSDL2
    audio.SoundLoader = types.SimpleNamespace(load=lambda _path: None)
    monkeypatch.setitem(sys.modules, "kivy", kivy)
    monkeypatch.setitem(sys.modules, "kivy.core", core)
    monkeypatch.setitem(sys.modules, "kivy.core.audio", audio)
    monkeypatch.setitem(sys.modules, "kivy.core.audio.audio_sdl2", sdl2)


def test_soundloader_backend_play_pause_seek(monkeypatch, tmp_path):
    holder = []
    _install_fake_sdl2(monkeypatch, holder)
    backend = ap.SoundLoaderBackend(str(make_wav(tmp_path / "clip.wav", 0.2)))
    sound = holder[0]
    assert backend._provider == "sdl2" and backend.duration == pytest.approx(3.0)
    backend.play()
    assert backend.is_playing and sound.play_calls == 1
    sound.seek(1.2)
    backend.pause()
    assert not backend.is_playing and backend._paused_at == pytest.approx(1.2)
    backend.play()
    assert sound.seek_calls[-1] == pytest.approx(1.2)  # 暂停后从原位置续播
    backend.seek(0.5)
    assert sound.seek_calls[-1] == pytest.approx(0.5) and backend.position == pytest.approx(0.5)
    backend.close()
    assert sound.unloaded


def test_create_audio_backend_falls_back(monkeypatch, tmp_path):
    for key in ("ANDROID_ARGUMENT", "ANDROID_PRIVATE"):
        monkeypatch.delenv(key, raising=False)
    _install_fake_sdl2(monkeypatch, [])
    backend, reason = ap.create_audio_backend(str(make_wav(tmp_path / "clip.wav", 0.2)))
    assert backend is not None and reason == "" and backend.name == "kivy-soundloader"
    # Android 优先系统 MediaPlayer；pyjnius 不可用时自动降级到 Kivy 后端
    fake_jnius = types.ModuleType("jnius")
    fake_jnius.autoclass = lambda _name: (_ for _ in ()).throw(RuntimeError("no jnius"))
    monkeypatch.setitem(sys.modules, "jnius", fake_jnius)
    backend2, reason2 = ap.create_audio_backend(str(tmp_path / "clip.wav"), android=True)
    assert backend2 is not None and "android-mediaplayer" in reason2


def _evt(event_id, etype, start, end):
    return {"id": event_id, "type": etype, "start_ts": start, "end_ts": end, "confidence": 0.9}


def test_wav_playback_plan_uses_real_duration(tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    t0 = clock[0]
    storage.start_session("event", started_at=t0, date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", t0 + 10, t0 + 12))
    clips = storage.clips_dir("2026-12-17")
    wav = make_wav(clips / "clip_0001_snore.wav", seconds=4.0)
    rel = "clips/clip_0001_snore.wav"
    # 故意让 wallclock 元数据与 WAV 真实时长不一致，验证以 WAV 头为准
    storage.attach_clip("2026-12-17", "e1", {
        "path": rel, "kind": "clip", "start_ts": t0 + 8.0, "end_ts": t0 + 20.0,
        "size_bytes": wav.stat().st_size,
    })
    storage.finish_session("2026-12-17", ended_at=t0 + 3600)
    plan = storage.build_playback_plan(storage.load_day("2026-12-17"), "e1")
    assert plan["available"] is True
    assert plan["media_kind"] == "audio"
    assert plan["duration"] == pytest.approx(4.0, abs=0.001)
    assert plan["play_start_seconds"] == pytest.approx(2.0, abs=0.001)
    assert plan["markers"][0]["fraction"] == pytest.approx(0.5, abs=0.001)


def test_export_wav_uses_audio_mime_and_download_dir(monkeypatch, tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    export_root = tmp_path / "exports"
    storage = StorageManager(tmp_path / "root", clock=lambda: clock[0], export_root=export_root)
    t0 = clock[0]
    storage.start_session("event", started_at=t0, date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", t0 + 10, t0 + 12))
    clips = storage.clips_dir("2026-12-17")
    wav = make_wav(clips / "clip_0001_snore.wav", seconds=0.3)
    rel = "clips/clip_0001_snore.wav"
    storage.attach_clip("2026-12-17", "e1", {
        "path": rel, "kind": "clip", "start_ts": t0 + 9, "end_ts": t0 + 12,
        "size_bytes": wav.stat().st_size,
    })
    storage.finish_session("2026-12-17", ended_at=t0 + 60)
    calls = []

    def fake_publish(local_path, filename, mime, is_video):
        calls.append((filename, mime, is_video))
        return str(export_root / filename)

    monkeypatch.setattr(storage, "_publish_mediastore", fake_publish)
    results = storage.export_media("2026-12-17", ["e1"])
    assert len(results) == 1 and results[0]["ok"] and results[0]["kind"] == "audio"
    assert calls == [("SleepWatcher_2026-12-17_clip_0001_snore.wav", "audio/wav", False)]


def test_missing_media_path_is_repaired_from_clips(tmp_path):
    """片段已落盘但事件关联丢失时，读取应自愈，保证报告页可回放。"""
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    t0 = clock[0]
    storage.start_session("event", started_at=t0, date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", t0 + 10, t0 + 12))
    wav = make_wav(storage.clips_dir("2026-12-17") / "clip_0001_snore.wav", 0.3)
    rel = "clips/clip_0001_snore.wav"
    storage.attach_clip("2026-12-17", "e1", {
        "path": rel, "kind": "clip", "event_id": "e1",
        "start_ts": t0 + 9, "end_ts": t0 + 12, "size_bytes": wav.stat().st_size,
    })
    # 模拟异步编码与会话结束的竞态：元数据里片段关联被写空
    path = storage.events_path("2026-12-17")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["events"][0]["media_path"] = None
    raw["events"][0]["clip_start_ts"] = None
    raw["events"][0]["clip_end_ts"] = None
    path.write_text(json.dumps(raw), encoding="utf-8")

    day = storage.load_day("2026-12-17")
    assert day["events"][0]["media_path"] == rel
    assert day["events"][0]["clip_start_ts"] == pytest.approx(t0 + 9)
    storage.finish_session("2026-12-17", ended_at=t0 + 60)
    plan = storage.build_playback_plan(storage.load_day("2026-12-17"), "e1")
    assert plan["available"] and plan["media_kind"] == "audio"
    # 修复结果会在下一次写入时一并持久化
    assert storage.load_day("2026-12-17")["events"][0]["media_path"] == rel
    # 文件被删除时不能凭空补出关联
    wav.unlink()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["events"][0]["media_path"] = None
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert storage.load_day("2026-12-17")["events"][0]["media_path"] is None


def test_content_values_put_boxes_integers(monkeypatch):
    """MIUI 上 pyjnius 不会自动装箱 int，必须传 java.lang.Integer 包装对象。"""
    class Box:
        def __init__(self, value):
            self.value = value

    fake_jnius = types.ModuleType("jnius")
    fake_jnius.autoclass = lambda _name: Box
    monkeypatch.setitem(sys.modules, "jnius", fake_jnius)
    from storage_manager import content_values_put

    calls = []

    class Values:
        def put(self, key, value):
            calls.append((key, value))

    content_values_put(Values(), "is_pending", 1)
    assert calls[0][0] == "is_pending" and isinstance(calls[0][1], Box)
    assert calls[0][1].value == 1
    content_values_put(Values(), "_display_name", "clip.wav")
    assert calls[1] == ("_display_name", "clip.wav")
    content_values_put(Values(), "flag", True)
    assert isinstance(calls[2][1], Box) and calls[2][1].value is True

    class PickyValues:
        def put(self, key, value):
            if isinstance(value, Box):
                raise RuntimeError("no matching overload")
            calls.append((key, value))

    content_values_put(PickyValues(), "is_pending", 0)
    assert calls[-1] == ("is_pending", 0)


def test_wav_playback_ui_contract():
    """报告页必须绕过 core.video 播纯音频，并带波形/进度兜底/主线程预热。"""
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    for needed in ("create_audio_backend", "wave_envelope", "wav_duration_seconds",
                   "warmup_audio_player", "media_kind", "def _draw_envelope",
                   "def _poll", "_wall_start", "def supports", "audio_mode"):
        assert needed in main_text, needed
    assert "点击播放收听音频片段" in main_text
    assert "音频片段 WAV" in main_text
    ap_text = (ROOT / "audio_player.py").read_text(encoding="utf-8")
    assert "android.media.MediaPlayer" in ap_text
    assert "android.media.MediaPlayer" in ap_text and "getCurrentPosition" in ap_text
    assert "audio_sdl2" in ap_text and "def wave_envelope" in ap_text
    st_text = (ROOT / "storage_manager.py").read_text(encoding="utf-8")
    assert "media_mime(rel)" in st_text and 'plan["media_kind"]' in st_text
