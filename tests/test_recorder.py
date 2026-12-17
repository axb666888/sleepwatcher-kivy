import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

import recorder as rec_mod
from helpers import make_jpeg, pcm_snore
from recorder import (
    ContinuousRecorder, EventClipRecorder, MediaRingBuffer, Recorder,
    build_clip_encode_command, build_continuous_encode_command, ffmpeg_available,
    locate_ffmpeg_binary, probe_ffmpeg,
)
from storage_manager import StorageManager

FFMPEG_OK, FFMPEG_REASON = ffmpeg_available()
requires_ffmpeg = pytest.mark.skipif(not FFMPEG_OK, reason=f"FFmpeg 不可用: {FFMPEG_REASON}")


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,size,format_name",
         "-show_entries", "stream=codec_name,codec_type,width,height,sample_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _evt(eid="e1", etype="snore", start=1000.4, end=1000.9, conf=0.9):
    return {"id": eid, "type": etype, "start_ts": start, "end_ts": end, "confidence": conf,
            "media_path": None, "transcript": "", "clip_start_ts": None, "clip_end_ts": None}


def _push_pair(rec, now, t, step=0.1, seed=0):
    rec.push_audio(pcm_snore(0.1), t, t + 0.1)
    rec.push_video(make_jpeg(seed), t + 0.05)
    now[0] = t + 0.1


# --------------------------------------------------------------------------- 环形缓冲 / 命令
def test_ring_buffer_snapshot_and_prune():
    ring = MediaRingBuffer(3.0)
    for i in range(10):
        ring.push(i * 0.5, i * 0.5 + 0.5, b"x")
    assert len(ring) == 7
    # newest_ts = 5.0 -> horizon 2.0；ts_end < 2.0 的被丢弃，保留 ts_end >= 2.0 的分片
    assert ring._items[0].ts_end >= 2.0 and len(ring) == 7
    snap = ring.snapshot(4.05, 5.5)
    assert [u.ts_start for u in snap] == [4.0, 4.5]
    assert ring.snapshot(100.0, 101.0) == []
    ring.set_max_seconds(1.0)
    assert ring._items[0].ts_end >= 4.0 and len(ring) <= 3


def test_command_builders_include_webm_encoders(tmp_path):
    vod = build_clip_encode_command("ffmpeg", tmp_path / "v.mjpeg", tmp_path / "a.pcm", tmp_path / "o.webm", 7.0)
    assert "-f" in vod and "mjpeg" in vod and "s16le" in vod
    assert "libvpx" in vod and "libopus" in vod and "webm" in vod
    assert vod[vod.index("-map") + 1] == "0:v:0"
    assert "1:a:0" in vod and "-avoid_negative_ts" in vod and "make_zero" in vod
    audio_only = build_clip_encode_command("ffmpeg", None, tmp_path / "a.pcm", tmp_path / "o.webm", 7.0)
    assert "-vn" in audio_only and "0:a:0" in audio_only and "-an" not in audio_only
    video_only = build_clip_encode_command("ffmpeg", tmp_path / "v.mjpeg", None, tmp_path / "o.webm", 7.0)
    assert "-an" in video_only and "mjpeg" in video_only
    cont = build_continuous_encode_command("ffmpeg", 43210, tmp_path / "o.webm", 7.0, True)
    joined = " ".join(cont)
    assert "pipe:0" in joined and "tcp://127.0.0.1:43210" in joined
    assert "use_wallclock_as_timestamps" in joined and "libvpx" in joined and "libopus" in joined
    cont_audio = build_continuous_encode_command("ffmpeg", 43211, tmp_path / "o.webm", 7.0, False)
    joined2 = " ".join(cont_audio)
    assert "pipe:0" not in joined2 and "-vn" in cont_audio and "0:a:0" in cont_audio


def test_locate_ffmpeg_explicit_missing_returns_none(tmp_path):
    assert locate_ffmpeg_binary(explicit=str(tmp_path / "no_such_ffmpeg")) is None
    if FFMPEG_OK:
        found = locate_ffmpeg_binary()
        assert found is not None and Path(found).is_file()
        ok, reason, version = probe_ffmpeg(str(found))
        assert ok and reason == ""


# --------------------------------------------------------------------------- 模式 A
@requires_ffmpeg
def test_event_clip_recording_end_to_end(tmp_path):
    now = [1000.0]
    storage = StorageManager(tmp_path, clock=lambda: now[0], export_root=tmp_path / "exports")
    storage.start_session("event", started_at=1000.0, date_str="2026-12-17")
    ev = _evt()
    storage.upsert_event("2026-12-17", ev)
    ready, errors = [], []
    ready_event = threading.Event()

    def on_ready(clip, updated):
        ready.append((clip, updated))
        ready_event.set()

    rec = Recorder("event", storage, "2026-12-17", {"save_media": True, "pre_buffer_seconds": 1},
                   root=tmp_path, assets_dir=tmp_path / "assets", on_clip_ready=on_ready,
                   on_error=errors.append, clock=lambda: now[0], fps=10.0)
    rec.start_session(1000.0)
    t = 1000.0
    for i in range(10):  # 1s 预缓冲
        _push_pair(rec, now, t, seed=i)
        t = round(t + 0.1, 3)
    rec.trigger_event(ev, True)
    assert len(rec._impl._active_jobs) == 1
    for i in range(80):
        _push_pair(rec, now, t, seed=10 + i)
        t = round(t + 0.1, 3)
        if ready_event.is_set():
            break
        ready_event.wait(0.05)
    assert ready_event.is_set(), f"片段未完成: errors={errors}"
    rec.stop_session(now[0])
    assert errors == []
    clip, updated = ready[0]
    assert clip["path"] == "clips/clip_0001_snore.webm"
    assert clip["kind"] == "clip" and clip["event_id"] == "e1"
    assert clip["start_ts"] == pytest.approx(1000.0, abs=0.11)
    assert clip["end_ts"] == pytest.approx(1006.0, abs=0.11)
    assert clip["size_bytes"] > 1000
    assert updated is not None and updated["media_path"] == clip["path"]
    abs_path = storage.resolve_media("2026-12-17", clip["path"])
    assert abs_path.is_file() and abs_path.stat().st_size == clip["size_bytes"]
    info = _probe(abs_path)
    codecs = {s["codec_type"]: s["codec_name"] for s in info["streams"]}
    assert codecs.get("video") == "vp8" and codecs.get("audio") == "opus"
    # 10fps 的 61 帧视频 ≈ 6.1s，音频 6.0s，取 FFmpeg 输出时长
    assert 5.5 <= float(info["format"]["duration"]) <= 6.6
    # events.json 已同步绑定，会话结束后回放计划可用
    storage.finish_session("2026-12-17", ended_at=now[0])
    day = storage.load_day("2026-12-17")
    assert day["clips"][0]["path"] == clip["path"]
    plan = storage.build_playback_plan(day, "e1")
    assert plan["available"] is True and plan["play_start_seconds"] == pytest.approx(0.4, abs=0.11)
    assert plan["markers"][0]["event_id"] == "e1"
    # 临时文件应清理干净
    assert not list((tmp_path / "tmp").glob("clip_*"))


@requires_ffmpeg
def test_event_clip_audio_only_and_no_media_mode(tmp_path):
    now = [2000.0]
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    storage.start_session("event", started_at=2000.0, date_str="2026-12-16")
    ev = _evt("audio1", "snore", 2000.3, 2000.8)
    storage.upsert_event("2026-12-16", ev)
    ready = []
    done = threading.Event()
    rec = Recorder("event", storage, "2026-12-16", {"save_media": True, "pre_buffer_seconds": 1},
                   root=tmp_path, assets_dir=tmp_path / "assets",
                   on_clip_ready=lambda c, e: (ready.append((c, e)), done.set()),
                   on_error=lambda m: None, clock=lambda: now[0], fps=10.0)
    rec.start_session(2000.0)
    t = 2000.0
    for _ in range(10):
        rec.push_audio(pcm_snore(0.1), t, t + 0.1)
        t = round(t + 0.1, 3)
        now[0] = t
    rec.trigger_event(ev, True)
    for _ in range(75):
        rec.push_audio(pcm_snore(0.1), t, t + 0.1)
        t = round(t + 0.1, 3)
        now[0] = t
    assert done.wait(15.0), "纯音频片段未在预期时间内完成编码"
    rec.stop_session(now[0])
    clip, _ = ready[0]
    info = _probe(storage.resolve_media("2026-12-16", clip["path"]))
    codecs = [s["codec_type"] for s in info["streams"]]
    assert codecs == ["audio"] and info["streams"][0]["codec_name"] == "opus"

    # save_media=False：不触发任何录制，也不报错
    before_tmp = set((tmp_path / "tmp").glob("*")) if (tmp_path / "tmp").exists() else set()
    errors = []
    storage.start_session("event", started_at=now[0], date_str="2026-12-15")
    ev2 = _evt("nm1", "turn", now[0] + 0.2, now[0] + 0.4)
    storage.upsert_event("2026-12-15", ev2)
    rec2 = Recorder("event", storage, "2026-12-15", {"save_media": False},
                    root=tmp_path, assets_dir=tmp_path / "assets", on_error=errors.append,
                    clock=lambda: now[0], fps=10.0)
    rec2.start_session(now[0])
    rec2.push_audio(pcm_snore(0.1), now[0], now[0] + 0.1)
    rec2.push_video(make_jpeg(1), now[0] + 0.05)
    rec2.trigger_event(ev2, True)
    now[0] += 1.0
    rec2.stop_session(now[0])
    assert errors == []
    assert storage.load_day("2026-12-15")["clips"] == []


def test_event_recorder_wav_fallback_when_ffmpeg_missing(tmp_path):
    """FFmpeg 二进制缺失时不再只报错：Recorder 门面也应产出 WAV 片段。"""
    now = [3000.0]
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    storage.start_session("event", started_at=3000.0, date_str="2026-12-14")
    ev = _evt("m1", "snore", 3000.2, 3000.5)
    storage.upsert_event("2026-12-14", ev)
    errors, ready = [], []
    rec = Recorder("event", storage, "2026-12-14", {"save_media": True, "pre_buffer_seconds": 1},
                   root=tmp_path, assets_dir=tmp_path / "assets",
                   ffmpeg_bin=str(tmp_path / "missing_ffmpeg"), on_error=errors.append,
                   on_clip_ready=lambda c, e: ready.append(c),
                   clock=lambda: now[0], fps=10.0)
    rec.start_session(3000.0)
    audio = pcm_snore(0.1)
    for i in range(30):
        rec.push_audio(audio, 3000.0 + i * 0.1, 3000.0 + (i + 1) * 0.1)
    rec.trigger_event(ev, True)
    rec.trigger_event(_evt("m2", "turn", 3000.3, 3000.4), True)
    for i in range(30, 90):
        rec.push_audio(audio, 3000.0 + i * 0.1, 3000.0 + (i + 1) * 0.1)
    rec.stop_session(3009.0)
    assert errors == []
    day = storage.load_day("2026-12-14")
    assert len(day["clips"]) == 2 and all(c["path"].endswith(".wav") for c in day["clips"])
    assert {c["path"] for c in ready} == {c["path"] for c in day["clips"]}
    m1 = next(e for e in day["events"] if e["id"] == "m1")
    assert m1["media_path"] and m1["media_path"].endswith(".wav")


# --------------------------------------------------------------------------- 模式 B
@requires_ffmpeg
def test_continuous_recording_realtime_audio_video(tmp_path):
    storage = StorageManager(tmp_path)
    ready, errors = [], []
    rec = Recorder("continuous", storage, "2026-12-17", {"save_media": True},
                   root=tmp_path, assets_dir=tmp_path / "assets",
                   on_clip_ready=lambda c, e: ready.append((c, e)), on_error=errors.append,
                   fps=10.0)
    t0 = time.time()
    storage.start_session("continuous", started_at=t0, date_str="2026-12-17")
    rec.start_session(t0)
    n = 0
    next_audio = t0
    audio = pcm_snore(0.1)
    while time.time() - t0 < 2.3:
        now = time.time()
        while next_audio <= now:
            rec.push_audio(audio, next_audio - 0.1, next_audio)
            next_audio += 0.1
        rec.push_video(make_jpeg(n, size=(320, 240)), now)
        n += 1
        time.sleep(0.09)
    clip = rec.stop_session(time.time())
    assert errors == []
    assert clip is not None and clip["kind"] == "continuous" and clip["size_bytes"] > 1000
    assert ready and ready[0][0]["path"] == clip["path"]
    abs_path = storage.resolve_media("2026-12-17", clip["path"])
    info = _probe(abs_path)
    codecs = {s["codec_type"]: s["codec_name"] for s in info["streams"]}
    assert codecs.get("video") == "vp8" and codecs.get("audio") == "opus"
    duration = float(info["format"]["duration"])
    # 录制 ~2.3s，输出应从 0 开始且时长在合理范围（修复过 wallclock 大时间戳问题）
    assert 1.4 <= duration <= 3.2, duration
    assert clip["start_ts"] >= t0 - 0.5 and clip["end_ts"] - clip["start_ts"] >= 1.5
    day = storage.load_day("2026-12-17")
    assert day["clips"][-1]["kind"] == "continuous" and day["clips"][-1]["path"] == clip["path"]
    # 事件标记回放计划
    storage.upsert_event("2026-12-17", _evt("c1", "turn", clip["start_ts"] + 1.0, clip["start_ts"] + 1.2))
    storage.finish_session("2026-12-17", ended_at=clip["end_ts"], continuous_clip=clip)
    plan = storage.build_playback_plan(storage.load_day("2026-12-17"), "c1")
    assert plan["available"] is True and plan["duration"] == pytest.approx(clip["end_ts"] - clip["start_ts"])
    assert plan["markers"][0]["offset_seconds"] == pytest.approx(1.0, abs=0.1)


@requires_ffmpeg
def test_continuous_audio_only_fallback_without_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(rec_mod, "CONTINUOUS_GRACE_SECONDS", 0.4)
    storage = StorageManager(tmp_path)
    errors = []
    t0 = 5000.0
    storage.start_session("continuous", started_at=t0, date_str="2026-12-13")
    rec = ContinuousRecorder(storage, "2026-12-13", {"save_media": True}, root=tmp_path,
                             assets_dir=tmp_path / "assets", on_error=errors.append, fps=10.0)
    rec.start_session(t0)
    audio = pcm_snore(0.1)
    for i in range(12):
        ts = t0 + (i + 1) * 0.1
        rec.push_audio(audio, ts - 0.1, ts)
    clip = rec.stop_session(t0 + 1.25)
    assert errors == []
    assert clip is not None and clip["kind"] == "continuous"
    info = _probe(storage.resolve_media("2026-12-13", clip["path"]))
    streams = info["streams"]
    assert len(streams) == 1 and streams[0]["codec_type"] == "audio" and streams[0]["codec_name"] == "opus"
    assert clip["start_ts"] == pytest.approx(t0, abs=0.11)
    assert clip["end_ts"] == pytest.approx(t0 + 1.2, abs=0.11)


# --------------------------------------------------------------------------- 无 FFmpeg 时的 WAV 降级
def test_event_clip_wav_fallback_without_ffmpeg(tmp_path, monkeypatch):
    """Android 包不含 FFmpeg 二进制时，事件音频仍必须保存为可回放 WAV。"""
    import wave

    monkeypatch.setattr(rec_mod, "locate_ffmpeg_binary", lambda *a, **k: None)
    storage = StorageManager(tmp_path)
    errors = []
    t0 = 1000.0
    storage.start_session("event", started_at=t0, date_str="2026-12-17")
    rec = EventClipRecorder(storage, "2026-12-17", {"save_media": True}, root=tmp_path,
                            assets_dir=tmp_path / "assets", on_error=errors.append,
                            clock=lambda: t0 + 3.0)
    rec.start_session(t0)
    audio = pcm_snore(0.1)
    for i in range(30):
        rec.push_audio(audio, t0 + i * 0.1, t0 + (i + 1) * 0.1)
    event = _evt("e1", "snore", start=t0 + 1.0, end=t0 + 1.5)
    storage.upsert_event("2026-12-17", event)
    rec.trigger_event(event)
    # 推到 capture_until（now+post_roll）之后，触发 job 收尾
    for i in range(30, 100):
        rec.push_audio(audio, t0 + i * 0.1, t0 + (i + 1) * 0.1)
    rec.stop_session(t0 + 10.0)
    assert errors == []
    day = storage.load_day("2026-12-17")
    assert len(day["clips"]) == 1
    clip = day["clips"][0]
    assert clip["path"].endswith(".wav")
    stored = next(e for e in day["events"] if e["id"] == "e1")
    assert stored["media_path"] == clip["path"]
    wav_path = storage.resolve_media("2026-12-17", clip["path"])
    with wave.open(str(wav_path), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 16000
        assert reader.getnframes() > 16000
    storage.finish_session("2026-12-17", ended_at=t0 + 10.0)
    plan = storage.build_playback_plan(storage.load_day("2026-12-17"))
    assert plan["available"] is True and plan["media_path"] == clip["path"]


def test_continuous_wav_fallback_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(rec_mod, "locate_ffmpeg_binary", lambda *a, **k: None)
    monkeypatch.setattr(rec_mod, "CONTINUOUS_GRACE_SECONDS", 0.4)
    import wave

    storage = StorageManager(tmp_path)
    errors = []
    t0 = 5000.0
    storage.start_session("continuous", started_at=t0, date_str="2026-12-13")
    rec = ContinuousRecorder(storage, "2026-12-13", {"save_media": True}, root=tmp_path,
                             assets_dir=tmp_path / "assets", on_error=errors.append,
                             clock=lambda: t0)
    rec.start_session(t0)
    audio = pcm_snore(0.1)
    for i in range(12):
        ts = t0 + (i + 1) * 0.1
        rec.push_audio(audio, ts - 0.1, ts)
    clip = rec.stop_session(t0 + 1.25)
    assert errors == []
    assert clip is not None and clip["kind"] == "continuous"
    assert clip["path"].endswith(".wav")
    with wave.open(str(storage.resolve_media("2026-12-13", clip["path"])), "rb") as reader:
        assert reader.getframerate() == 16000
        assert reader.getnframes() > 8000
    assert clip["start_ts"] == pytest.approx(t0, abs=0.11)
    assert clip["end_ts"] == pytest.approx(t0 + 1.2, abs=0.11)
