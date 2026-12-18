"""全程底稿录制测试：即使零事件、零检测，也必须留下可回放的原始音视频。

兜底目标：漏检不丢数据。底稿与事件切片并行、独立编号、独立索引。
"""
import wave

import pytest

from helpers import make_jpeg, pcm_snore
from recorder import BaselineRecorder, Recorder
from storage_manager import StorageManager


def _cfg(**overrides):
    config = {
        "save_media": True,
        "enable_audio": True,
        "enable_video": True,
        "save_video_clips": True,
        "enable_baseline_recording": True,
        "baseline_segment_seconds": 5,
    }
    config.update(overrides)
    return config


def test_baseline_saves_zero_event_session(tmp_path):
    """零事件场景：停止后底稿索引与文件都在，事件列表为空。"""
    now = [1000.0]
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    rec = Recorder("event", storage, "2026-12-18", _cfg(), root=tmp_path, clock=lambda: now[0])
    assert rec.baseline_enabled
    rec.start_session(1000.0)
    # 只推送媒体，从头到尾不触发任何事件
    t = 1000.0
    for i in range(120):
        rec.push_audio(pcm_snore(0.1), t, t + 0.1)
        rec.push_video(make_jpeg(seed=i), t + 0.05)
        t = round(t + 0.1, 3)
        now[0] = t
    rec.stop_session(t)
    day = storage.load_day("2026-12-18")
    assert day["events"] == []
    base = storage.baseline_clips(day)
    assert any(c["kind"] == "baseline_audio" for c in base)
    assert any(c["kind"] == "baseline_video" for c in base)
    for c in base:
        assert storage.resolve_media("2026-12-18", c["path"]).is_file()
    wav_path = next(c["path"] for c in base if c["kind"] == "baseline_audio")
    with wave.open(str(storage.resolve_media("2026-12-18", wav_path)), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        assert w.getnframes() >= 24000  # 至少 1.5 秒音频
    avi_path = next(c["path"] for c in base if c["kind"] == "baseline_video")
    with open(storage.resolve_media("2026-12-18", avi_path), "rb") as f:
        assert f.read(4) == b"RIFF"


def test_baseline_disabled_by_config(tmp_path):
    """开关关闭时不产生底稿，也不影响正常事件录制入口。"""
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    rec = Recorder(
        "event", storage, "2026-12-18",
        _cfg(enable_baseline_recording=False), root=tmp_path,
    )
    assert not rec.baseline_enabled
    rec.start_session(1000.0)
    rec.push_audio(pcm_snore(0.1), 1000.0, 1000.1)
    rec.stop_session(1000.1)
    assert storage.load_day("2026-12-18")["baseline_clips"] == []


def test_baseline_segment_rotation(tmp_path):
    """超过分片时长后滚动落盘多段，编号独立递增。"""
    now = [2000.0]
    cfg = _cfg(baseline_segment_seconds=1)  # 1 分钟 = 60 秒
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    storage.start_session("event", 2000.0, date_str="2026-12-18")
    rec = Recorder("event", storage, "2026-12-18", cfg, root=tmp_path, clock=lambda: now[0])
    rec.start_session(2000.0)
    # 模拟 150 秒：应产生 2 段完整底稿（>20 秒的尾段也可能保留）
    t = 2000.0
    for i in range(150):
        rec.push_audio(pcm_snore(1.0), t, t + 1.0)
        now[0] = t + 1.0
        t += 1.0
    rec.stop_session(t)
    base = storage.baseline_clips(storage.load_day("2026-12-18"))
    audio = [c for c in base if c["kind"] == "baseline_audio"]
    assert len(audio) >= 2, f"segments: {[c['path'] for c in audio]}"
    names = sorted(c["path"] for c in audio)
    assert names[0] != names[1]


def test_baseline_does_not_touch_event_clip_index(tmp_path):
    """底稿不能占用事件片段的 next_clip_index。"""
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    before = storage.load_day("2026-12-18")["next_clip_index"]
    base = BaselineRecorder(storage, "2026-12-18", _cfg(), root=tmp_path)
    base.start_session(1000.0)
    base.push_audio(pcm_snore(1.0), 1000.0, 1001.0)
    base.stop_session(1001.0)
    after = storage.load_day("2026-12-18")["next_clip_index"]
    assert before == after == 1


def test_baseline_too_short_segment_discarded(tmp_path):
    """极短会话不产生无意义的小文件。"""
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    rec = Recorder("event", storage, "2026-12-18", _cfg(), root=tmp_path)
    rec.start_session(1000.0)
    rec.push_audio(pcm_snore(0.1), 1000.0, 1000.1)
    rec.stop_session(1000.1)
    assert storage.load_day("2026-12-18")["baseline_clips"] == []


def test_baseline_survives_delete_event(tmp_path):
    """删除事件不应删除底稿（底稿是完整性兜底，与事件解耦）。"""
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    rec = Recorder("event", storage, "2026-12-18", _cfg(), root=tmp_path)
    rec.start_session(1000.0)
    for i in range(120):
        rec.push_audio(pcm_snore(0.1), 1000 + i * 0.1, 1000 + i * 0.1 + 0.1)
    rec.stop_session(1012.0)
    storage.finish_session("2026-12-18", ended_at=1012.0)
    base_before = storage.baseline_clips(storage.load_day("2026-12-18"))
    assert base_before
    # 造一个事件并删除
    storage.upsert_event("2026-12-18", {
        "id": "e1", "type": "snore", "start_ts": 1000.5, "end_ts": 1000.9,
        "confidence": 0.9, "media_path": None,
    })
    storage.delete_events("2026-12-18", ["e1"])
    base_after = storage.baseline_clips(storage.load_day("2026-12-18"))
    assert base_after == base_before
    for c in base_after:
        assert storage.resolve_media("2026-12-18", c["path"]).is_file()


def test_continuous_mode_has_video_baseline_without_ffmpeg(tmp_path):
    """连续模式无 FFmpeg 时只有连续 WAV，底稿补上视频，整夜仍有画面可回看。"""
    now = [5000.0]
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    storage.start_session("continuous", 5000.0, date_str="2026-12-18")
    rec = Recorder(
        "continuous", storage, "2026-12-18", _cfg(),
        root=tmp_path, assets_dir=tmp_path / "assets",
        ffmpeg_bin=str(tmp_path / "missing_ffmpeg"),
        clock=lambda: now[0],
    )
    rec.start_session(5000.0)
    t = 5000.0
    for i in range(120):
        rec.push_audio(pcm_snore(0.1), t, t + 0.1)
        rec.push_video(make_jpeg(seed=i), t + 0.05)
        now[0] = t + 0.1
        t = round(t + 0.1, 3)
    rec.stop_session(t)
    day = storage.load_day("2026-12-18")
    baseline = storage.baseline_clips(day)
    video = [c for c in baseline if c["kind"] == "baseline_video"]
    assert video, "连续模式无 FFmpeg 时也必须留下视频底稿"
    avi = storage.resolve_media("2026-12-18", video[0]["path"])
    assert avi.is_file() and avi.stat().st_size > 512
    with avi.open("rb") as f:
        assert f.read(4) == b"RIFF"


def test_baseline_config_sanitized():
    from storage_manager import DEFAULT_CONFIG, sanitize_config
    cfg = sanitize_config({})
    assert cfg["enable_baseline_recording"] is True
    assert cfg["baseline_segment_seconds"] == 5
    cfg = sanitize_config({"enable_baseline_recording": False, "baseline_segment_seconds": 99})
    assert cfg["enable_baseline_recording"] is False
    assert cfg["baseline_segment_seconds"] == 60


def test_ui_contract_for_baseline_observability():
    """UI 必须把底稿状态与开关暴露给用户，避免零事件时误以为功能坏了。"""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    main_text = (root / "main.py").read_text(encoding="utf-8")
    monitor_kv = (root / "ui" / "monitor.kv").read_text(encoding="utf-8")
    settings_kv = (root / "ui" / "settings.kv").read_text(encoding="utf-8")
    assert 'baseline_status_text = StringProperty("底稿：未开始")' in main_text
    assert "app.baseline_status_text" in monitor_kv
    assert "id: baseline_switch" in settings_kv
    assert "pref_enable_baseline" in main_text
    # 零事件但底稿存在时必须显式提示
    assert "未识别到打鼾" in main_text and "全程底稿已保存" in main_text


def test_baseline_video_sampled_at_low_fps(tmp_path):
    """底稿视频必须低帧率抽帧，避免 5 分钟全帧缓存导致手机 OOM。"""
    from recorder import BASELINE_VIDEO_FPS
    assert BASELINE_VIDEO_FPS <= 2.0
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    base = BaselineRecorder(storage, "2026-12-18", _cfg(), root=tmp_path)
    base.start_session(1000.0)
    # 10 秒内推 100 帧（10fps），底稿只应保留约 10 帧
    for i in range(100):
        base.push_video(make_jpeg(seed=i), 1000.0 + i * 0.1)
    assert len(base._video_frames) <= 12, f"sampled frames: {len(base._video_frames)}"
    base.close()



def test_baseline_video_sampled_at_low_fps(tmp_path):
    """底稿视频必须低帧率抽帧，避免 5 分钟全帧缓存导致手机 OOM。"""
    from recorder import BASELINE_VIDEO_FPS
    assert BASELINE_VIDEO_FPS <= 2.0
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    base = BaselineRecorder(storage, "2026-12-18", _cfg(), root=tmp_path)
    base.start_session(1000.0)
    # 10 秒内推 100 帧（10fps），底稿只应保留约 10 帧
    for i in range(100):
        base.push_video(make_jpeg(seed=i), 1000.0 + i * 0.1)
    assert len(base._video_frames) <= 12, f"sampled frames: {len(base._video_frames)}"
    base.close()



def test_report_page_exposes_baseline_playback():
    """报告页必须能直接回放底稿，否则零事件的整夜数据用户拿不到。"""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    main_text = (root / "main.py").read_text(encoding="utf-8")
    report_kv = (root / "ui" / "report.kv").read_text(encoding="utf-8")
    assert "def play_baseline" in main_text
    assert "baseline_clips" in main_text
    assert "底稿音频" in report_kv and "底稿视频" in report_kv
    assert "play_baseline('audio'" in report_kv
    assert "play_baseline('video'" in report_kv


def test_report_page_exposes_baseline_playback():
    """报告页必须能直接回放底稿，否则零事件的整夜数据用户拿不到。"""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    main_text = (root / "main.py").read_text(encoding="utf-8")
    report_kv = (root / "ui" / "report.kv").read_text(encoding="utf-8")
    assert "def play_baseline" in main_text
    assert "baseline_clips" in main_text
    assert "底稿音频" in report_kv and "底稿视频" in report_kv
    assert "play_baseline('audio'" in report_kv
    assert "play_baseline('video'" in report_kv
