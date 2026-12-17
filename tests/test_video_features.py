"""视频片段、方向校正、独立采集源与删除功能的 PC 侧测试。"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import camera_bridge as cb
import event_engine
from storage_manager import DEFAULT_CONFIG, StorageManager, sanitize_config
from video_clips import jpeg_size, write_mjpeg_avi

ROOT = Path(__file__).resolve().parents[1]


def _jpeg_frames(count=6, w=48, h=64):
    import cv2
    out = []
    for i in range(count):
        im = np.full((h, w, 3), (30 + i * 6, 80, 140), np.uint8)
        out.append(cv2.imencode(".jpg", im)[1].tobytes())
    return out


def test_mjpeg_avi_format_and_ffprobe(tmp_path):
    frames = _jpeg_frames()
    assert jpeg_size(frames[0]) == (48, 64)
    out = tmp_path / "clip.avi"
    info = write_mjpeg_avi(out, frames, fps=7.0)
    assert info["frames"] == 6 and info["width"] == 48 and info["height"] == 64
    data = out.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"AVI "
    assert b"MJPG" in data and b"idx1" in data
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries",
             "stream=codec_name,width,height,nb_frames", "-of", "csv=p=0", str(out)],
            capture_output=True, text=True, timeout=20,
        )
        assert "mjpeg" in res.stdout and "48" in res.stdout and "64" in res.stdout
    with pytest.raises(ValueError):
        write_mjpeg_avi(tmp_path / "empty.avi", [])


@pytest.mark.parametrize("deg,expected", [(0, (64, 48)), (90, (48, 64)),
                                            (180, (64, 48)), (270, (48, 64))])
def test_rotate_bgr_all_angles(deg, expected):
    frame = np.arange(64 * 48 * 3, dtype=np.uint8).reshape((64, 48, 3))
    out = cb.rotate_bgr(frame, deg)
    assert out.shape[:2] == expected
    assert np.array_equal(cb.rotate_bgr(cb.rotate_bgr(frame, deg), (360 - deg) % 360), frame)


def test_new_config_keys_and_ui_contract():
    for key in ("enable_audio", "enable_video", "save_video_clips"):
        assert key in DEFAULT_CONFIG and DEFAULT_CONFIG[key] is True
    cfg = sanitize_config({"enable_audio": "false", "save_video_clips": 0})
    assert cfg["enable_audio"] is False and cfg["save_video_clips"] is False
    assert cfg["enable_video"] is True
    settings_kv = (ROOT / "ui/settings.kv").read_text(encoding="utf-8")
    for needle in ("'enable_audio'", "'enable_video'", "'save_video_clips'",
                   "app.pref_enable_audio", "app.pref_save_video"):
        assert needle in settings_kv
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "self.audio_enabled" in main_text and "_activate_session_now" in main_text
    assert "warmup_camera_bridge" in main_text


def test_frame_diff_ignores_global_brightness_jump():
    """自动曝光/低光增强的整帧亮度跳变不应被判成体动。"""
    from pipeline_motion import FrameDiffEstimator

    est = FrameDiffEstimator(16, 12)
    base = np.full((48, 64, 3), 60, np.uint8)
    scores = [est.measure(f, float(i))[0]
              for i, f in enumerate((base, base + 10, base + 30, base + 5))]
    assert max(scores) < 5.0
    moved = base.copy()
    moved[10:30, 10:30] = 220
    assert est.measure(moved, 4.0)[0] > 8.0


def test_camera_rotation_ignores_kivy_display_rotation():
    java = (ROOT / "ci/recipes/camerabridge/java/org/sleepwatcher/CameraBridge.java").read_text(encoding="utf-8")
    assert "computeRotation" in java and "(sensorDeg + 360) % 360" in java
    assert "getDefaultDisplay()" not in java  # Kivy/SDL 会虚报 landscape


def test_core_permissions_follow_enabled_sources():
    import foreground_service as fg

    audio_only = fg.core_permissions({"enable_audio": True, "enable_video": False})
    video_only = fg.core_permissions({"enable_audio": False, "enable_video": True})
    assert len(audio_only) == 1 and len(video_only) == 1
    assert audio_only[0] != video_only[0]
    assert len(fg.core_permissions({"enable_audio": False, "enable_video": False})) == 1
    assert fg.required_permissions()[:2] == fg.core_permissions()


def test_normalize_event_keeps_video_media_path():
    ev = event_engine.normalize_event({
        "id": "e1", "type": "snore", "start_ts": 1.0, "end_ts": 2.0,
        "media_path": "clips/a.wav", "video_media_path": "clips/b.avi",
    })
    assert ev["media_path"] == "clips/a.wav"
    assert ev["video_media_path"] == "clips/b.avi"


def _make_storage(tmp_path):
    return StorageManager(tmp_path, clock=lambda: 1000.0, export_root=tmp_path / "exports")


def test_delete_events_removes_media_and_index(tmp_path):
    s = _make_storage(tmp_path)
    s.start_session("event", started_at=1000.0, date_str="2026-12-17")
    for i, eid in enumerate(("e1", "e2")):
        s.upsert_event("2026-12-17", {"id": eid, "type": "snore",
                                      "start_ts": 1000.0 + i, "end_ts": 1001.0 + i,
                                      "confidence": 0.9})
        rel, abs_path = s.reserve_clip_path("2026-12-17", ext="wav")
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(b"RIFF" + b"0" * 100)
        s.attach_clip("2026-12-17", eid, {"path": rel, "size_bytes": 104}, field="media_path")
        rel_v, abs_v = s.reserve_clip_path("2026-12-17", ext="avi")
        abs_v.write_bytes(b"RIFF" + b"0" * 100)
        s.attach_clip("2026-12-17", eid, {"path": rel_v, "size_bytes": 104},
                      field="video_media_path")
    s.finish_session("2026-12-17", ended_at=1100.0)
    day = s.load_day("2026-12-17")
    assert len(day["events"]) == 2 and len(day["clips"]) == 4
    plan = s.build_playback_plan(day, media_field="video_media_path")
    assert plan["available"] and plan["media_path"].endswith(".avi")
    assert s.delete_events("2026-12-17", ["e1"]) == {"events": 1, "media": 2}
    day2 = s.load_day("2026-12-17")
    assert len(day2["events"]) == 1 and len(day2["clips"]) == 2
    assert all(not (tmp_path / "data" / "2026-12-17" / c["path"]).exists()
               for c in day["clips"] if c.get("event_id") == "e1")
    assert s.delete_events("2026-12-17", []) == {"events": 0, "media": 0}


def test_delete_rejected_while_session_active(tmp_path):
    s = _make_storage(tmp_path)
    s.start_session("event", started_at=1000.0, date_str="2026-12-17")
    with pytest.raises(Exception, match="监测进行中"):
        s.delete_events("2026-12-17", ["whatever"])


def test_recorder_emits_avi_and_reports_video_field(tmp_path):
    from recorder import Recorder

    s = _make_storage(tmp_path)
    s.start_session("event", started_at=1000.0, date_str="2026-12-17")
    ev = {"id": "e1", "type": "snore", "start_ts": 1000.0, "end_ts": 1002.0, "confidence": 0.9}
    s.upsert_event("2026-12-17", ev)
    ready, errors = [], []
    rec = Recorder("event", s, "2026-12-17",
                   {"save_media": True, "save_video_clips": True, "pre_buffer_seconds": 1},
                   root=tmp_path, assets_dir=tmp_path / "assets",
                   on_clip_ready=lambda clip, _u: ready.append(clip),
                   on_error=errors.append, clock=lambda: 1000.0, fps=7.0)
    rec.start_session(1000.0)
    frames = _jpeg_frames(70)
    ts = 1000.0
    for i in range(8):
        rec.push_video(frames[i], ts); ts += 0.14
    rec.trigger_event(ev, True)
    for i in range(8, len(frames)):
        rec.push_video(frames[i], ts); ts += 0.14
        if len(ready) >= 2:
            break
    rec.stop_session(1000.0)
    s.finish_session("2026-12-17", ended_at=1000.0)
    avi = [c for c in ready if c["path"].endswith(".avi")]
    assert len(avi) == 1, f"未生成 AVI 片段: ready={ready}, errors={errors}"
    day = s.load_day("2026-12-17")
    assert day["events"][0]["video_media_path"] == avi[0]["path"]
    plan = s.build_playback_plan(day, media_field="video_media_path")
    assert plan["available"] and plan["media_kind"] == "video"
    assert s.export_media("2026-12-17", ["e1"]), "视频片段也应能导出"


def test_report_delete_ui_contract():
    report_kv = (ROOT / "ui/report.kv").read_text(encoding="utf-8")
    assert "'删除选中'" in report_kv and "app.delete_selected_events()" in report_kv
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "def delete_selected_events" in main_text
    assert "report_delete_enabled" in main_text
    assert "video_media_path" in main_text and "media_field" in main_text
    assert 'media_field="video_media_path"' in main_text
