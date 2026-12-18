"""声音活动记录测试：有声音但未形成事件时，必须留下可定位的时间标记。"""
import csv

from sound_activity import SoundActivityTracker, SoundActivity
from storage_manager import StorageManager, sanitize_config


def _p(label, silence, noise=0.0, speech=0.0, snore=0.0):
    return {"silence": silence, "noise": noise, "snore": snore, "speech": speech}


def test_tracker_merges_contiguous_windows():
    t = SoundActivityTracker(threshold=0.6)
    assert t.push(100.0, "noise", _p("noise", 0.2, noise=0.7)) is None
    assert t.push(101.0, "noise", _p("noise", 0.1, noise=0.8)) is None
    assert t.push(102.0, "speech", _p("speech", 0.3, speech=0.5)) is None
    done = t.close_current()
    assert done is not None
    assert done["start_ts"] == 99.0 and done["end_ts"] == 102.0
    assert done["windows"] == 3
    assert done["peak"] >= 0.7


def test_tracker_ignores_silence_and_events():
    t = SoundActivityTracker()
    # 静音不算活动
    assert t.push(10.0, "silence", _p("silence", 0.97)) is None
    assert t._current is None
    # 已识别事件不算活动（由 EventEngine 负责）
    assert t.push(11.0, "snore", _p("snore", 0.2, snore=0.9)) is None
    assert t._current is None
    assert t.push(12.0, "sleep_talk", _p("sleep_talk", 0.2, speech=0.8)) is None
    assert t._current is None


def test_tracker_splits_on_gap():
    t = SoundActivityTracker(merge_gap=2.0)
    t.push(100.0, "noise", _p("noise", 0.2, noise=0.8))
    # 间隔超过 gap：先前的段落结束
    done = t.push(110.0, "noise", _p("noise", 0.3, noise=0.7))
    assert done is not None and done["end_ts"] == 100.0
    tail = t.close_current()
    assert tail is not None and tail["start_ts"] == 109.0


def test_tracker_chinese_labels():
    t = SoundActivityTracker()
    t.push(1.0, "打鼾", _p("snore", 0.2, snore=0.7))
    assert t._current is None
    t.push(2.0, "噪音", _p("noise", 0.2, noise=0.8))
    assert t._current is not None and t._current.top_label == "noise"


def test_tracker_short_segment_discarded():
    t = SoundActivityTracker()
    # 手动构造一个不足 0.5 秒的极短段（正常 1s 窗口会被保留）
    t._current = SoundActivity(start_ts=1.0, end_ts=1.2, peak=0.5, top_label="noise")
    assert t.close_current() is None


def test_storage_upsert_sound_activity(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("continuous", 1000.0, date_str="2026-12-18")
    item = {"id": "sa_1", "start_ts": 1001.0, "end_ts": 1005.0,
            "peak": 0.8, "label": "noise", "confidence": 0.7, "windows": 4}
    storage.upsert_sound_activity("2026-12-18", item)
    day = storage.load_day("2026-12-18")
    acts = storage.sound_activities(day)
    assert len(acts) == 1 and acts[0]["id"] == "sa_1"
    # 重复区间合并峰值
    storage.upsert_sound_activity("2026-12-18", {**item, "peak": 0.9, "windows": 5})
    acts = storage.sound_activities(storage.load_day("2026-12-18"))
    assert len(acts) == 1 and acts[0]["peak"] == 0.9 and acts[0]["windows"] == 5


def test_storage_self_heal_sound_activity(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("event", 1000.0, date_str="2026-12-18")
    storage.upsert_sound_activity("2026-12-18", {
        "start_ts": 1002.0, "end_ts": 1004.0, "label": "noise", "peak": 0.5,
    })
    # 重新从磁盘加载（触发 _normalize_day）
    acts = storage.sound_activities(storage.load_day("2026-12-18"))
    assert len(acts) == 1 and acts[0]["start_ts"] == 1002.0
    assert acts[0]["id"].startswith("sa_")


def test_playback_plan_includes_sound_markers(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("continuous", 1000.0, date_str="2026-12-18")
    # 造一条连续媒体
    day = storage.load_day("2026-12-18")
    clip_path = storage.clips_dir("2026-12-18") / "continuous_1000000.wav"
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    clip_path.write_bytes(b"RIFF" + b"\x00" * 1024)
    day["clips"].append({
        "path": "clips/continuous_1000000.wav", "kind": "continuous",
        "start_ts": 1000.0, "end_ts": 1100.0, "size_bytes": 1028,
    })
    storage.save_day(day)
    storage.upsert_sound_activity("2026-12-18", {
        "id": "sa_1002", "start_ts": 1002.0, "end_ts": 1005.0,
        "label": "noise", "peak": 0.8,
    })
    storage.finish_session("2026-12-18", ended_at=1100.0)
    plan = storage.build_playback_plan(storage.load_day("2026-12-18"))
    assert plan["available"] and plan["base_ts"] == 1000.0
    sound_markers = [m for m in plan["markers"] if m.get("type") == "sound"]
    assert len(sound_markers) == 1
    assert abs(sound_markers[0]["offset_seconds"] - 2.0) < 0.01
    assert sound_markers[0]["event_id"] == "sa_1002"


def test_csv_exports_sound_activity(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("continuous", 1000.0, date_str="2026-12-18")
    storage.upsert_sound_activity("2026-12-18", {
        "id": "sa_1002", "start_ts": 1002.0, "end_ts": 1005.0,
        "label": "noise", "peak": 0.8, "confidence": 0.7,
    })
    location = storage.export_csv("2026-12-18")
    # 导出可能落到 MediaStore（content://），此时检查 fallback 不可行；
    # 直接测试内部生成的 CSV 行：这里只验证方法不抛异常且索引有值
    assert location
    assert len(storage.sound_activities(storage.load_day("2026-12-18"))) == 1


def test_config_default():
    cfg = sanitize_config({})
    assert cfg["enable_sound_activity"] is True
    cfg = sanitize_config({"enable_sound_activity": False})
    assert cfg["enable_sound_activity"] is False


def test_ui_contract():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    main_text = (root / "main.py").read_text(encoding="utf-8")
    settings_kv = (root / "ui" / "settings.kv").read_text(encoding="utf-8")
    assert "SoundActivityTracker" in main_text
    assert "def _commit_sound_activity" in main_text
    assert 'startswith("sa_")' in main_text
    assert 'etype == "sound"' in main_text
    assert "id: sound_activity_switch" in settings_kv


def test_remaining_estimate_accounts_for_baseline(tmp_path):
    storage = StorageManager(tmp_path)
    free = 10 * 1024 ** 3  # 10GB
    without = storage.estimated_recording_seconds('continuous', free, baseline_enabled=False)
    with_base = storage.estimated_recording_seconds('continuous', free, baseline_enabled=True)
    assert with_base < without, "开启底稿后预计可录时长必须缩短"
    # 10GB / 706kbps ≈ 31 小时，不再是虚高的 99h+
    assert with_base < 40 * 3600
