import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

from storage_manager import (
    ConfigStore, StorageError, StorageManager,
    format_duration, human_bytes, load_config, sanitize_config,
)


def _evt(eid, etype, start, end, conf=0.8, transcript="", media=None):
    return {
        "id": eid, "type": etype, "start_ts": start, "end_ts": end,
        "confidence": conf, "transcript": transcript, "media_path": media,
    }


def _write_clip(storage, date, rel, content=b"0123456789" * 50):
    path = storage.resolve_media(date, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


# --------------------------------------------------------------------------- 配置
def test_load_config_defaults_from_yaml():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    assert cfg["audio_conf_threshold"] == 0.6
    assert cfg["motion_threshold"] == 12.0
    assert cfg["pre_buffer_seconds"] == 3
    assert cfg["min_event_gap_seconds"] == 2
    assert cfg["auto_clean_days"] == 14
    assert cfg["enable_speech_transcribe"] is True
    assert cfg["save_media"] is True
    assert cfg["default_record_mode"] == "event"


def test_config_store_persists_and_sanitizes(tmp_path):
    store = ConfigStore(tmp_path / "missing.yaml", tmp_path)
    assert store.get("pre_buffer_seconds") == 3
    store.update({"audio_conf_threshold": 5, "motion_threshold": -3, "pre_buffer_seconds": 99,
                  "default_record_mode": "weird", "save_media": "false"}, persist=True)
    cfg = store.config
    assert cfg["audio_conf_threshold"] == 0.99
    assert cfg["motion_threshold"] == 1.0
    assert cfg["pre_buffer_seconds"] == 5
    assert cfg["default_record_mode"] == "event"
    assert cfg["save_media"] is False
    # reload from preferences.json
    again = ConfigStore(tmp_path / "missing.yaml", tmp_path)
    assert again.get("save_media") is False and again.get("pre_buffer_seconds") == 5
    # invalid auto clean value reverts to default
    assert sanitize_config({"auto_clean_days": 55}, base=again.defaults)["auto_clean_days"] == 14


def test_sanitize_config_bounds():
    cfg = sanitize_config({"audio_conf_threshold": "0.7", "motion_threshold": "15.5",
                           "pre_buffer_seconds": "1", "min_event_gap_seconds": "0.5",
                           "auto_clean_days": "7", "enable_speech_transcribe": "no",
                           "save_media": "yes", "default_record_mode": "continuous"})
    assert cfg["audio_conf_threshold"] == 0.7
    assert cfg["motion_threshold"] == 15.5
    assert cfg["pre_buffer_seconds"] == 1
    assert cfg["min_event_gap_seconds"] == 0.5
    assert cfg["auto_clean_days"] == 7
    assert cfg["enable_speech_transcribe"] is False
    assert cfg["save_media"] is True
    assert cfg["default_record_mode"] == "continuous"
    zero = sanitize_config({"auto_clean_days": 0})
    assert zero["auto_clean_days"] == 0


# --------------------------------------------------------------------------- 会话与事件
def test_session_event_roundtrip_and_summary(tmp_path):
    now = [datetime(2026, 12, 17, 22, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: now[0])
    day = storage.start_session("event", started_at=now[0])
    assert day["date"] == "2026-12-17" and day["record_mode"] == "event"
    assert storage.list_days()[0]["active"] is True
    storage.upsert_event("2026-12-17", _evt("e1", "snore", now[0] + 10, now[0] + 15, 0.91))
    storage.upsert_event("2026-12-17", _evt("e2", "snore", now[0] + 100, now[0] + 103, 0.8))
    storage.upsert_event("2026-12-17", _evt("e3", "turn", now[0] + 20, now[0] + 20.5, 0.7))
    storage.upsert_event("2026-12-17", _evt("e4", "sleep_talk", now[0] + 30, now[0] + 32, 0.88, "不要走"))
    now[0] += 3600
    storage.finish_session("2026-12-17", ended_at=now[0])
    loaded = storage.load_day("2026-12-17")
    assert [e["id"] for e in loaded["events"]] == ["e1", "e3", "e4", "e2"]
    assert loaded["session_ended_at"] == now[0]
    summary = storage.summarize_day(loaded, now=now[0] + 100)
    assert summary["duration"] == 3600
    assert summary["snore_count"] == 2
    assert summary["turn_count"] == 1
    assert summary["sleep_talk_count"] == 1
    assert summary["snore_duration"] == pytest.approx(8.0)
    assert summary["active"] is False


def test_reserve_clip_path_and_attach_clip(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("event", started_at=1000.0, date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", 1001.0, 1003.0))
    rel1, abs1 = storage.reserve_clip_path("2026-12-17", "clip", "snore")
    assert rel1 == "clips/clip_0001_snore.webm" and abs1.parent.is_dir()
    rel2, _ = storage.reserve_clip_path("2026-12-17", "clip", "turn")
    assert rel2 == "clips/clip_0002_turn.webm"
    abs1.write_bytes(b"x" * 100)
    updated = storage.attach_clip("2026-12-17", "e1", {
        "path": rel1, "kind": "clip", "start_ts": 1000.0, "end_ts": 1006.0, "size_bytes": 100,
    })
    assert updated["media_path"] == rel1 and updated["clip_start_ts"] == 1000.0
    day = storage.load_day("2026-12-17")
    assert day["next_clip_index"] == 3
    assert day["clips"][0]["event_id"] == "e1"
    # 再分配不会覆盖已有文件
    (_rel3, abs3) = storage.reserve_clip_path("2026-12-17", "clip", "snore")
    assert abs3.name == "clip_0003_snore.webm"


def test_reserve_continuous_path_unique(tmp_path):
    storage = StorageManager(tmp_path)
    storage.start_session("continuous", started_at=1000.0, date_str="2026-12-17")
    rel1, abs1 = storage.reserve_continuous_path("2026-12-17", 1000.0)
    assert rel1 == "clips/continuous_1000000.webm"
    abs1.write_bytes(b"a")
    rel2, _ = storage.reserve_continuous_path("2026-12-17", 1000.0)
    assert rel2 != rel1 and rel2.startswith("clips/continuous_1000000")


def test_corrupt_events_json_is_quarantined(tmp_path):
    storage = StorageManager(tmp_path)
    folder = storage.data_dir / "2026-12-16"
    folder.mkdir(parents=True)
    (folder / "events.json").write_text("{broken", encoding="utf-8")
    assert storage.load_day("2026-12-16") is None
    assert any(p.name.startswith("events.corrupt.") for p in folder.iterdir())


def test_resolve_media_rejects_traversal(tmp_path):
    storage = StorageManager(tmp_path)
    with pytest.raises(StorageError):
        storage.resolve_media("2026-12-17", "../secret.txt")
    with pytest.raises(StorageError):
        storage.resolve_media("2026-12-17", "/etc/passwd")
    with pytest.raises(StorageError):
        storage.resolve_media("2026-12-17", "")
    with pytest.raises(ValueError):
        storage.resolve_media("../../etc", "x")


# --------------------------------------------------------------------------- 清理 / 趋势 / 容量
def test_cleanup_old_days(tmp_path):
    clock = [datetime(2026, 12, 17, 10, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    for date_str in ("2026-11-30", "2026-12-05", "2026-12-09", "2026-12-10", "2026-12-16", "2026-12-17"):
        d = storage._day_dir(date_str)
        (d / "clips").mkdir(parents=True)
        (d / "events.json").write_text(json.dumps({"date": date_str, "events": []}), encoding="utf-8")
        (d / "clips" / "a.webm").write_bytes(b"x")
    removed = storage.cleanup_old_days(7, now=clock[0])  # 保留 12-10 及以后
    assert removed == ["2026-11-30", "2026-12-05", "2026-12-09"]
    assert storage.load_day("2026-12-10") is not None and storage.load_day("2026-12-17") is not None
    assert storage.cleanup_old_days(0) == []
    assert storage.cleanup_old_days(-1) == []


def test_weekly_trend_counts_and_zero_fill(tmp_path):
    clock = [datetime(2026, 12, 17, 12, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    storage.start_session("event", started_at=clock[0] - 100, date_str="2026-12-17")
    base = clock[0] - 80
    for i in range(3):
        storage.upsert_event("2026-12-17", _evt(f"n{i}", "snore", base + i * 5, base + i * 5 + 1))
    storage.upsert_event("2026-12-17", _evt("t0", "turn", base + 40, base + 41))
    d14 = storage._day_dir("2026-12-14")
    d14.mkdir(parents=True)
    day14 = {"schema_version": 1, "date": "2026-12-14", "record_mode": "event",
             "session_started_at": 100.0, "session_ended_at": 200.0, "updated_at": 200.0,
             "events": [_evt("a", "snore", 110, 111), _evt("b", "turn", 120, 121), _evt("c", "turn", 130, 131)]}
    (d14 / "events.json").write_text(json.dumps(day14), encoding="utf-8")
    trend = storage.weekly_trend("2026-12-17")
    assert trend["dates"][0] == "2026-12-11" and trend["dates"][-1] == "2026-12-17" and len(trend["dates"]) == 7
    assert trend["snore_counts"][3] == 1 and trend["turn_counts"][3] == 2  # 12-14
    assert trend["snore_counts"][-1] == 3 and trend["turn_counts"][-1] == 1
    assert trend["snore_counts"][0] == 0 and trend["turn_counts"][1] == 0


def test_list_days_only_valid_folders(tmp_path):
    clock = [datetime(2026, 12, 17, 12, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    storage.start_session("event", started_at=clock[0] - 50, date_str="2026-12-16")
    storage.finish_session("2026-12-16", ended_at=clock[0] - 10)
    storage.start_session("continuous", started_at=clock[0] - 5, date_str="2026-12-17")
    (storage.data_dir / "not-a-date").mkdir()
    days = storage.list_days()
    assert [d["date"] for d in days] == ["2026-12-17", "2026-12-16"]
    assert days[0]["active"] is True and days[1]["active"] is False


def test_storage_stats_and_estimates(tmp_path):
    storage = StorageManager(tmp_path, export_root=tmp_path / "exports")
    storage.start_session("event", started_at=1000.0, date_str="2026-12-17")
    stats = storage.stats()
    assert stats["reserve"] == 80 * 1024 * 1024
    assert stats["app_used"] > 0
    one_gb = 1024 ** 3 + 80 * 1024 * 1024
    ev = storage.estimated_recording_seconds("event", one_gb)
    co = storage.estimated_recording_seconds("continuous", one_gb)
    assert co > 0 and ev > co
    assert storage.estimated_recording_seconds("continuous", 1024) == 0.0
    assert human_bytes(1536) == "1.5 KB" and human_bytes(0) == "0 B"
    assert format_duration(65) == "01:05"


# --------------------------------------------------------------------------- 导出
def test_export_csv_and_media_event_mode(tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    export_root = tmp_path / "exports"
    storage = StorageManager(tmp_path / "root", clock=lambda: clock[0], export_root=export_root)
    storage.start_session("event", started_at=clock[0], date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", clock[0] + 1, clock[0] + 4, 0.92))
    storage.upsert_event("2026-12-17", _evt("e2", "sleep_talk", clock[0] + 10, clock[0] + 12, 0.8, "不要走, 危险\n快回来"))
    storage.upsert_event("2026-12-17", _evt("e3", "turn", clock[0] + 20, clock[0] + 20.5, 0.66))
    rel = "clips/clip_0001_snore.webm"
    _write_clip(storage, "2026-12-17", rel, b"webm-data" * 20)
    storage.attach_clip("2026-12-17", "e1", {"path": rel, "kind": "clip", "start_ts": clock[0], "end_ts": clock[0] + 6.0, "size_bytes": 180})
    storage.finish_session("2026-12-17", ended_at=clock[0] + 3600)

    csv_loc = storage.export_csv("2026-12-17")
    assert csv_loc.endswith("sleepwatcher_2026-12-17_events.csv")
    with open(csv_loc, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[0]["type"] == "snore" and rows[0]["label"] == "打鼾" and rows[0]["media_path"] == rel
    assert rows[1]["transcript"] == "不要走, 危险\n快回来"
    assert rows[2]["type"] == "turn" and rows[2]["duration_seconds"] == "0.500"
    assert float(rows[0]["start_ts"]) == clock[0] + 1

    results = storage.export_media("2026-12-17", ["e1"])
    assert len(results) == 1 and results[0]["ok"] is True
    exported = Path(results[0]["exported"])
    assert exported.is_file() and exported.read_bytes().startswith(b"webm-data")
    # 选中无媒体的 turn 事件 -> 不导出文件
    assert storage.export_media("2026-12-17", ["e3"]) == []
    # 缺失媒体路径的文件返回失败但不会抛出
    storage.update_event("2026-12-17", "e2", {"media_path": "clips/missing.webm"})
    res = storage.export_media("2026-12-17", ["e2"])
    assert len(res) == 1 and res[0]["ok"] is False
    # 全部事件（event_ids=None）只导出已有媒体
    res_all = storage.export_media("2026-12-17", None)
    assert any(r["ok"] for r in res_all) and any(not r["ok"] for r in res_all)


def test_export_media_continuous_mode_exports_single_long_file(tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    export_root = tmp_path / "exports"
    storage = StorageManager(tmp_path / "root", clock=lambda: clock[0], export_root=export_root)
    storage.start_session("continuous", started_at=clock[0], date_str="2026-12-17")
    storage.upsert_event("2026-12-17", _evt("e1", "snore", clock[0] + 5, clock[0] + 8))
    storage.upsert_event("2026-12-17", _evt("e2", "turn", clock[0] + 20, clock[0] + 21))
    rel = "clips/continuous_1000.webm"
    _write_clip(storage, "2026-12-17", rel, b"long-video" * 50)
    clip = {"path": rel, "kind": "continuous", "start_ts": clock[0], "end_ts": clock[0] + 3600, "size_bytes": 450}
    storage.finish_session("2026-12-17", ended_at=clock[0] + 3600, continuous_clip=clip)
    results = storage.export_media("2026-12-17", ["e1"])
    assert len(results) == 1 and results[0]["ok"] and Path(results[0]["exported"]).is_file()
    results_sel2 = storage.export_media("2026-12-17", ["e2"])
    assert len(results_sel2) == 1 and results_sel2[0]["ok"]
    assert len(list(export_root.glob("*.webm"))) == 2  # 重名时自动加时间戳，不互相覆盖


# --------------------------------------------------------------------------- 回放计划
def test_playback_plan_event_mode(tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    storage.start_session("event", started_at=clock[0], date_str="2026-12-17")
    t0 = clock[0]
    storage.upsert_event("2026-12-17", _evt("e1", "snore", t0 + 10, t0 + 12))
    storage.upsert_event("2026-12-17", _evt("e2", "turn", t0 + 30, t0 + 30.5))
    rel1, abs1 = storage.reserve_clip_path("2026-12-17", "clip", "snore")
    abs1.write_bytes(b"v" * 512)
    storage.attach_clip("2026-12-17", "e1", {"path": rel1, "kind": "clip", "start_ts": t0 + 7, "end_ts": t0 + 17, "size_bytes": 512})
    rel2, abs2 = storage.reserve_clip_path("2026-12-17", "clip", "turn")
    abs2.write_bytes(b"v" * 512)
    storage.attach_clip("2026-12-17", "e2", {"path": rel2, "kind": "clip", "start_ts": t0 + 28, "end_ts": t0 + 34, "size_bytes": 512})
    # 正在录制时禁止回放
    day_active = storage.load_day("2026-12-17")
    active_plan = storage.build_playback_plan(day_active, "e1")
    assert active_plan["available"] is False and active_plan["reason"] == "session_active"
    storage.finish_session("2026-12-17", ended_at=t0 + 3600)
    day = storage.load_day("2026-12-17")
    plan = storage.build_playback_plan(day, "e2")
    assert plan["available"] is True and plan["media_path"] == rel2
    assert plan["base_ts"] == t0 + 28 and plan["duration"] == pytest.approx(6.0)
    assert plan["play_start_seconds"] == pytest.approx(2.0)
    assert [m["event_id"] for m in plan["markers"]] == ["e2"]
    assert plan["markers"][0]["offset_seconds"] == pytest.approx(2.0)
    assert plan["markers"][0]["fraction"] == pytest.approx(2.0 / 6.0)
    # 不指定焦点时默认选最早的有媒体事件
    plan_default = storage.build_playback_plan(day)
    assert plan_default["focus_event_id"] == "e1" and plan_default["media_path"] == rel1
    # 无媒体事件
    storage.upsert_event("2026-12-17", _evt("e3", "sleep_talk", t0 + 50, t0 + 51, transcript="梦话"))
    day = storage.load_day("2026-12-17")
    plan_no_media = storage.build_playback_plan(day, "e3")
    assert plan_no_media["available"] is False and plan_no_media["reason"] == "no_media"
    # 文件被删除 -> media_missing
    abs2.unlink()
    day = storage.load_day("2026-12-17")
    plan_missing = storage.build_playback_plan(day, "e2")
    assert plan_missing["available"] is False and plan_missing["reason"] == "media_missing"


def test_playback_plan_continuous_mode(tmp_path):
    clock = [datetime(2026, 12, 17, 23, 0, 0).timestamp()]
    storage = StorageManager(tmp_path, clock=lambda: clock[0])
    storage.start_session("continuous", started_at=clock[0], date_str="2026-12-17")
    t0 = clock[0]
    storage.upsert_event("2026-12-17", _evt("e1", "snore", t0 + 60, t0 + 65))
    storage.upsert_event("2026-12-17", _evt("e2", "sleep_talk", t0 + 600, t0 + 602, transcript="走开"))
    storage.upsert_event("2026-12-17", _evt("e3", "turn", t0 + 1800, t0 + 1801))
    rel = "clips/continuous_1000.webm"
    _write_clip(storage, "2026-12-17", rel, b"v" * 2048)
    storage.finish_session("2026-12-17", ended_at=t0 + 3600, continuous_clip={
        "path": rel, "kind": "continuous", "start_ts": t0 + 1.0, "end_ts": t0 + 3601.0, "size_bytes": 2048,
    })
    day = storage.load_day("2026-12-17")
    plan = storage.build_playback_plan(day, "e2")
    assert plan["available"] is True and plan["duration"] == pytest.approx(3600.0)
    assert plan["base_ts"] == pytest.approx(t0 + 1.0)
    assert plan["play_start_seconds"] == pytest.approx(599.0)
    assert len(plan["markers"]) == 3
    offsets = [m["offset_seconds"] for m in plan["markers"]]
    assert offsets == pytest.approx([59.0, 599.0, 1799.0])
    assert plan["markers"][1]["fraction"] == pytest.approx(599.0 / 3600.0)
    assert plan["markers"][1]["label"] == "梦话"
    assert plan["markers"][1]["type"] == "sleep_talk"
    assert all(c["kind"] == "continuous" for c in day["clips"])
