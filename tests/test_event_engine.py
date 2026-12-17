import pytest

from event_engine import EventEngine, normalize_event


def test_merge_same_type_overlap_and_gap():
    engine = EventEngine(min_event_gap_seconds=2.0, id_factory=iter(["a", "b", "c"]).__next__)
    ev1, new1 = engine.ingest("snore", 100.0, 101.0, 0.7)
    assert new1 and ev1["type"] == "snore" and ev1["end_ts"] == 101.0
    ev2, new2 = engine.ingest("snore", 102.5, 104.0, 0.9)  # 间隔 1.5s <= 2s
    assert not new2 and ev2["id"] == ev1["id"]
    assert ev2["start_ts"] == 100.0 and ev2["end_ts"] == 104.0
    assert ev2["confidence"] == 0.9
    assert len(engine.snapshot()) == 1


def test_no_merge_beyond_gap_or_different_type():
    engine = EventEngine(min_event_gap_seconds=2.0)
    a, _ = engine.ingest("snore", 100.0, 101.0, 0.8)
    b, created = engine.ingest("snore", 103.5, 105.0, 0.8)  # 间隔 2.5s
    assert created and b["id"] != a["id"]
    turn, created = engine.ingest("turn", 100.2, 100.6, 0.75)  # 同时段但类型不同
    assert created
    snaps = engine.snapshot()
    assert len(snaps) == 3
    assert {e["type"] for e in snaps} == {"snore", "turn"}


def test_new_event_bridges_two_existing_same_type_events():
    engine = EventEngine(min_event_gap_seconds=2.0)
    engine.ingest("turn", 100.0, 101.0, 0.6)
    engine.ingest("turn", 105.0, 106.0, 0.7)
    assert len(engine.snapshot()) == 2
    merged, created = engine.ingest("turn", 102.5, 103.2, 0.9)
    assert not created
    snaps = engine.snapshot()
    assert len(snaps) == 1
    assert snaps[0]["start_ts"] == 100.0 and snaps[0]["end_ts"] == 106.0
    assert snaps[0]["confidence"] == 0.9


def test_transcript_updates_prefer_latest_non_empty():
    engine = EventEngine(min_event_gap_seconds=2.0)
    first, _ = engine.ingest("sleep_talk", 200.0, 201.0, 0.8, transcript="不要")
    assert first["transcript"] == "不要"
    upd, created = engine.ingest("sleep_talk", 201.0, 202.0, 0.85, transcript="不要走")
    assert not created and upd["transcript"] == "不要走" and upd["end_ts"] == 202.0
    # 空文本不会抹掉已有转写
    upd, _ = engine.ingest("sleep_talk", 202.0, 203.0, 0.8, transcript="")
    assert upd["transcript"] == "不要走" and upd["end_ts"] == 203.0
    # 更晚结束的修正文本覆盖
    upd, _ = engine.ingest("sleep_talk", 203.0, 204.5, 0.8, transcript="别走")
    assert upd["transcript"] == "别走" and upd["end_ts"] == 204.5
    assert len(engine.snapshot()) == 1


def test_attach_media_and_stats():
    engine = EventEngine(min_event_gap_seconds=2.0)
    ev, _ = engine.ingest("snore", 10.0, 12.0, 0.9)
    updated = engine.attach_media(ev["id"], "clips/clip_0001_snore.webm", 10.0, 17.0)
    assert updated["media_path"] == "clips/clip_0001_snore.webm"
    assert updated["clip_end_ts"] == 17.0
    assert engine.attach_media("missing", "x") is None
    engine.ingest("turn", 20.0, 20.5, 0.7)
    stats = engine.stats()
    assert stats["snore_count"] == 1 and stats["turn_count"] == 1 and stats["sleep_talk_count"] == 0
    assert stats["snore_duration"] == pytest.approx(2.0)


def test_invalid_inputs():
    engine = EventEngine()
    with pytest.raises(ValueError):
        engine.ingest("unknown", 1.0, 2.0)
    with pytest.raises(ValueError):
        engine.ingest("snore", float("nan"), 2.0)
    assert normalize_event({"type": "bad", "start_ts": 1}) is None
    assert normalize_event({"type": "snore", "start_ts": 5.0, "end_ts": 3.0})["start_ts"] == 3.0
    swapped = normalize_event({"type": "snore", "start_ts": 5.0, "end_ts": 3.0})
    assert swapped["start_ts"] == 3.0 and swapped["end_ts"] == 5.0
    assert normalize_event({"type": "turn", "start_ts": 1.0, "confidence": "oops"})["confidence"] == 0.0


def test_center_based_event_receives_delayed_transcript():
    engine = EventEngine(min_event_gap_seconds=2.0)
    # 模拟语音先被延迟转写后才到达，但实际发生时间早于已存在的后续事件
    later, _ = engine.ingest("sleep_talk", 102.0, 103.0, 0.8, transcript="第二句")
    earlier, created = engine.ingest("sleep_talk", 100.0, 101.2, 0.7, transcript="第一句")
    assert not created
    snaps = engine.snapshot()
    assert len(snaps) == 1 and snaps[0]["start_ts"] == 100.0 and snaps[0]["end_ts"] == 103.0
    assert snaps[0]["transcript"] == "第二句"
