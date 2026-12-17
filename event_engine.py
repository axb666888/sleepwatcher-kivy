"""事件引擎：去抖动、同类事件合并、统一事件结构。

数据流位置：pipeline_* -> EventEngine -> recorder / storage -> UI。
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Callable, Iterable, Optional

EVENT_TYPES = ("snore", "sleep_talk", "turn")
EVENT_META = {
    "snore": {"label": "打鼾", "color": (0.94, 0.32, 0.27, 1.0)},
    "sleep_talk": {"label": "梦话", "color": (0.29, 0.62, 0.98, 1.0)},
    "turn": {"label": "翻身", "color": (0.29, 0.82, 0.55, 1.0)},
}


def event_label(event_type: str) -> str:
    return EVENT_META.get(event_type, {}).get("label", event_type)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalize_event(raw: dict) -> Optional[dict]:
    """把磁盘或外部的数据整理成合法事件，非法则返回 None。"""
    if not isinstance(raw, dict):
        return None
    etype = raw.get("type")
    if etype not in EVENT_TYPES:
        return None
    start = raw.get("start_ts")
    end = raw.get("end_ts", start)
    if not (_is_number(start) and _is_number(end)):
        return None
    start, end = float(start), float(end)
    if end < start:
        start, end = end, start
    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0
    transcript = raw.get("transcript") or ""
    if not isinstance(transcript, str):
        transcript = str(transcript)
    media_path = raw.get("media_path")
    if media_path is not None:
        media_path = str(media_path)
    video_media_path = raw.get("video_media_path")
    if video_media_path is not None:
        video_media_path = str(video_media_path)
    clip_start = raw.get("clip_start_ts")
    clip_end = raw.get("clip_end_ts")
    try:
        clip_start = float(clip_start) if clip_start is not None else None
        clip_end = float(clip_end) if clip_end is not None else None
    except (TypeError, ValueError):
        clip_start = clip_end = None
    event_id = raw.get("id") or f"evt_{int(start * 1000)}_{uuid.uuid4().hex[:6]}"
    return {
        "id": str(event_id),
        "type": etype,
        "start_ts": start,
        "end_ts": end,
        "confidence": max(0.0, min(1.0, confidence)),
        "media_path": media_path,
        "video_media_path": video_media_path,
        "transcript": transcript,
        "clip_start_ts": clip_start,
        "clip_end_ts": clip_end,
    }


@dataclass
class Event:
    id: str
    type: str
    start_ts: float
    end_ts: float
    confidence: float = 0.0
    media_path: Optional[str] = None
    transcript: str = ""
    clip_start_ts: Optional[float] = None
    clip_end_ts: Optional[float] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end_ts - self.start_ts)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["duration"] = round(self.duration, 3)
        data["label"] = event_label(self.type)
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> Optional["Event"]:
        clean = normalize_event(raw)
        return cls(**clean) if clean else None


class EventEngine:
    """线程安全的事件合并器。

    合并规则：仅合并相同类型的事件；若新事件与已有事件时间重叠，或间隔
    <= min_event_gap_seconds，则视为同一次事件并扩展起止时间。不同类型的
    事件（例如同时打鼾 + 翻身）保持独立。
    """

    def __init__(
        self,
        min_event_gap_seconds: float = 2.0,
        clock: Callable[[], float] = time.time,
        id_factory: Optional[Callable[[], str]] = None,
    ):
        self._lock = threading.RLock()
        self.min_event_gap_seconds = max(0.0, float(min_event_gap_seconds))
        self._clock = clock
        self._id_factory = id_factory or (lambda: uuid.uuid4().hex[:10])
        self._events: list[Event] = []
        self._order: list[str] = []

    # ------------------------------------------------------------------ 写入
    def ingest(
        self,
        event_type: str,
        start_ts: float,
        end_ts: Optional[float] = None,
        confidence: float = 0.0,
        transcript: Optional[str] = None,
        media_path: Optional[str] = None,
        clip_start_ts: Optional[float] = None,
        clip_end_ts: Optional[float] = None,
    ) -> tuple[dict, bool]:
        """写入一次检测结果，返回 (事件字典副本, 是否新建)。"""
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported event type: {event_type}")
        if not _is_number(start_ts):
            raise ValueError("start_ts must be a finite number")
        if end_ts is None:
            end_ts = self._clock()
        if not _is_number(end_ts):
            raise ValueError("end_ts must be a finite number")
        start_ts, end_ts = float(start_ts), float(end_ts)
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        try:
            conf = float(confidence)
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf if math.isfinite(conf) else 0.0))
        text = (transcript or "").strip() if isinstance(transcript, str) else ""

        with self._lock:
            gap = self.min_event_gap_seconds
            # 找到所有可合并的同类事件（新事件可能把两个原本分开的事件桥接起来）
            candidates = [
                ev
                for ev in self._events
                if ev.type == event_type
                and ev.start_ts <= end_ts + gap
                and start_ts <= ev.end_ts + gap
            ]
            if not candidates:
                event_id = f"evt_{int(start_ts * 1000)}_{self._id_factory()}"
                ev = Event(
                    id=event_id,
                    type=event_type,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    confidence=conf,
                    media_path=media_path,
                    transcript=text,
                    clip_start_ts=clip_start_ts,
                    clip_end_ts=clip_end_ts,
                )
                self._events.append(ev)
                self._order.append(ev.id)
                return ev.to_dict(), True

            # 以最早的事件为主事件，吸收其余候选
            candidates.sort(key=lambda e: e.start_ts)
            target = candidates[0]
            old_texts = [(e.transcript, e.end_ts) for e in candidates if e.transcript]
            latest_old_end = max(e.end_ts for e in candidates)
            merged_start = min(target.start_ts, start_ts, *(e.start_ts for e in candidates))
            merged_end = max(target.end_ts, end_ts, *(e.end_ts for e in candidates))
            target.start_ts = merged_start
            target.end_ts = merged_end
            target.confidence = max(target.confidence, conf, *(e.confidence for e in candidates))
            # 最新结束时间对应的非空转写覆盖旧文本；空文本不会抹掉已有梦话内容
            non_empty = list(old_texts)
            if text:
                non_empty.append((text, end_ts))
            if non_empty:
                if text and end_ts >= latest_old_end:
                    target.transcript = text
                else:
                    target.transcript = max(non_empty, key=lambda p: (len(p[0]), p[1]))[0]
            if media_path and not target.media_path:
                target.media_path = media_path
            if clip_start_ts is not None and target.clip_start_ts is None:
                target.clip_start_ts = clip_start_ts
            if clip_end_ts is not None:
                target.clip_end_ts = clip_end_ts
            for e in candidates[1:]:
                if e.media_path and not target.media_path:
                    target.media_path = e.media_path
                    target.clip_start_ts = e.clip_start_ts
                    target.clip_end_ts = e.clip_end_ts
                self._remove_locked(e.id)
            return target.to_dict(), False

    def attach_media(
        self,
        event_id: str,
        media_path: str,
        clip_start_ts: Optional[float] = None,
        clip_end_ts: Optional[float] = None,
    ) -> Optional[dict]:
        with self._lock:
            ev = self._get_locked(event_id)
            if ev is None:
                return None
            ev.media_path = media_path
            if clip_start_ts is not None:
                ev.clip_start_ts = float(clip_start_ts)
            if clip_end_ts is not None:
                ev.clip_end_ts = float(clip_end_ts)
            return ev.to_dict()

    def load_events(self, events: Iterable[dict]) -> None:
        """用于恢复/测试：重置并载入已有事件（不做重组）。"""
        with self._lock:
            self._events.clear()
            self._order.clear()
            for raw in events or []:
                ev = Event.from_dict(raw)
                if ev is None:
                    continue
                if self._get_locked(ev.id) is not None:
                    ev.id = f"{ev.id}_{self._id_factory()}"
                self._events.append(ev)
                self._order.append(ev.id)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._order.clear()

    # ------------------------------------------------------------------ 读取
    def snapshot(self, event_type: Optional[str] = None) -> list[dict]:
        with self._lock:
            events = self._events
            if event_type is not None:
                events = [e for e in events if e.type == event_type]
            return [e.to_dict() for e in sorted(events, key=lambda e: (e.start_ts, e.id))]

    def counts(self) -> dict:
        with self._lock:
            counts = {t: 0 for t in EVENT_TYPES}
            total = {t: 0.0 for t in EVENT_TYPES}
            for ev in self._events:
                counts[ev.type] += 1
                total[ev.type] += ev.duration
        return {"counts": counts, "durations": total, "total": len(self._events)}

    def stats(self) -> dict:
        """当次会话的统计（供主页顶部状态栏使用）。"""
        c = self.counts()
        return {
            "snore_count": c["counts"]["snore"],
            "sleep_talk_count": c["counts"]["sleep_talk"],
            "turn_count": c["counts"]["turn"],
            "snore_duration": c["durations"]["snore"],
        }

    def _get_locked(self, event_id: str) -> Optional[Event]:
        for ev in self._events:
            if ev.id == event_id:
                return ev
        return None

    def _remove_locked(self, event_id: str) -> None:
        self._events = [e for e in self._events if e.id != event_id]
        self._order = [eid for eid in self._order if eid != event_id]
