"""声音活动记录：捕获「有声音但没被识别成事件」的时间窗口。

设计目标：
    波形能看到声音，但打鼾/梦话/翻身都是 0 时，用户仍需要知道"什么时候有异常声音"。
    本模块把每秒的分类结果聚合成「声音活动」区间，落盘到 day.json 的 sound_activity 数组，
    报告页据此在时间轴上打标记，点击可跳到底稿对应时间回放。

判定口径：
    - silence 概率低（说明不是静音）且 top 不是任何已识别事件类型；
    - 或 label 是 noise / speech 但置信度未达到事件阈值（没记成梦话事件）。
    连续窗口自动合并，避免每秒一条刷屏；间隔超过 gap 秒才切新段。
    声音活动不代表医学事件，仅作为「这里值得回听」的导航标记。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# 被视为「已识别事件」的标签，这些由 EventEngine 负责，不重复记成声音活动
EVENT_LABELS = frozenset({"snore", "sleep_talk", "turn"})
# 连续窗口允许的最大间隔（秒）：间隔内视为同一次声音活动
DEFAULT_MERGE_GAP = 3.0
# 单段最长（秒）：避免持续噪声刷成一条超长标记
DEFAULT_MAX_SPAN = 120.0


@dataclass
class SoundActivity:
    start_ts: float
    end_ts: float
    peak: float = 0.0
    top_label: str = "noise"
    confidence: float = 0.0
    windows: int = 0

    def to_dict(self) -> dict:
        return {
            "id": f"sa_{int(self.start_ts * 1000)}",
            "start_ts": round(float(self.start_ts), 3),
            "end_ts": round(float(self.end_ts), 3),
            "peak": round(float(self.peak), 3),
            "label": self.top_label,
            "confidence": round(float(self.confidence), 3),
            "windows": int(self.windows),
        }


class SoundActivityTracker:
    """把逐秒分类结果合并成声音活动区间。纯内存，不依赖 Kivy / Android。"""

    def __init__(self, threshold: float = 0.6, merge_gap: float = DEFAULT_MERGE_GAP,
                 max_span: float = DEFAULT_MAX_SPAN):
        self.threshold = max(0.05, min(0.99, float(threshold)))
        self.merge_gap = max(0.0, float(merge_gap))
        self.max_span = max(1.0, float(max_span))
        self._current: Optional[SoundActivity] = None
        self._interval = 1.0

    def reset(self):
        self._current = None

    @staticmethod
    def normalize_label(label: str) -> str:
        name = str(label or "").strip().lower()
        # 兼容 UI 中文标签与内部英文标签
        mapping = {"打鼾": "snore", "梦话": "sleep_talk", "翻身": "turn",
                   "安静": "silence", "噪声": "noise", "噪音": "noise", "人声": "speech"}
        return mapping.get(name, name)

    def is_activity(self, label: str, probs: dict) -> bool:
        """是否算作「声音活动」（有声音、但不是已识别事件）。"""
        name = self.normalize_label(label)
        if name in EVENT_LABELS or name == "silence":
            return False
        values = {str(k).lower(): float(v) for k, v in (probs or {}).items()}
        silence = values.get("silence", 1.0)
        # 明确静音不算活动；其余（noise/speech/未分类）只要超过静音概率就算
        if silence >= 0.9:
            return False
        top_conf = float(values.get(name, 0.0)) if name in values else max(values.values() or [0.0])
        return top_conf > 0.0 or name in ("noise", "speech")

    def push(self, ts: float, label: str, probs: dict, window: float = 1.0) -> Optional[dict]:
        """喂入一个分类窗口；返回刚完成的活动 dict（若有），否则 None。"""
        ts = float(ts)
        self._interval = max(0.01, float(window))
        if not self.is_activity(label, probs):
            return self.close_current()
        name = self.normalize_label(label)
        values = {str(k).lower(): float(v) for k, v in (probs or {}).items()}
        confidence = float(values.get(name, 0.0)) if name in values else 0.0
        peak = 1.0 - float(values.get("silence", 1.0))  # 非静音度作为峰值代理

        cur = self._current
        if cur is not None and (ts - cur.end_ts <= self.merge_gap + 1e-6) \
                and (ts - cur.start_ts < self.max_span):
            cur.end_ts = ts
            cur.peak = max(cur.peak, peak)
            if confidence >= cur.confidence:
                cur.confidence = confidence
                cur.top_label = name
            cur.windows += 1
            return None

        finished = self.close_current()
        self._current = SoundActivity(
            start_ts=ts - self._interval, end_ts=ts, peak=peak,
            top_label=name, confidence=confidence, windows=1,
        )
        return finished

    def close_current(self) -> Optional[dict]:
        cur = self._current
        if cur is None:
            return None
        self._current = None
        if cur.end_ts - cur.start_ts < 0.5:
            return None
        return cur.to_dict()
