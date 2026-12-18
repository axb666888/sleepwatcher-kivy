"""SleepWatcher — 本地离线睡眠监测（Kivy 入口）。

声明：本软件仅作娱乐参考，非医疗设备，不能用于诊断或治疗任何疾病。
"""

from __future__ import annotations

# 尽早安装崩溃钩子：后续 import / App.run / 后台线程的异常都会落盘并在下次启动显示
import crash_guard

crash_guard.install()

import math
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KIVY_NO_ARGS", "1")

import numpy as np
from kivy.config import Config

# PC 调试窗口采用手机竖屏比例；Android 上由系统决定窗口尺寸
if not os.environ.get("ANDROID_ARGUMENT") and not os.environ.get("SLEEPWATCHER_NO_WINDOW"):
    Config.set("graphics", "width", "420")
    Config.set("graphics", "height", "840")
    Config.set("graphics", "resizable", "1")
    Config.set("graphics", "minimum_width", "340")
    Config.set("graphics", "minimum_height", "600")

from kivy.app import App
from kivy.clock import Clock
from kivy.core.text import DEFAULT_FONT, LabelBase
from kivy.core.window import Window
from kivy.graphics import Color, Ellipse, Line, RoundedRectangle, Rectangle
from kivy.graphics.texture import Texture
from kivy.lang import Builder
from kivy.metrics import dp
from kivy.properties import (
    BooleanProperty, ListProperty, NumericProperty, ObjectProperty, StringProperty,
)
from kivy.uix.anchorlayout import AnchorLayout
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.checkbox import CheckBox
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.screenmanager import FadeTransition, Screen, ScreenManager
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.widget import Widget

import foreground_service as fg
from event_engine import EVENT_META, EVENT_TYPES, EventEngine, event_label
from camera_bridge import warmup_camera_bridge
from pipeline_audio import AudioPipeline, clean_transcript, warmup_audio_bridge
from pipeline_motion import MotionPipeline
from recorder import Recorder, ffmpeg_available
from sound_activity import SoundActivityTracker
from storage_manager import (
    ConfigStore, MIN_FREE_BYTES, RECORD_MODES, StorageManager,
    format_duration, human_bytes, local_date_str,
)
from audio_player import (
    create_audio_backend, media_kind, warmup_audio_player,
    wav_duration_seconds, wave_envelope,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
UI_DIR = BASE_DIR / "ui"

# --------------------------------------------------------------------------- 主题
COLORS = {
    "bg": "#08111F", "surface": "#111E33", "surface2": "#182A45", "surface3": "#223A5C",
    "border": "#2A4264", "text": "#EEF4FF", "muted": "#93A9C6", "dim": "#647C9D",
    "ink": "#06151B", "white": "#FFFFFF", "accent": "#4FD8C8", "accent_soft": "#163C46",
    "red": "#F25B52", "red_soft": "#472531", "blue": "#55A4FA", "blue_soft": "#1E365C",
    "green": "#4AD98F", "green_soft": "#184234", "amber": "#F6BB5C", "amber_soft": "#433625",
    "violet": "#A696FF",
}


def hex_rgb(hex_color: str, alpha: float = 1.0) -> list:
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return [r, g, b, alpha]


PALETTE = {key: hex_rgb(value) for key, value in COLORS.items()}

# --------------------------------------------------------------------------- 字体
_CJK_FONT_CANDIDATES = [
    str(ASSETS_DIR / "fonts" / "NotoSansSC-Regular.otf"),
    str(ASSETS_DIR / "fonts" / "NotoSansSC-Regular.ttf"),
    str(ASSETS_DIR / "fonts" / "NotoSansCJK-Regular.ttc"),
    "/system/fonts/NotoSansCJK-Regular.ttc",
    "/system/fonts/NotoSansSC-Regular.otf",
    "/system/fonts/NotoSansHans-Regular.otf",
    "/system/fonts/NotoSerifCJK-Regular.ttc",
    "/system/fonts/DroidSansFallbackFull.ttf",
    "/system/fonts/DroidSansFallback.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyh.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def register_cjk_font() -> str:
    for candidate in _CJK_FONT_CANDIDATES:
        try:
            if Path(candidate).is_file() and Path(candidate).stat().st_size > 10000:
                LabelBase.register(
                    DEFAULT_FONT, fn_regular=candidate, fn_bold=candidate,
                    fn_italic=candidate, fn_bolditalic=candidate,
                )
                return candidate
        except Exception:
            continue
    return ""


FONT_PATH = register_cjk_font()

# --------------------------------------------------------------------------- 格式化工具
def _clamp(value, low=0.0, high=1.0) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return low


def _fmt_hms(seconds) -> str:
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        total = 0
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _fmt_mmss(seconds) -> str:
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        total = 0
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _fmt_duration_cn(seconds) -> str:
    try:
        raw = max(0.0, float(seconds))
    except (TypeError, ValueError):
        raw = 0.0
    if 0.0 < raw < 1.0:
        return f"{raw:.1f}秒"
    # 向下取整，避免 6.6 秒的片段显示成「7秒」这类夸大
    total = int(raw)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}小时{minutes:02d}分"
    if minutes > 0:
        return f"{minutes}分{secs:02d}秒"
    return f"{secs}秒"


def _fmt_remaining(seconds, free_bytes) -> str:
    try:
        free = float(free_bytes)
        seconds = float(seconds)
    except (TypeError, ValueError):
        return "--"
    if free <= 0:
        return "--"
    if free <= MIN_FREE_BYTES:
        return "空间不足"
    if seconds >= 100 * 3600:
        return "99h+"
    if seconds >= 3600:
        return f"{seconds / 3600.0:.1f}h"
    if seconds >= 60:
        return f"{int(seconds // 60)}m"
    return f"{max(1, int(seconds))}s"


def _fmt_clock(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")
    except Exception:
        return "--:--:--"


def _weekday_cn(date_str: str) -> str:
    try:
        return "周" + "一二三四五六日"[datetime.strptime(date_str, "%Y-%m-%d").weekday()]
    except Exception:
        return ""


def _mode_label(mode: str, short: bool = False) -> str:
    if mode == "continuous":
        return "模式 B · 整夜连续" if not short else "整夜连续"
    return "模式 A · 事件触发" if not short else "事件触发"


def _thresholds_from_sens(audio_sens: float, motion_sens: float) -> tuple[float, float]:
    audio_threshold = max(0.25, min(0.95, 1.10 - 0.625 * float(audio_sens)))
    motion_threshold = max(1.5, min(45.0, 60.0 * (1.0 - float(motion_sens))))
    return audio_threshold, motion_threshold


def _sens_from_thresholds(audio_threshold: float, motion_threshold: float) -> tuple[float, float]:
    audio_sens = (1.10 - float(audio_threshold)) / 0.625
    motion_sens = 1.0 - float(motion_threshold) / 60.0
    return max(0.0, min(1.0, audio_sens)), max(0.0, min(1.0, motion_sens))


def decorate_round(widget, rgba, radius=dp(14)) -> None:
    """给动态创建的控件加圆角背景（canvas.before）。"""
    with widget.canvas.before:
        Color(rgba=rgba)
        rect = RoundedRectangle(pos=widget.pos, size=widget.size, radius=[radius])

    def _sync(instance, _value):
        rect.pos = instance.pos
        rect.size = instance.size

    widget.bind(pos=_sync, size=_sync)


def make_label(text="", font_size="13sp", color=None, bold=False, halign="left",
               valign="middle", size_hint=(1, 1), wrap=False) -> Label:
    label = Label(
        text=text, font_size=font_size, color=color or PALETTE["text"], bold=bold,
        halign=halign, valign=valign, size_hint=size_hint,
    )
    if wrap:
        label.bind(size=lambda inst, val: setattr(inst, "text_size", val))
    return label


# =========================================================================== 可复用控件
class Card(BoxLayout):
    bg_hex = StringProperty("surface")


class AppButton(Button):
    bg_color = ListProperty(hex_rgb(COLORS["surface2"]))
    fg_color = ListProperty(hex_rgb(COLORS["text"]))


class PrimaryButton(AppButton):
    def __init__(self, **kwargs):
        kwargs.setdefault("bg_color", hex_rgb(COLORS["accent"]))
        kwargs.setdefault("fg_color", hex_rgb(COLORS["ink"]))
        kwargs.setdefault("bold", True)
        super().__init__(**kwargs)


class SecondaryButton(AppButton):
    def __init__(self, **kwargs):
        kwargs.setdefault("bg_color", hex_rgb(COLORS["surface2"]))
        kwargs.setdefault("fg_color", hex_rgb(COLORS["text"]))
        super().__init__(**kwargs)


class GhostButton(AppButton):
    def __init__(self, **kwargs):
        kwargs.setdefault("bg_color", hex_rgb(COLORS["surface2"], 0.65))
        kwargs.setdefault("fg_color", hex_rgb(COLORS["muted"]))
        super().__init__(**kwargs)


class DangerButton(AppButton):
    def __init__(self, **kwargs):
        kwargs.setdefault("bg_color", hex_rgb(COLORS["red"]))
        kwargs.setdefault("fg_color", hex_rgb(COLORS["white"]))
        kwargs.setdefault("bold", True)
        super().__init__(**kwargs)


class Chip(ToggleButton):
    pass


class Badge(Label):
    bg_color = ListProperty(hex_rgb(COLORS["accent_soft"]))
    fg_color = ListProperty(hex_rgb(COLORS["accent"]))


class StatCell(BoxLayout):
    title = StringProperty("")
    value = StringProperty("0")
    value_color = ListProperty(hex_rgb(COLORS["text"]))


class HistoryCard(Button):
    date_str = StringProperty("")


class WaveformView(Widget):
    """最近约 30 秒的音频波形（96 个时间槽，每个槽聚合 0.3s，滚动对齐到右侧）。"""
    levels = ListProperty([])
    SLOTS = 96

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bind(levels=self._redraw, size=self._redraw, pos=self._redraw)

    def _redraw(self, *_args):
        self.canvas.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        with self.canvas:
            ox, oy = self.x, self.y
            # Kivy 的 canvas 指令使用窗口绝对坐标，必须手动叠加控件自身偏移
            Color(rgba=hex_rgb(COLORS["surface3"], 0.55))
            Line(points=[ox + dp(2), oy + h / 2.0, ox + w - dp(2), oy + h / 2.0], width=dp(1))
            Color(rgba=hex_rgb(COLORS["border"], 0.25))
            for frac in (0.25, 0.75):
                Line(points=[ox + dp(2), oy + h * frac, ox + w - dp(2), oy + h * frac], width=dp(1))
            levels = list(self.levels)[-(self.SLOTS * 3):]
            if not levels:
                return
            buckets = []
            for end in range(len(levels), 0, -3):
                group = levels[max(0, end - 3):end]
                buckets.append(max(group) if group else 0.0)
            buckets = buckets[::-1][-self.SLOTS:]
            pad_x, pad_y = dp(3), dp(4)
            step = (w - 2 * pad_x) / float(self.SLOTS)
            start_slot = self.SLOTS - len(buckets)
            cy = oy + h / 2.0
            accent = hex_rgb(COLORS["accent"])
            for index, value in enumerate(buckets):
                x = ox + pad_x + (start_slot + index + 0.5) * step
                amp = _clamp(value)
                bar_h = max(dp(2.4), amp * (h - 2 * pad_y))
                half = bar_h / 2.0
                alpha = 0.34 + 0.66 * ((index + 1) / float(len(buckets)))
                Color(accent[0], accent[1], accent[2], alpha)
                Line(points=[x, cy - half, x, cy + half], width=max(dp(1.6), step * 0.56))


class MotionCurveView(Widget):
    """最近 30 秒体动位移曲线 + 阈值虚线。"""
    samples = ListProperty([])
    threshold = NumericProperty(12.0)
    window_seconds = NumericProperty(30.0)
    now_ts = NumericProperty(0.0)
    axis_max = 20.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bind(samples=self._redraw, threshold=self._redraw, size=self._redraw,
                  pos=self._redraw, now_ts=self._redraw)

    def _redraw(self, *_args):
        self.canvas.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        left = self.x + dp(3)
        right = self.x + w - dp(3)
        top = self.y + h - dp(5)
        bottom = self.y + dp(5)
        plot_w, plot_h = max(1.0, right - left), max(1.0, top - bottom)
        samples = list(self.samples)
        threshold = max(1.0, float(self.threshold))
        max_score = max([float(s[1]) for s in samples], default=0.0)
        axis_max = max(20.0, threshold * 2.0, max_score * 1.25)
        self.axis_max = axis_max
        end_ts = max(float(self.now_ts or 0.0), float(samples[-1][0]) if samples else 0.0)
        start_ts = end_ts - float(self.window_seconds)

        def y_of(score):
            return bottom + _clamp(float(score) / axis_max) * plot_h

        with self.canvas:
            Color(rgba=hex_rgb(COLORS["surface3"], 0.55))
            for frac in (0.25, 0.5, 0.75):
                y = bottom + plot_h * frac
                Line(points=[left, y, right, y], width=dp(1))
            # 阈值虚线
            ty = y_of(threshold)
            amber = hex_rgb(COLORS["amber"], 0.62)
            Color(*amber)
            x = left
            dash, gap = dp(7), dp(5)
            while x < right:
                Line(points=[x, ty, min(x + dash, right), ty], width=dp(1))
                x += dash + gap
            if not samples or end_ts <= 0:
                return
            pts = []
            hi_dots = []
            for ts, score in samples:
                try:
                    ts_f, score_f = float(ts), float(score)
                except (TypeError, ValueError):
                    continue
                if ts_f < start_ts - 0.05 or ts_f > end_ts + 0.05:
                    continue
                x = left + _clamp((ts_f - start_ts) / max(float(self.window_seconds), 1e-6)) * plot_w
                y = y_of(score_f)
                pts.extend([x, y])
                if score_f >= threshold:
                    hi_dots.append((x, y))
            if len(pts) >= 4:
                green = hex_rgb(COLORS["green"])
                Color(green[0], green[1], green[2], 0.95)
                Line(points=pts, width=dp(2.0))
            for x, y in hi_dots:
                Color(rgba=hex_rgb(COLORS["amber"]))
                Ellipse(pos=(x - dp(2.6), y - dp(2.6)), size=(dp(5.2), dp(5.2)))


class TimelineStrip(Widget):
    """横向事件时间轴：上中下三条泳道依次为 打鼾(红) / 梦话(蓝) / 翻身(绿)。"""
    events = ListProperty([])
    start_ts = NumericProperty(0.0)
    end_ts = NumericProperty(0.0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._blocks = []
        self.on_event_select = None
        self.bind(events=self._redraw, start_ts=self._redraw, end_ts=self._redraw,
                  size=self._redraw, pos=self._redraw)

    def _redraw(self, *_args):
        self.canvas.clear()
        self._blocks = []
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        x0, x1 = self.x + dp(2), self.x + w - dp(2)
        top_edge = self.y + h
        plot_w = max(1.0, x1 - x0)
        gap = dp(3)
        lane_h = max(4.0, (h - 2 * gap) / 3.0)
        start_ts, end_ts = float(self.start_ts or 0.0), float(self.end_ts or 0.0)
        span = end_ts - start_ts
        with self.canvas:
            Color(rgba=hex_rgb(COLORS["surface2"]))
            for lane in range(3):
                y_top = top_edge - lane * (lane_h + gap)
                RoundedRectangle(pos=(x0, y_top - lane_h), size=(plot_w, lane_h), radius=[dp(4)])
            if span <= 0:
                return
            for ev in self.events:
                etype = ev.get("type")
                if etype not in EVENT_TYPES:
                    continue
                try:
                    s = _clamp((float(ev["start_ts"]) - start_ts) / span)
                    e = _clamp((float(ev["end_ts"]) - start_ts) / span)
                except (KeyError, TypeError, ValueError):
                    continue
                if e <= 0.0 or s >= 1.0:
                    continue
                lane = EVENT_TYPES.index(etype)
                y_top = top_edge - lane * (lane_h + gap)
                y = y_top - lane_h + dp(2)
                min_w = dp(5)
                bx = x0 + s * plot_w
                ex = x0 + e * plot_w
                bw = max(min_w, ex - bx)
                bx = min(bx, x1 - min_w)
                Color(rgba=EVENT_META[etype]["color"])
                RoundedRectangle(pos=(bx, y), size=(bw, max(2.0, lane_h - dp(4))), radius=[dp(3)])
                self._blocks.append((bx, y, bx + bw, y + lane_h, ev.get("id"), etype))

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        hit_pad = dp(4)
        for bx, by, bx2, by2, event_id, _etype in reversed(self._blocks):
            if bx - hit_pad <= touch.x <= bx2 + hit_pad and by - dp(2) <= touch.y <= by2 + dp(2):
                if self.on_event_select and event_id:
                    self.on_event_select(event_id)
                return True
        return False


class SeekBar(Widget):
    progress = NumericProperty(0.0)
    markers = ListProperty([])
    enabled = BooleanProperty(True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.on_seek = None
        self.on_marker = None
        self._dragging = False
        self.bind(progress=self._redraw, markers=self._redraw, size=self._redraw,
                  pos=self._redraw, enabled=self._redraw)

    def _plot_geometry(self):
        # 返回窗口绝对坐标下的轨道起点与长度（canvas 指令不做父级局部坐标变换）
        pad = dp(10)
        return self.x + pad, max(1.0, self.width - 2 * pad)

    def _redraw(self, *_args):
        self.canvas.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        pad_x, plot_w = self._plot_geometry()
        oy = self.y
        track_y = oy + dp(12)
        fraction = _clamp(self.progress)
        alpha = 1.0 if self.enabled else 0.38
        with self.canvas:
            Color(rgba=hex_rgb(COLORS["surface3"], alpha))
            Line(points=[pad_x, track_y, pad_x + plot_w, track_y], width=dp(6))
            if fraction > 0.001:
                Color(rgba=hex_rgb(COLORS["accent"], alpha))
                Line(points=[pad_x, track_y, pad_x + fraction * plot_w, track_y], width=dp(6))
            marker_y = oy + dp(25)
            for item in self.markers:
                try:
                    mf, etype = float(item[0]), item[1]
                except (TypeError, ValueError, IndexError):
                    continue
                mx = pad_x + _clamp(mf) * plot_w
                if etype == "sound":
                    # 声音活动：琥珀色小竖线，与事件圆点区分
                    Color(rgba=hex_rgb(COLORS["amber"], alpha))
                    Ellipse(pos=(mx - dp(2), marker_y - dp(5)), size=(dp(4), dp(10)))
                    continue
                color = EVENT_META.get(etype, {}).get("color", PALETTE["muted"])
                Color(color[0], color[1], color[2], alpha)
                Ellipse(pos=(mx - dp(3), marker_y - dp(3)), size=(dp(6), dp(6)))
            thumb_x = pad_x + fraction * plot_w
            Color(1, 1, 1, alpha)
            Ellipse(pos=(thumb_x - dp(8), track_y - dp(8)), size=(dp(16), dp(16)))
            Color(rgba=hex_rgb(COLORS["accent"], alpha))
            Ellipse(pos=(thumb_x - dp(5), track_y - dp(5)), size=(dp(10), dp(10)))

    def _hit_marker(self, x):
        pad_x, plot_w = self._plot_geometry()
        best = None
        for item in self.markers:
            try:
                mf, eid = float(item[0]), item[2]
            except (TypeError, ValueError, IndexError):
                continue
            mx = pad_x + _clamp(mf) * plot_w
            dist = abs(x - mx)
            if dist <= max(dp(11), plot_w * 0.02) and (best is None or dist < best[0]):
                best = (dist, eid)
        return best[1] if best else None

    def _update_from_touch(self, x):
        pad_x, plot_w = self._plot_geometry()
        frac = _clamp((x - pad_x) / plot_w)
        if abs(frac - self.progress) > 1e-5:
            self.progress = frac
        if self.on_seek:
            self.on_seek(frac)

    def on_touch_down(self, touch):
        if not self.enabled or not self.collide_point(*touch.pos):
            return False
        eid = self._hit_marker(touch.x)
        if eid is not None:
            if self.on_marker:
                self.on_marker(eid)
            return True
        self._dragging = True
        self._update_from_touch(touch.x)
        return True

    def on_touch_move(self, touch):
        if self._dragging:
            self._update_from_touch(touch.x)
            return True
        return False

    def on_touch_up(self, touch):
        if self._dragging:
            self._dragging = False
            self._update_from_touch(touch.x)
            return True
        return False


def _trend_axis_max(snore_counts, turn_counts) -> int:
    peak = max(list(snore_counts or []) + list(turn_counts or []) + [0])
    return max(4, int(math.ceil(peak * 1.15)))


class WeeklyTrendView(Widget):
    snore_counts = ListProperty([])
    turn_counts = ListProperty([])

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bind(snore_counts=self._redraw, turn_counts=self._redraw,
                  size=self._redraw, pos=self._redraw)

    def _redraw(self, *_args):
        self.canvas.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        left = self.x + dp(6)
        right = self.x + w - dp(6)
        top = self.y + h - dp(8)
        bottom = self.y + dp(15)
        plot_w, plot_h = max(1.0, right - left), max(1.0, top - bottom)
        snore = list(self.snore_counts or [])
        turn = list(self.turn_counts or [])
        y_max = _trend_axis_max(snore, turn)
        with self.canvas:
            Color(rgba=hex_rgb(COLORS["surface3"], 0.55))
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                y = bottom + plot_h * frac
                Line(points=[left, y, right, y], width=dp(1))
            count = max(7, len(snore), len(turn))
            step = plot_w / float(count)
            # 与下方 7 个等宽日期标签的列中心对齐
            for values, color in ((snore, hex_rgb(COLORS["red"])), (turn, hex_rgb(COLORS["green"]))):
                if not values:
                    continue
                pts = []
                dots = []
                for index, value in enumerate(values[:count]):
                    x = left + (index + 0.5) * step
                    y = bottom + _clamp(float(value) / y_max) * plot_h
                    pts.extend([x, y])
                    dots.append((x, y))
                if len(pts) >= 4:
                    Color(color[0], color[1], color[2], 0.95)
                    Line(points=pts, width=dp(2.2))
                for x, y in dots:
                    Color(1, 1, 1, 0.92)
                    Ellipse(pos=(x - dp(3.4), y - dp(3.4)), size=(dp(6.8), dp(6.8)))
                    Color(color[0], color[1], color[2], 1.0)
                    Ellipse(pos=(x - dp(2.2), y - dp(2.2)), size=(dp(4.4), dp(4.4)))


class VideoPreview(Widget):
    """自绘摄像头预览：只有拿到帧纹理时才绘制画面，空闲时显示深色背景。"""
    texture = ObjectProperty(None, allownone=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bind(pos=self._redraw, size=self._redraw, texture=self._redraw)
        self._redraw()

    def _redraw(self, *_args):
        self.canvas.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        tex = self.texture
        with self.canvas:
            Color(rgba=hex_rgb(COLORS["bg"]))
            RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(12)])
            if tex is not None:
                Color(1, 1, 1, 1)
                tw, th = float(tex.width or 0), float(tex.height or 0)
                if tw > 0 and th > 0:
                    scale = min(w / tw, h / th)
                    dw, dh = tw * scale, th * scale
                    dx = self.x + (w - dw) / 2.0
                    dy = self.y + (h - dh) / 2.0
                    Rectangle(texture=tex, pos=(dx, dy), size=(dw, dh))

    def set_frame(self, rgb_frame):
        try:
            if rgb_frame is None:
                self.texture = None
                return
            arr = np.asarray(rgb_frame, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
                return
            arr = np.ascontiguousarray(arr[:, :, :3])
            h, w = arr.shape[:2]
            texture = Texture.create(size=(w, h), colorfmt="rgb")
            texture.blit_buffer(arr.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
            texture.flip_vertical()
            self.texture = texture
        except Exception:
            pass

    def clear(self):
        self.texture = None


class PlayerSurface(FloatLayout):
    """报告页播放器：视频走 kivy.core.video，纯音频 WAV 走独立音频后端 + 波形绘制。

    Kivy 的 VideoFFPy 会一直等待 src_pix_fmt，纯音频文件永远不会 on_load，
    所以 .wav 必须绕过 core.video；见 audio_player.py 的说明。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.on_player_update = None
        self._core_cls = None
        self._core = None
        self._source = ""
        self._loaded = False
        self._playing = False
        self._eos = False
        self._duration = 0.0
        self._position = 0.0
        self._texture = None
        self._pending_seek = None
        self._pending_autoplay = False
        self._error = ""
        self.audio_mode = False
        self._audio_backend = None
        self._envelope = []
        self._audio_progress = 0.0
        self._played_position = 0.0
        # 部分音频 Provider 在无音频设备时 get_pos 恒为 0；用单调时钟兜底驱动进度/结束判定
        self._wall_start = 0.0
        self._wall_base = 0.0
        self._poll_event = Clock.schedule_interval(self._poll, 0.2)
        try:
            from kivy.core.video import Video as CoreVideo
            if getattr(CoreVideo, "__name__", "") == "VideoNull":
                raise RuntimeError("未找到可用的视频解码 Provider")
            self._core_cls = CoreVideo
        except Exception as exc:
            self._core_cls = None
            self._error = str(exc)
        self._placeholder = Label(
            text="暂无可回放媒体", color=PALETTE["muted"], font_size="13sp",
            halign="center", valign="middle",
        )
        self._placeholder.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        self._placeholder.opacity = 0.0
        # 占位文字不直接作为子控件绘制，而是通过回调同步到 report.kv 的浮层 Label，
        # 避免与自绘视频纹理的 canvas 顺序互相遮挡。
        self.bind(pos=self._redraw, size=self._redraw)
        self._set_placeholder("暂无可回放媒体", visible=False)

    def _unavailable_text(self) -> str:
        return "播放器组件不可用\n当前环境缺少媒体解码 Provider（请安装 ffpyplayer）"

    def supports(self, kind: str = "video") -> bool:
        """报告页在 load 之前预判该媒体类型能否播放。"""
        if kind == "audio":
            return True  # 后端在 load 时创建，失败会关闭播放按钮
        return self._core_cls is not None

    @property
    def player_available(self) -> bool:
        if self.audio_mode:
            return self._audio_backend is not None
        return self._core_cls is not None

    @property
    def video_available(self) -> bool:
        # 兼容旧命名：语义为「当前媒体类型的播放器是否可用」
        return self.player_available

    @property
    def is_playing(self) -> bool:
        if self.audio_mode:
            return bool(self._playing and self._audio_backend is not None)
        return bool(self._playing and self._core is not None and self._loaded)

    @property
    def duration(self) -> float:
        if self.audio_mode and self._audio_backend is not None:
            return float(self._audio_backend.duration or self._duration)
        if self._loaded and self._duration > 0:
            return float(self._duration)
        return 0.0

    @property
    def position(self) -> float:
        if self.audio_mode and self._audio_backend is not None:
            # 后端不报进度时以轮询得到的单调时钟位置为准
            return max(0.0, float(self._audio_backend.position), float(self._position))
        if self._core is not None and self._loaded:
            try:
                pos = float(self._core.position)
                if math.isfinite(pos) and pos >= 0:
                    return pos
            except Exception:
                pass
        return float(self._position)

    def _set_placeholder(self, text: str, visible: bool = True):
        self._placeholder.text = text
        self._placeholder.opacity = 1.0 if visible else 0.0

    def _redraw(self, *_args):
        # 必须画在 canvas.before：占位文字是子控件，若画在 canvas 会覆盖在文字之上
        self.canvas.before.clear()
        w, h = self.width, self.height
        if w <= 1 or h <= 1:
            return
        with self.canvas.before:
            Color(rgba=hex_rgb(COLORS["bg"]))
            RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(12)])
            if self.audio_mode and self._envelope:
                self._draw_envelope()
                return
            tex = self._texture
            if tex is not None:
                Color(1, 1, 1, 1)
                tw, th = float(tex.width or 0), float(tex.height or 0)
                if tw > 0 and th > 0:
                    scale = min(w / tw, h / th)
                    dw, dh = tw * scale, th * scale
                    dx = self.x + (w - dw) / 2.0
                    dy = self.y + (h - dh) / 2.0
                    Rectangle(texture=tex, pos=(dx, dy), size=(dw, dh))

    def _draw_envelope(self):
        """纯音频片段：把 WAV 的 RMS 包络画成波形，已播放部分高亮。"""
        slots = len(self._envelope)
        pad_x, pad_y = dp(10), dp(9)
        plot_w = max(1.0, self.width - 2 * pad_x)
        plot_h = max(1.0, self.height - 2 * pad_y)
        cy = self.y + self.height / 2.0
        step = plot_w / float(slots)
        accent = hex_rgb(COLORS["accent"])
        dim = hex_rgb(COLORS["surface3"])
        for index, value in enumerate(self._envelope):
            x = self.x + pad_x + (index + 0.5) * step
            bar_h = max(dp(2), _clamp(value) * plot_h * 0.86)
            played = (index + 1) / float(slots) <= self._audio_progress + 1e-6
            color = accent if played else dim
            Color(color[0], color[1], color[2], 0.95 if played else 0.9)
            Line(points=[x, cy - bar_h / 2.0, x, cy + bar_h / 2.0],
                 width=max(dp(1.4), step * 0.62))

    def _notify(self, pos=None, dur=None, state=None):
        if not callable(self.on_player_update):
            return
        try:
            pos = float(pos if pos is not None else self.position)
            dur = float(dur if dur is not None else self.duration)
            state = str(state if state is not None else ("play" if self.is_playing else "stop"))
            if not math.isfinite(pos) or pos < 0:
                pos = 0.0
            if not math.isfinite(dur) or dur < 0:
                dur = 0.0
            self.on_player_update(pos, dur, state)
        except Exception:
            pass

    # ------------------------------------------------------------- 音频轮询
    def _poll(self, _dt):
        if not self.audio_mode or self._audio_backend is None:
            return
        backend = self._audio_backend
        pos = backend.position
        dur = backend.duration
        if dur > 0:
            self._duration = dur
        if not self._playing:
            return
        if self._wall_start > 0:
            wall_pos = self._wall_base + max(0.0, time.monotonic() - self._wall_start)
            pos = max(pos, wall_pos)
        if dur > 0:
            pos = min(pos, dur + 0.05)
        self._played_position = max(self._played_position, pos)
        if (not backend.is_playing and self._played_position > 0.15) or (dur > 0 and pos >= dur - 0.08):
            self._position = min(dur, pos) if dur > 0 else pos
            self._handle_eos()
            return
        self._position = pos
        self._audio_progress = _clamp(pos / dur) if dur > 0 else 0.0
        self._redraw()
        self._notify(pos=pos, dur=dur or self._duration, state="play")

    def _handle_eos(self):
        self._eos = True
        self._playing = False
        self._loaded = False
        self._wall_start = 0.0
        self._played_position = 0.0
        self._audio_progress = 1.0
        self._redraw()
        self._set_placeholder("回放结束 · 点击播放重新收听", visible=True)
        self._notify(pos=self._duration, dur=self._duration, state="stop")

    # ------------------------------------------------------------- 核心播放器回调
    def _core_on_load(self, *_args):
        core = self._core
        if core is None:
            return
        self._loaded = True
        self._eos = False
        try:
            dur = float(core.duration or 0.0)
        except Exception:
            dur = 0.0
        if math.isfinite(dur) and dur > 0:
            self._duration = dur
        self._set_placeholder("", visible=False)
        if self._pending_seek is not None and self._duration > 0:
            target, self._pending_seek = self._pending_seek, None
            try:
                core.seek(_clamp(target / self._duration), True)
            except Exception:
                pass
        if self._pending_autoplay:
            self._pending_autoplay = False
            self._playing = True
        else:
            # 加载过程中被暂停：保持在暂停态
            try:
                core.pause()
            except Exception:
                pass
            self._playing = False
        self._notify(dur=self._duration, state="play" if self._playing else "pause")

    def _core_on_frame(self, *_args):
        core = self._core
        if core is None or not self._loaded:
            return
        try:
            pos = float(core.position)
            if math.isfinite(pos) and pos >= 0:
                self._position = pos
        except Exception:
            pass
        try:
            dur = float(core.duration or 0.0)
            if math.isfinite(dur) and dur > 0:
                self._duration = dur
        except Exception:
            pass
        try:
            self._texture = core.texture
        except Exception:
            pass
        self._redraw()
        self._notify(pos=self._position, dur=self._duration, state="play" if self._playing else "pause")

    def _core_on_eos(self, *_args):
        if self._core is None:
            return
        self._eos = True
        self._loaded = False
        self._playing = False
        self._set_placeholder("回放结束 · 点击播放重新开始", visible=True)
        self._notify(pos=self._duration, dur=self._duration, state="stop")

    def _destroy_core(self):
        core, self._core = self._core, None
        if core is not None:
            try:
                core.unbind(on_load=self._core_on_load, on_frame=self._core_on_frame, on_eos=self._core_on_eos)
            except Exception:
                pass
            try:
                core.unload()
            except Exception:
                try:
                    core.stop()
                except Exception:
                    pass

    def _close_audio_backend(self):
        backend, self._audio_backend = self._audio_backend, None
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        self._envelope = []
        self._audio_progress = 0.0
        self._played_position = 0.0
        self._wall_start = 0.0
        self._wall_base = 0.0

    def _destroy_backends(self):
        self._destroy_core()
        self._close_audio_backend()

    def _create_core(self):
        cls = self._core_cls
        if cls is None or not self._source:
            return None
        core = cls(filename=self._source, eos="stop")
        core.bind(on_load=self._core_on_load, on_frame=self._core_on_frame, on_eos=self._core_on_eos)
        self._core = core
        return core

    # ------------------------------------------------------------- 对外控制
    def load(self, path: str) -> bool:
        self._destroy_backends()
        self._source = path or ""
        self._loaded = False
        self._playing = False
        self._eos = False
        self._duration = 0.0
        self._position = 0.0
        self._texture = None
        self._pending_seek = None
        self._pending_autoplay = False
        self._error = ""
        self.audio_mode = media_kind(self._source) == "audio" if self._source else False
        self._redraw()
        if self.audio_mode:
            backend, reason = create_audio_backend(self._source)
            if backend is None:
                self._error = reason
                self._set_placeholder("音频回放组件不可用\n" + str(reason)[:110], visible=True)
                self._notify(pos=0.0, dur=0.0, state="stop")
                return False
            self._audio_backend = backend
            self._duration = backend.duration or wav_duration_seconds(self._source)
            self._envelope = wave_envelope(self._source)
            self._redraw()
            self._set_placeholder("点击播放收听音频片段\nWAV · 16kHz 单声道", visible=True)
            self._notify(pos=0.0, dur=self._duration, state="stop")
            return True
        if self._core_cls is None:
            self._set_placeholder(self._unavailable_text(), visible=True)
            self._notify(pos=0.0, dur=0.0, state="stop")
            return False
        if self._source:
            self._set_placeholder("点击播放开始回放", visible=True)
        else:
            self._set_placeholder("暂无可回放媒体", visible=False)
        self._notify(pos=0.0, dur=0.0, state="stop")
        return True

    def unload(self):
        self._destroy_backends()
        self._source = ""
        self.audio_mode = False
        self._loaded = False
        self._playing = False
        self._eos = False
        self._duration = 0.0
        self._position = 0.0
        self._texture = None
        self._pending_seek = None
        self._pending_autoplay = False
        self._redraw()
        self._set_placeholder("选择事件开始回放", visible=False)
        self._notify(pos=0.0, dur=0.0, state="stop")

    def play(self):
        if not self._source:
            return
        if self.audio_mode:
            backend = self._audio_backend
            if backend is None:
                return
            if self.is_playing:
                return
            if self._eos:
                backend.seek(0.0)
                self._eos = False
                self._played_position = 0.0
                self._position = 0.0
                self._audio_progress = 0.0
            if self._pending_seek is not None:
                target, self._pending_seek = self._pending_seek, None
                backend.seek(target)
                self._position = target
                self._played_position = 0.0
            try:
                backend.play()
                self._playing = True
                self._wall_start = time.monotonic()
                self._wall_base = self._position
                self._set_placeholder("", visible=False)
                self._notify(state="play")
            except Exception as exc:
                self._error = str(exc)
                self._playing = False
                self._set_placeholder(f"播放失败\n{exc}", visible=True)
            return
        if self._core_cls is None:
            return
        if self.is_playing:
            return
        if self._eos or self._core is None:
            # 重新开始：销毁结束状态的核心对象，从头加载
            self._destroy_core()
            self._loaded = False
            self._eos = False
            self._duration = 0.0
            self._position = 0.0
            self._texture = None
            if self._pending_seek is None:
                self._pending_seek = 0.0
            self._pending_autoplay = True
            self._set_placeholder("正在加载视频…", visible=True)
            core = self._create_core()
            if core is None:
                self._pending_autoplay = False
                self._set_placeholder("无法加载视频", visible=True)
                return
            try:
                core.play()
            except Exception as exc:
                self._error = str(exc)
                self._pending_autoplay = False
                self._set_placeholder(f"播放失败\n{exc}", visible=True)
            return
        if self._loaded:
            try:
                self._core.play()
                self._playing = True
                self._set_placeholder("", visible=False)
                self._notify(state="play")
            except Exception as exc:
                self._error = str(exc)
            return
        # 核心对象已创建但尚未触发 on_load（理论上 play 流程总会先创建并触发加载）
        self._pending_autoplay = True
        self._set_placeholder("正在加载视频…", visible=True)
        try:
            self._core.play()
        except Exception as exc:
            self._error = str(exc)

    def pause(self):
        if self.audio_mode:
            backend = self._audio_backend
            if backend is None:
                return
            backend.pause()
            self._playing = False
            if self._wall_start > 0:
                self._position = max(backend.position,
                                     self._wall_base + max(0.0, time.monotonic() - self._wall_start))
                self._wall_start = 0.0
            else:
                self._position = backend.position
            self._wall_base = self._position
            self._notify(pos=self._position, dur=self.duration, state="pause")
            return
        core = self._core
        if core is None:
            return
        if self._loaded:
            try:
                core.pause()
            except Exception:
                pass
            self._playing = False
            self._notify(pos=self.position, dur=self._duration, state="pause")
        else:
            self._pending_autoplay = False
            try:
                core.pause()
            except Exception:
                pass
            self._playing = False
            self._notify(pos=0.0, dur=0.0, state="pause")

    def toggle_play(self):
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def seek_seconds(self, seconds: float):
        try:
            seconds = max(0.0, float(seconds))
        except (TypeError, ValueError):
            return
        if self.audio_mode and self._audio_backend is not None:
            self._audio_backend.seek(seconds)
            self._position = seconds
            self._wall_base = seconds
            self._wall_start = time.monotonic() if self._playing else 0.0
            self._played_position = 0.0
            self._eos = False
            self._audio_progress = _clamp(seconds / max(self._duration, 1e-6))
            self._redraw()
            self._notify(pos=seconds, dur=self.duration,
                         state="play" if self._playing else "pause")
            return
        core = self._core
        if core is not None and self._loaded and self._duration > 0:
            try:
                core.seek(_clamp(seconds / self._duration), True)
                self._position = seconds
            except Exception:
                pass
        else:
            self._pending_seek = seconds


class TouchBlocker(Widget):
    def on_touch_down(self, touch):
        return True

    def on_touch_move(self, touch):
        return True

    def on_touch_up(self, touch):
        return True


class ModalOverlay(FloatLayout):
    """自定义暗色模态框，避免 Kivy 默认 Popup 的亮色样式破坏整体视觉。"""

    def __init__(self, title: str, message: str, button_text: str = "知道了",
                 on_close=None, host=None, cancel_text=None, on_cancel=None, **kwargs):
        super().__init__(**kwargs)
        self._host = host or Window
        self._on_close_cb = on_close
        self._on_cancel_cb = on_cancel
        self._closing = False
        self.size_hint = (None, None)
        self.size = self._host.size
        self.pos = (0, 0)
        with self.canvas.before:
            Color(0.01, 0.02, 0.04, 0.72)
            self._dim = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._sync_dim, size=self._sync_dim)

        self._blocker = TouchBlocker(size_hint=(1, 1))
        self.add_widget(self._blocker)

        card_w = int(min(max(dp(310), self._host.width - dp(44)), dp(380)))
        pad = dp(18)
        title_label = make_label(title, "17sp", PALETTE["text"], bold=True,
                                 size_hint=(1, None), halign="left")
        title_label.height = dp(26)
        msg_label = Label(
            text=message, font_size="13sp", color=PALETTE["muted"],
            halign="left", valign="top", size_hint=(None, None),
            size=(card_w - 2 * pad, dp(20)), text_size=(card_w - 2 * pad, None),
        )
        msg_label.texture_update()
        msg_h = max(dp(22), float(msg_label.texture_size[1]) + dp(2))
        msg_label.size = (card_w - 2 * pad, msg_h)
        button = PrimaryButton(text=button_text, size_hint=(1, None), height=dp(42))
        button.bind(on_release=lambda *_: self.close(True))
        if cancel_text:
            cancel = GhostButton(text=cancel_text, size_hint=(1, None), height=dp(42))
            cancel.bind(on_release=lambda *_: self.cancel())
            button_row = BoxLayout(orientation="horizontal", size_hint=(1, None),
                                  height=dp(42), spacing=dp(8))
            button_row.add_widget(cancel)
            button_row.add_widget(button)
        else:
            button_row = button
        card_h = pad + dp(26) + dp(10) + msg_h + dp(16) + dp(42) + pad
        card = BoxLayout(
            orientation="vertical", size_hint=(None, None), size=(card_w, card_h),
            padding=[pad, pad, pad, pad], spacing=dp(0), pos_hint={"center_x": 0.5, "center_y": 0.5},
        )
        decorate_round(card, hex_rgb(COLORS["surface2"]), radius=dp(20))
        card.add_widget(title_label)
        spacer1 = Widget(size_hint=(1, None))
        spacer1.height = dp(10)
        card.add_widget(spacer1)
        card.add_widget(msg_label)
        spacer2 = Widget(size_hint=(1, None))
        spacer2.height = dp(16)
        card.add_widget(spacer2)
        card.add_widget(button_row)
        self._card = card
        self.add_widget(card)
        self._host.bind(size=self._on_host_resize)

    def _sync_dim(self, *_args):
        self._dim.pos = self.pos
        self._dim.size = self.size

    def _on_host_resize(self, _inst, size):
        self.size = size
        self.pos = (0, 0)

    def cancel(self):
        self.close(False)
        if callable(self._on_cancel_cb):
            try:
                self._on_cancel_cb()
            except Exception:
                pass

    def close(self, confirmed: bool = False):
        if self._closing:
            return
        self._closing = True
        try:
            self._host.unbind(size=self._on_host_resize)
        except Exception:
            pass
        try:
            self._host.remove_widget(self)
        except Exception:
            pass
        if confirmed and callable(self._on_close_cb):
            try:
                self._on_close_cb()
            except Exception:
                pass


# =========================================================================== 监测控制器
class MonitorController:
    """串联 采集管线 -> EventEngine -> Recorder/存储，并把 UI 更新派发到主线程。"""

    def __init__(self, app, storage: StorageManager, store: ConfigStore, assets_dir=ASSETS_DIR):
        self.app = app
        self.storage = storage
        self.store = store
        self.assets_dir = Path(assets_dir)
        self._lock = threading.RLock()
        self.phase = "stopped"  # stopped / starting / calibrating / running / stopping
        self.running = False
        self.mode = "event"
        self.day_date = None
        self.session_started_at = 0.0
        self.media_start_ts = None
        self.ended_at = None
        self.engine = None
        self.recorder = None
        self.audio = None
        self.motion = None
        self.engine_status = {}
        self.waveform = deque(maxlen=300)
        self.motion_samples = deque(maxlen=300)
        self.last_stats = {"snore_count": 0, "sleep_talk_count": 0, "turn_count": 0, "snore_duration": 0.0}
        self._sound_tracker = None  # type: SoundActivityTracker | None
        self._sound_activities: list[dict] = []
        self._stop_started = False

    # ------------------------------------------------------------- 线程 → UI
    @staticmethod
    def _ui(func, *args):
        try:
            Clock.schedule_once(lambda _dt: func(*args), 0)
        except Exception:
            pass

    # ------------------------------------------------------------- 生命周期
    def start(self) -> bool:
        with self._lock:
            if self.phase != "stopped":
                return False
            self.phase = "starting"
            self._stop_started = False
            self.running = False
            self.engine_status = {}
            self.waveform.clear()
            self.motion_samples.clear()
            self.last_stats = {"snore_count": 0, "sleep_talk_count": 0, "turn_count": 0, "snore_duration": 0.0}
            self._sound_activities = []
            self._sound_tracker = None
            config = self.store.config
            if config.get("enable_sound_activity", True):
                self._sound_tracker = SoundActivityTracker(
                    threshold=float(config.get("audio_conf_threshold", 0.6))
                )
            mode = str(config.get("default_record_mode", "event"))
            self.audio_enabled = bool(config.get("enable_audio", True))
            self.video_enabled = bool(config.get("enable_video", True))
            self.save_video_clips = bool(config.get("save_video_clips", True))
            if not self.audio_enabled and not self.video_enabled:
                self.phase = "stopped"
                raise RuntimeError("请先在设置页开启「音频监测」或「视频监测」中的至少一项")
            now = time.time()
            self.engine = EventEngine(
                min_event_gap_seconds=float(config.get("min_event_gap_seconds", 2.0)),
                clock=time.time,
            )
            day = self.storage.start_session(mode, started_at=now)
            self.day_date = day["date"]
            self.session_started_at = now
            self.media_start_ts = None
            self.ended_at = None
            self.mode = mode
            recorder = None
            try:
                recorder = Recorder(
                    mode, self.storage, self.day_date, config,
                    assets_dir=self.assets_dir, root=self.storage.root,
                    on_clip_ready=self._on_clip_ready, on_error=self._on_recorder_error,
                    clock=time.time, fps=7.0,
                )
                self.recorder = recorder
                if self.audio_enabled:
                    audio = AudioPipeline(
                        config, assets_dir=self.assets_dir,
                        on_audio_unit=self._on_audio_unit, on_level=self._on_level,
                        on_detection=self._on_detection, on_calibrated=self._on_calibrated,
                        on_calibration_progress=self._on_calibration_progress,
                        on_classification=self._on_classification, on_status=self._on_audio_status,
                        root=self.storage.root, tmp_dir=self.storage.tmp_dir,
                    )
                    self.audio = audio
                    audio.start()
                if self.video_enabled:
                    motion = MotionPipeline(
                        config, assets_dir=self.assets_dir,
                        on_video_frame=self._on_video_frame, on_preview=self._on_preview,
                        on_motion_sample=self._on_motion_sample, on_detection=self._on_detection,
                        on_status=self._on_motion_status, clock=time.time, fps=7.0,
                    )
                    self.motion = motion
                    motion.start()
            except Exception as exc:
                for pipeline in (self.audio, self.motion):
                    if pipeline is not None:
                        try:
                            pipeline.stop()
                        except Exception:
                            pass
                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception:
                        pass
                try:
                    self.storage.finish_session(self.day_date, ended_at=time.time())
                except Exception:
                    pass
                self.audio = None
                self.motion = None
                self.recorder = None
                self.phase = "stopped"
                self.running = False
                raise RuntimeError(f"监测启动失败：{exc}") from exc
            self.phase = "calibrating" if self.audio_enabled else "starting"
        self._ui(self.app.on_monitoring_started)
        if not self.audio_enabled:
            # 仅视频时没有音频校准回调，直接进入监测态（顺序在 on_monitoring_started 之后）
            self._ui(self._activate_session_now)
        return True

    def _activate_session_now(self):
        self._activate_session(time.time(), {})

    def _activate_session(self, ts: float, info: dict):
        with self._lock:
            if self.phase not in ("calibrating", "starting"):
                return
            recorder = self.recorder
            if recorder is not None:
                try:
                    recorder.start_session(ts)
                except Exception:
                    pass
            self.media_start_ts = ts
            self.phase = "running"
            self.running = True
            motion = self.motion
        if motion is not None:
            motion.set_detection_enabled(True)
        self._ui(self.app.on_calibrated_ui, info)

    def _on_calibrated(self, info: dict):
        self._activate_session(time.time(), info or {})

    def stop(self, reason: str = "user"):
        with self._lock:
            if self.phase == "stopped":
                return None
            if self._stop_started:
                return None
            self._stop_started = True
            self.phase = "stopping"
            self.running = False
            audio, motion, recorder = self.audio, self.motion, self.recorder
            date_str = self.day_date
            engine = self.engine
        for pipeline in (audio, motion):
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass
        tracker = self._sound_tracker
        if tracker is not None:
            try:
                tail = tracker.close_current()
            except Exception:
                tail = None
            if tail is not None:
                self._commit_sound_activity(tail)
        now = time.time()
        clip = None
        stop_error = ""
        if recorder is not None:
            try:
                clip = recorder.stop_session(now)
            except Exception as exc:
                stop_error = str(exc)
        with self._lock:
            if date_str:
                try:
                    self.storage.finish_session(date_str, ended_at=now, continuous_clip=clip)
                except Exception as exc:
                    stop_error = stop_error or str(exc)
            snapshot = engine.snapshot() if engine is not None else []
            stats = engine.stats() if engine is not None else dict(self.last_stats)
            self.last_stats = stats
            self.ended_at = now
            self.phase = "stopped"
            self.running = False
            self.audio = None
            self.motion = None
            self.recorder = None
            summary = {
                "reason": reason, "date": date_str, "stats": stats, "events": snapshot,
                "clip": clip, "ended_at": now, "error": stop_error,
                "started_at": self.session_started_at, "mode": self.mode,
            }
        self._ui(self.app.on_monitoring_stopped, summary)
        return summary

    # ------------------------------------------------------------- 管线回调
    def _on_audio_unit(self, pcm: bytes, ts_start: float, ts_end: float):
        with self._lock:
            if not self.running:
                return
            recorder = self.recorder
        if recorder is not None:
            try:
                recorder.push_audio(pcm, ts_start, ts_end)
            except Exception:
                pass

    def _on_video_frame(self, jpeg: bytes, ts: float):
        with self._lock:
            if not self.running:
                return
            recorder = self.recorder
        if recorder is not None:
            try:
                recorder.push_video(jpeg, ts)
            except Exception:
                pass

    def _on_preview(self, ts: float, rgb):
        if self.phase in ("running", "calibrating"):
            self._ui(self.app.on_preview_frame, rgb)

    def _on_level(self, ts: float, level: float, rms: float):
        with self._lock:
            self.waveform.append(float(level))
            levels = list(self.waveform)
        self._ui(self.app.on_waveform_update, levels)

    def _on_motion_sample(self, ts: float, score: float, threshold: float):
        with self._lock:
            self.motion_samples.append((float(ts), float(score)))
            samples = list(self.motion_samples)
        self._ui(self.app.on_motion_update, float(ts), float(score), float(threshold), samples)

    def _on_calibration_progress(self, progress: float, remaining: float):
        self._ui(self.app.on_calibration_progress, float(progress), float(remaining))

    def _on_classification(self, ts: float, label: str, probs: dict):
        self._ui(self.app.on_sound_state, label, dict(probs or {}))
        tracker = self._sound_tracker
        if tracker is None:
            return
        try:
            done = tracker.push(ts, label, probs or {}, window=1.0)
        except Exception:
            done = None
        if done is not None:
            self._commit_sound_activity(done)

    def _commit_sound_activity(self, item: dict):
        """保存一段声音活动到当天索引（线程安全，失败不影响主流程）。"""
        with self._lock:
            date_str = self.day_date
            if not date_str:
                return
            self._sound_activities.append(item)
        try:
            self.storage.upsert_sound_activity(date_str, item)
        except Exception:
            pass

    def _on_status_merge(self, info: dict):
        with self._lock:
            self.engine_status.update(info or {})
            snapshot = dict(self.engine_status)
        self._ui(self.app.on_engine_status, snapshot)

    def _on_audio_status(self, info: dict):
        self._on_status_merge(info)

    def _on_motion_status(self, info: dict):
        self._on_status_merge(info)

    def _on_detection(self, payload: dict):
        if not payload:
            return
        with self._lock:
            if not self.running or self.phase != "running" or self.engine is None:
                return
            try:
                event_dict, is_new = self.engine.ingest(
                    payload["type"], payload["start_ts"], payload.get("end_ts", payload["start_ts"]),
                    payload.get("confidence", 0.0), payload.get("transcript"),
                )
            except Exception:
                return
            snapshot = self.engine.snapshot()
            stats = self.engine.stats()
            self.last_stats = stats
            date_str = self.day_date
            recorder = self.recorder
            try:
                self.storage.upsert_event(date_str, event_dict)
            except Exception:
                pass
            if recorder is not None:
                try:
                    recorder.trigger_event(event_dict, is_new=is_new)
                except Exception as exc:
                    self._on_recorder_error(f"触发片段录制失败：{exc}")
        self._ui(self.app.on_events_update, snapshot, stats)

    def _on_clip_ready(self, clip: dict, updated_event):
        if not isinstance(clip, dict):
            return
        with self._lock:
            engine = self.engine
            snapshot = engine.snapshot() if engine is not None else []
            date_str = self.day_date
        self._ui(self.app.on_clip_attached, clip, snapshot, date_str)

    def _on_recorder_error(self, message: str):
        self._ui(self.app.on_recorder_error, str(message))

    # ------------------------------------------------------------- 配置热更新
    def apply_settings(self, config: dict):
        with self._lock:
            engine, audio, recorder = self.engine, self.audio, self.recorder
        if engine is not None:
            try:
                engine.min_event_gap_seconds = max(0.0, float(config.get("min_event_gap_seconds", 2.0)))
            except Exception:
                pass
        if audio is not None:
            try:
                audio.set_transcribe_enabled(bool(config.get("enable_speech_transcribe", True)))
            except Exception:
                pass
        if recorder is not None:
            try:
                recorder.set_pre_buffer(float(config.get("pre_buffer_seconds", 3)))
            except Exception:
                pass


# =========================================================================== 页面
class MonitorScreen(Screen):
    pass


class ReportScreen(Screen):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.day = None
        self.plan = None
        self.date_str = None
        self.focus_event_id = None
        self.selected_ids = set()
        self.event_widgets = {}
        self._syncing_checks = False
        self._plan_duration = 0.0
        self._marker_offsets = []
        self._marker_total = 0.0
        self._connected = False
        self._player_unavailable_notice = ""

    def connect(self):
        if self._connected:
            return
        self._connected = True
        self.ids.player.on_player_update = self._on_player_update
        self.ids.seekbar.on_seek = self._on_seek
        self.ids.seekbar.on_marker = self._on_marker_click

    @property
    def app(self):
        return App.get_running_app()

    # ------------------------------------------------------------- 加载
    def load(self, day, plan, focus_event_id=None, autoplay=False, preserve_selection=False):
        self.connect()
        app = self.app
        if not preserve_selection:
            self.selected_ids = set()
        self.day = day
        self.plan = plan
        self.date_str = day.get("date") if day else None
        self.focus_event_id = focus_event_id
        self._marker_offsets = []
        self._marker_total = 0.0
        self._plan_duration = float(plan.get("duration", 0.0)) if plan else 0.0
        self.ids.player.unload()
        self.ids.seekbar.progress = 0.0
        self.ids.seekbar.markers = []

        if day:
            app._fill_report_summary(day)
        else:
            app._fill_report_empty_summary()

        media_kind_now = (plan or {}).get("media_kind", "video")
        is_audio = media_kind_now == "audio"
        media_word = ("音频片段" if is_audio else
                      ("视频片段" if (plan or {}).get("media_field") == "video_media_path"
                       else "音视频片段"))
        available = bool(plan and plan.get("available")
                         and self.ids.player.supports(media_kind_now))
        notice = ""
        notice_color = PALETTE["amber"]
        if not day:
            notice = "暂无这一天的监测记录。"
        elif plan is None:
            notice = "暂无可回放内容。"
        elif plan.get("recording"):
            notice = f"监测进行中：停止监测并完成片段写入后即可回放{media_word}。"
        elif not plan.get("available"):
            reason = plan.get("reason")
            if reason == "no_media":
                notice = "该事件没有关联媒体（未开启保存媒体、未到触发后录制时长，或片段仍在编码）。"
            elif reason == "media_missing":
                notice = "媒体文件不存在或为空，无法回放。"
            else:
                notice = "暂无可回放媒体。"
        elif not self.ids.player.supports(media_kind_now):
            notice = "播放器组件不可用：当前环境缺少媒体解码 Provider，仍可查看事件与导出。"
        elif is_audio:
            notice = "音频片段 WAV · 点击播放收听；拖动进度条或彩色标记可跳转。"
            notice_color = PALETTE["muted"]
        elif (plan or {}).get("media_field") == "video_media_path":
            notice = "视频片段 MJPEG/AVI · 点击播放查看画面；可拖动进度条跳转。"
            notice_color = PALETTE["muted"]
        elif plan.get("mode") == "continuous":
            notice = "整夜连续录制：拖动进度条或点击彩色标记跳转到事件发生时刻。"
            notice_color = PALETTE["muted"]

        app.report_notice = notice
        app.report_notice_color = notice_color if notice else PALETTE["muted"]
        app.report_seek_enabled = available
        app.report_play_enabled = available
        self.ids.seekbar.enabled = available
        app.report_play_text = "播放"
        total_for_text = self._plan_duration
        app.report_time_text = f"00:00 / {_fmt_mmss(total_for_text)}"

        if plan and plan.get("available"):
            offsets = []
            for marker in plan.get("markers", []):
                offsets.append((float(marker.get("offset_seconds", 0.0)), marker.get("type"), marker.get("event_id")))
            self._marker_offsets = offsets
            self._marker_total = self._plan_duration
            self.ids.seekbar.markers = [
                (_clamp(off / self._plan_duration if self._plan_duration > 0 else 0.0), etype, eid)
                for off, etype, eid in offsets
            ]
            loaded = self.ids.player.load(plan["abs_path"])
            if loaded:
                target = 0.0
                if focus_event_id and plan.get("focus_event_id") == focus_event_id:
                    target = float(plan.get("play_start_seconds", 0.0))
                elif focus_event_id:
                    focus_ev = next((e for e in (day.get("events") or []) if e["id"] == focus_event_id), None)
                    if focus_ev and plan.get("base_ts") is not None:
                        target = max(0.0, focus_ev["start_ts"] - plan["base_ts"])
                if target > 0.05:
                    self.ids.player.seek_seconds(target)
                    self.ids.seekbar.progress = _clamp(target / max(self._plan_duration, 1e-6))
                    app.report_time_text = f"{_fmt_mmss(target)} / {_fmt_mmss(self._plan_duration)}"
                if autoplay:
                    self.ids.player.play()
            else:
                app.report_play_enabled = False
                app.report_seek_enabled = False
                self.ids.seekbar.enabled = False
                app.report_notice = (
                    "音频回放组件加载失败；事件与导出仍可用。" if is_audio
                    else "播放器加载失败，无法回放视频；事件与导出仍可用。"
                )
                app.report_notice_color = PALETTE["amber"]
        self._render_events(day)
        self._update_selection_ui()

    def _kind_for(self, ev=None, field: str = "media_path") -> str:
        """当前事件/连续录制对应的媒体类型，用于选择播放器后端与文案。"""
        if self.day and self.day.get("record_mode") == "continuous" and self.plan:
            return self.plan.get("media_kind", "video")
        rel = (ev or {}).get(field)
        if rel:
            return media_kind(rel)
        if self.plan and self.plan.get("media_path"):
            return media_kind(self.plan["media_path"])
        return "video"

    def _event_can_play(self, ev, field: str = "media_path") -> bool:
        if not self.day or not self.plan or self.plan.get("recording"):
            return False
        if not self.ids.player.supports(self._kind_for(ev, field)):
            return False
        mode = self.day.get("record_mode", "event")
        if mode == "continuous":
            return bool(
                self.plan and self.plan.get("available")
                and any(c.get("kind") == "continuous" for c in self.day.get("clips", []))
            )
        rel = ev.get(field)
        if not rel:
            return False
        try:
            path = self.app.storage.resolve_media(self.date_str, rel)
            return path.is_file() and path.stat().st_size > 0
        except Exception:
            return False

    def _has_exportable_media(self) -> bool:
        if not self.day or not self.selected_ids:
            return False
        events = self.day.get("events", [])
        selected = [e for e in events if e["id"] in self.selected_ids]
        if not selected:
            return False
        if self.day.get("record_mode") == "continuous":
            return any(c.get("kind") == "continuous" for c in self.day.get("clips", []))
        for ev in selected:
            for field in ("media_path", "video_media_path"):
                if ev.get(field) and self._event_can_play(ev, field):
                    return True
        return False

    # ------------------------------------------------------------- 事件列表
    def _render_events(self, day):
        box = self.ids.events_box
        box.clear_widgets()
        self.event_widgets = {}
        events = sorted((day or {}).get("events", []) or [], key=lambda e: e.get("start_ts", 0.0))
        app = self.app
        app.report_events_title = f"事件列表（{len(events)}）"
        if not events:
            empty = make_label(
                "这一夜没有检测到打鼾、梦话或翻身事件。\n保持房间安静，或适当提高灵敏度再试。",
                "12.5sp", PALETTE["dim"], halign="center", valign="middle",
                size_hint=(1, None),
            )
            empty.height = dp(72)
            box.add_widget(empty)
            return

        mode = (day or {}).get("record_mode", "event")
        for ev in events:
            etype = ev.get("type", "snore")
            meta = EVENT_META.get(etype, EVENT_META["snore"])
            is_focus = ev["id"] == self.focus_event_id
            row = BoxLayout(
                orientation="horizontal", size_hint=(1, None), height=dp(52),
                spacing=dp(5), padding=[dp(7), dp(6), dp(7), dp(6)],
            )
            decorate_round(row, hex_rgb(COLORS["surface3"] if is_focus else COLORS["surface2"]), radius=dp(12))

            cb = CheckBox(
                active=(ev["id"] in self.selected_ids), size_hint=(None, None),
                size=(dp(24), dp(24)), color=PALETTE["accent"],
            )
            cb.bind(active=lambda inst, value, eid=ev["id"]: self._on_check_change(eid, value))
            cb_wrap = AnchorLayout(size_hint=(None, 1), width=dp(28))
            cb_wrap.add_widget(cb)
            row.add_widget(cb_wrap)
            self.event_widgets[ev["id"]] = cb

            pill = Badge(
                text=meta["label"], bg_color=list(meta["color"]),
                fg_color=hex_rgb(COLORS["ink"]), font_size="11sp", bold=True,
                height=dp(22),
            )
            pill_wrap = AnchorLayout(size_hint=(None, 1), width=dp(50))
            pill_wrap.add_widget(pill)
            row.add_widget(pill_wrap)

            time_label = make_label(_fmt_clock(ev.get("start_ts", 0.0)), "11sp", PALETTE["muted"],
                                    size_hint=(None, 1), halign="center")
            time_label.width = dp(64)
            time_label.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            row.add_widget(time_label)

            info_box = BoxLayout(orientation="vertical", size_hint_x=1, spacing=0)
            transcript = clean_transcript(ev.get("transcript") or "") if etype == "sleep_talk" else ""
            if transcript:
                shown = transcript if len(transcript) <= 16 else transcript[:15] + "…"
                title = shown
            else:
                title = f"{meta['label']}事件"
            title_label = make_label(title, "13sp", PALETTE["text"], bold=bool(transcript),
                                     size_hint=(1, 0.54), halign="left")
            title_label.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            duration = max(0.0, float(ev.get("end_ts", 0.0)) - float(ev.get("start_ts", 0.0)))
            conf = int(round(_clamp(ev.get("confidence", 0.0)) * 100))
            media_tag = ""
            if mode == "event":
                rel = ev.get("media_path")
                if rel:
                    media_tag = " · 音频片段" if media_kind(rel) == "audio" else " · 视频片段"
                else:
                    media_tag = " · 无媒体"
                if ev.get("video_media_path"):
                    media_tag += " · 视频"
            elif self.plan and self.plan.get("available"):
                media_tag = " · 连续音频" if self.plan.get("media_kind") == "audio" else " · 连续录制"
            meta_label = make_label(
                f"{meta['label']} · {_fmt_duration_cn(duration)} · 置信度 {conf}%{media_tag}",
                "10sp", PALETTE["muted"], size_hint=(1, 0.46), halign="left",
            )
            meta_label.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            info_box.add_widget(title_label)
            info_box.add_widget(meta_label)
            row.add_widget(info_box)

            can_play = self._event_can_play(ev)
            play_btn = SecondaryButton(text="回放", font_size="12sp",
                                       size_hint=(None, None), size=(dp(54), dp(34)))
            play_btn.disabled = not can_play
            play_btn.bind(on_release=lambda _inst, eid=ev["id"]: self.play_event(eid, autoplay=True))
            play_wrap = AnchorLayout(size_hint=(None, 1), width=dp(58))
            play_wrap.add_widget(play_btn)
            row.add_widget(play_wrap)
            if ev.get("video_media_path") and self._event_can_play(ev, "video_media_path"):
                video_btn = SecondaryButton(text="视频", font_size="12sp",
                                            size_hint=(None, None), size=(dp(48), dp(34)))
                video_btn.bind(on_release=lambda _inst, eid=ev["id"]:
                               self.play_event(eid, autoplay=True, media_field="video_media_path"))
                video_wrap = AnchorLayout(size_hint=(None, 1), width=dp(52))
                video_wrap.add_widget(video_btn)
                row.add_widget(video_wrap)
            box.add_widget(row)

    # ------------------------------------------------------------- 选择 / 导出 UI
    def _on_check_change(self, event_id: str, active: bool):
        if self._syncing_checks:
            return
        if active:
            self.selected_ids.add(event_id)
        else:
            self.selected_ids.discard(event_id)
        self._update_selection_ui()

    def _update_selection_ui(self):
        app = self.app
        total = len((self.day or {}).get("events", []) or [])
        selected = len(self.selected_ids)
        app.report_selection_text = f"已选 {selected} / {total}"
        app.report_select_all_text = "取消全选" if total > 0 and selected >= total else "全选"
        app.report_export_csv_enabled = bool(self.day)
        app.report_export_media_enabled = self._has_exportable_media()
        app.report_delete_enabled = bool(selected and not (self.plan or {}).get("recording"))

    def toggle_select_all(self):
        if not self.day:
            return
        events = self.day.get("events", []) or []
        if not events:
            return
        all_ids = {e["id"] for e in events}
        self._syncing_checks = True
        try:
            if self.selected_ids >= all_ids:
                self.selected_ids = set()
                for cb in self.event_widgets.values():
                    cb.active = False
            else:
                self.selected_ids = set(all_ids)
                for cb in self.event_widgets.values():
                    cb.active = True
        finally:
            self._syncing_checks = False
        self._update_selection_ui()

    # ------------------------------------------------------------- 回放控制
    def _display_duration(self) -> float:
        dur = self.ids.player.duration
        return dur if dur > 0 else self._plan_duration

    def toggle_play(self):
        if not self.plan or not self.plan.get("available"):
            return
        if not self.ids.player.supports(self.plan.get("media_kind", "video")):
            return
        if self.ids.player.is_playing:
            self.ids.player.pause()
        else:
            total = self._display_duration()
            pos = float(self.ids.player.position)
            if total > 0 and pos >= total - 0.15:
                self.ids.player.seek_seconds(0.0)
            self.ids.player.play()

    def play_event(self, event_id: str, autoplay: bool = True, media_field: str = "media_path"):
        app = self.app
        if not self.day:
            return
        if self.plan and self.plan.get("recording"):
            app.show_modal("监测进行中", "停止监测并完成媒体写入后即可回放音频片段。")
            return
        if not self.ids.player.supports(self._kind_for(field=media_field)):
            app.show_modal("播放器不可用", "当前环境缺少媒体解码 Provider，无法回放；事件列表与导出仍可用。")
            return
        ev = next((e for e in self.day.get("events", []) if e["id"] == event_id), None)
        if ev is None:
            return
        self.focus_event_id = event_id
        mode = self.day.get("record_mode", "event")
        if mode == "continuous":
            if not self._event_can_play(ev) or not self.plan or not self.plan.get("available"):
                app.show_modal("无法回放", "连续录制文件尚未生成或不存在。")
                return
            base_ts = self.plan.get("base_ts")
            target = max(0.0, float(ev["start_ts"]) - float(base_ts)) if base_ts is not None else 0.0
            self.ids.player.seek_seconds(target)
            if autoplay:
                self.ids.player.play()
            return
        # 模式 A：每个事件对应独立片段，切换到该事件的回放计划
        if not self._event_can_play(ev, media_field):
            app.show_modal("无法回放", "该事件没有已生成的音频/视频片段（可能未开启保存媒体或片段仍在编码）。")
            return
        if (self.plan and self.plan.get("media_field", "media_path") == media_field
                and self.plan.get("media_path") == ev.get(media_field) and self.plan.get("available")):
            base_ts = self.plan.get("base_ts")
            target = max(0.0, float(ev["start_ts"]) - float(base_ts)) if base_ts is not None else 0.0
            self.ids.player.seek_seconds(target)
            if autoplay:
                self.ids.player.play()
            return
        plan = app.storage.build_playback_plan(self.day, focus_event_id=event_id,
                                              media_field=media_field)
        if not plan.get("available"):
            app.show_modal("无法回放", "媒体文件不存在或为空。")
            return
        self.load(self.day, plan, focus_event_id=event_id, autoplay=autoplay, preserve_selection=True)

    def play_baseline(self, kind: str = "audio", autoplay: bool = True):
        """回放全程底稿（与事件无关的原始记录），零事件时也能回听回看整夜。"""
        app = self.app
        if not self.day or not self.date_str:
            return
        if self.plan and self.plan.get("recording"):
            app.show_modal("监测进行中", "停止监测并完成媒体写入后即可回放底稿。")
            return
        want = "baseline_video" if kind == "video" else "baseline_audio"
        clips = [
            c for c in app.storage.baseline_clips(self.day)
            if c.get("kind") == want and c.get("path")
        ]
        if not clips:
            app.show_modal(
                "暂无底稿",
                "本次监测没有生成底稿片段。可能时长过短（少于 10 秒）或已在设置页关闭「全程底稿」。",
            )
            return
        focus = max(0, min(len(clips) - 1, getattr(self, "_baseline_index", {}).get(kind, 0)))
        clip = clips[focus]
        abs_path = app.storage.resolve_media(self.date_str, clip["path"])
        if not abs_path.is_file():
            app.show_modal("底稿文件缺失", "该底稿文件不存在或已被清理。")
            return
        plan = {
            "date": self.date_str,
            "mode": self.day.get("record_mode", "event"),
            "available": True,
            "recording": False,
            "media_field": "media_path",
            "media_path": clip["path"],
            "media_kind": "video" if want == "baseline_video" else "audio",
            "abs_path": str(abs_path),
            "base_ts": float(clip.get("start_ts") or 0.0),
            "duration": max(0.0, float(clip.get("end_ts") or 0.0) - float(clip.get("start_ts") or 0.0)),
            "events": [],
            "kind": want,
            "index": focus,
            "total": len(clips),
        }
        if not self.ids.player.supports(plan["media_kind"]):
            app.show_modal("播放器不可用", "当前环境缺少媒体解码 Provider，无法回放底稿。")
            return
        if not hasattr(self, "_baseline_index"):
            self._baseline_index = {}
        self._baseline_index[kind] = (focus + 1) % len(clips)
        self.load(self.day, plan, autoplay=autoplay, preserve_selection=True)
        self.report_player_hint = (
            f"底稿 {focus + 1}/{len(clips)} · "
            + ("视频 AVI · 1fps 抽帧" if kind == "video" else "音频 WAV · 16kHz")
        )

    def _on_seek(self, fraction: float):
        if not self.plan or not self.plan.get("available"):
            return
        total = self._display_duration()
        if total > 0:
            self.ids.player.seek_seconds(_clamp(fraction) * total)

    def _on_marker_click(self, marker_id: str):
        plan = self.plan or {}
        # 声音活动标记：id 为 sa_*，跳到底稿对应时间回放
        if str(marker_id).startswith("sa_"):
            target = next(
                (m for m in plan.get("markers", []) if m.get("event_id") == marker_id), None
            )
            if target is None:
                return
            offset = float(target.get("offset_seconds") or 0.0)
            self.ids.player.seek_seconds(offset)
            self.ids.player.play()
            self.app.report_player_hint = (
                f"声音活动 {target.get('label')} · {_fmt_mmss(offset)} · 底稿回放中"
            )
            return
        field = plan.get("media_field", "media_path")
        self.play_event(marker_id, autoplay=True, media_field=field)

    def _sync_player_hint(self):
        placeholder = self.ids.player._placeholder
        app = self.app
        hint = str(placeholder.text or "")
        opacity = float(placeholder.opacity or 0.0)
        if hint != app.report_player_hint:
            app.report_player_hint = hint
        if abs(opacity - app.report_player_hint_opacity) > 1e-3:
            app.report_player_hint_opacity = opacity

    def _on_player_update(self, pos: float, dur: float, state: str):
        self._sync_player_hint()
        app = self.app
        total = float(dur) if dur and dur > 0 else self._plan_duration
        try:
            pos = float(pos)
        except (TypeError, ValueError):
            pos = 0.0
        if not math.isfinite(pos) or pos < 0:
            pos = 0.0
        if total > 0:
            pos = min(pos, total + 0.25)
            self.ids.seekbar.progress = _clamp(pos / total)
            # 播放器拿到真实时长后，按“秒”重算标记位置
            if abs(total - self._marker_total) > 0.03 and self._marker_offsets:
                self._marker_total = total
                self.ids.seekbar.markers = [
                    (_clamp(off / total), etype, eid) for off, etype, eid in self._marker_offsets
                ]
            app.report_time_text = f"{_fmt_mmss(pos)} / {_fmt_mmss(total)}"
        else:
            app.report_time_text = f"00:00 / {_fmt_mmss(self._plan_duration)}"
        app.report_play_text = "暂停" if state == "play" else "播放"

    def on_hide(self):
        try:
            self.ids.player.unload()
        except Exception:
            pass

    def refresh_events_only(self, day):
        """仅更新事件与摘要（不打断当前播放器）。"""
        if not day or not self.day or day.get("date") != self.day.get("date"):
            return
        existing_events = {(e.get("id"), e.get("media_path")) for e in self.day.get("events", [])}
        new_events = {(e.get("id"), e.get("media_path")) for e in day.get("events", [])}
        self.day = day
        if existing_events != new_events:
            self._render_events(day)
            self._update_selection_ui()
        self.app._fill_report_summary(day)


class HistoryScreen(Screen):
    def refresh(self):
        app = self.app
        summaries = app.storage.list_days()
        box = self.ids.history_list
        box.clear_widgets()
        if not summaries:
            empty = make_label(
                "还没有监测记录\n完成一次监测后，这里会出现日期卡片与周趋势",
                "12.5sp", PALETTE["dim"], halign="center", valign="middle",
                size_hint=(1, None),
            )
            empty.height = dp(92)
            box.add_widget(empty)
        else:
            today = local_date_str()
            for summary in summaries:
                date_str = summary["date"]
                card = HistoryCard(date_str=date_str)
                tag = "  ·  今天" if date_str == today else ""
                mode_text = "事件触发" if summary.get("record_mode") == "event" else "整夜连续"
                active_tag = "  ·  录制中" if summary.get("active") else ""
                card.text = (
                    f"{date_str}  {_weekday_cn(date_str)}{tag}\n"
                    f"[color={COLORS['muted']}]打鼾 {summary['snore_count']} 次 · 梦话 {summary['sleep_talk_count']} 条 · "
                    f"翻身 {summary['turn_count']} 次[/color]\n"
                    f"[color={COLORS['dim']}]时长 {_fmt_duration_cn(summary['duration'])} · {mode_text}"
                    f" · 片段 {summary['clip_count']}{active_tag}[/color]"
                )
                card.bind(on_release=lambda _inst, d=date_str: app.open_report(d))
                box.add_widget(card)
        trend = app.storage.weekly_trend()
        chart = self.ids.week_chart
        chart.snore_counts = list(trend["snore_counts"])
        chart.turn_counts = list(trend["turn_counts"])
        peak = _trend_axis_max(trend["snore_counts"], trend["turn_counts"])
        app.week_max_text = f"纵轴峰值 {peak} 次"
        row = self.ids.week_labels
        row.clear_widgets()
        for date_str in trend["dates"]:
            try:
                short = datetime.strptime(date_str, "%Y-%m-%d")
                text = f"{short.month}/{short.day}\n{_weekday_cn(date_str)}"
            except Exception:
                text = date_str
            label = make_label(text, "9sp", PALETTE["dim"], halign="center", valign="middle",
                               size_hint=(1, 1))
            row.add_widget(label)

    @property
    def app(self):
        return App.get_running_app()


class SettingsScreen(Screen):
    @property
    def app(self):
        return App.get_running_app()

    def sync_from_config(self, config: dict):
        ids = self.ids
        mode = config.get("default_record_mode", "event")
        # ToggleButton 同组：先全部置 normal，再置目标，避免组内顺序问题
        ids.record_event.state = "normal"
        ids.record_continuous.state = "normal"
        (ids.record_event if mode == "event" else ids.record_continuous).state = "down"
        days = int(config.get("auto_clean_days", 14))
        clean_map = ((3, ids.clean_3), (7, ids.clean_7), (14, ids.clean_14),
                     (30, ids.clean_30), (0, ids.clean_off))
        for _value, chip in clean_map:
            chip.state = "normal"
        for value, chip in clean_map:
            if value == days:
                chip.state = "down"
                break
        ids.speech_switch.active = bool(config.get("enable_speech_transcribe", True))
        ids.media_switch.active = bool(config.get("save_media", True))
        ids.audio_switch.active = bool(config.get("enable_audio", True))
        ids.video_switch.active = bool(config.get("enable_video", True))
        ids.video_clip_switch.active = bool(config.get("save_video_clips", True))
        ids.baseline_switch.active = bool(config.get("enable_baseline_recording", True))
        ids.sound_activity_switch.active = bool(config.get("enable_sound_activity", True))


# =========================================================================== App
class SleepWatcherApp(App):
    palette = PALETTE
    title = "SleepWatcher"

    # ---------------- 监测主页
    status_text = StringProperty("已停止")
    status_color = ListProperty(hex_rgb(COLORS["muted"]))
    elapsed_text = StringProperty("00:00:00")
    mode_badge_text = StringProperty("模式 A · 事件触发")
    mode_badge_bg = ListProperty(hex_rgb(COLORS["accent_soft"]))
    mode_badge_fg = ListProperty(hex_rgb(COLORS["accent"]))
    snore_count = StringProperty("0")
    talk_count = StringProperty("0")
    turn_count = StringProperty("0")
    remaining_text = StringProperty("--")
    engine_notice = StringProperty("全本地离线 · 开始监测后加载本地模型")
    engine_notice_color = ListProperty(hex_rgb(COLORS["muted"]))
    sound_state_text = StringProperty("当前声学：--")
    baseline_status_text = StringProperty("底稿：未开始")
    preview_hint = StringProperty("开始监测后显示摄像头预览")
    preview_hint_color = ListProperty(hex_rgb(COLORS["muted"]))
    preview_badge_text = StringProperty("视频预览")
    low_light_text = StringProperty("")
    toggle_btn_text = StringProperty("开始监测")
    toggle_btn_bg = ListProperty(hex_rgb(COLORS["accent"]))
    toggle_btn_fg = ListProperty(hex_rgb(COLORS["ink"]))
    toggle_enabled = BooleanProperty(True)
    audio_sens = NumericProperty(0.8)
    motion_sens = NumericProperty(0.8)
    audio_sens_text = StringProperty("80%")
    motion_sens_text = StringProperty("80%")
    audio_threshold_text = StringProperty("阈值 0.60")
    motion_threshold_text = StringProperty("阈值 12.0")

    # ---------------- 报告 & 回放
    report_date_text = StringProperty("")
    report_duration_text = StringProperty("0分钟")
    report_snore_duration_text = StringProperty("0秒")
    report_talk_count_text = StringProperty("0")
    report_turn_count_text = StringProperty("0")
    report_events_title = StringProperty("事件列表（0）")
    report_selection_text = StringProperty("已选 0 条")
    report_select_all_text = StringProperty("全选")
    report_notice = StringProperty("")
    report_notice_color = ListProperty(hex_rgb(COLORS["muted"]))
    report_time_text = StringProperty("00:00 / 00:00")
    report_play_text = StringProperty("播放")
    report_player_hint = StringProperty("")
    report_player_hint_opacity = NumericProperty(0.0)
    report_play_enabled = BooleanProperty(False)
    report_seek_enabled = BooleanProperty(False)
    report_export_csv_enabled = BooleanProperty(False)
    report_export_media_enabled = BooleanProperty(False)
    report_delete_enabled = BooleanProperty(False)

    # ---------------- 历史
    week_max_text = StringProperty("纵轴峰值 0 次")

    # ---------------- 设置
    pref_buffer = NumericProperty(3)
    pref_buffer_text = StringProperty("3 秒")
    pref_gap = NumericProperty(2.0)
    pref_gap_text = StringProperty("2.0 秒")
    pref_enable_speech = BooleanProperty(True)
    pref_save_media = BooleanProperty(True)
    pref_enable_audio = BooleanProperty(True)
    pref_enable_video = BooleanProperty(True)
    pref_save_video = BooleanProperty(True)
    pref_enable_baseline = BooleanProperty(True)
    pref_enable_sound_activity = BooleanProperty(True)
    storage_used_text = StringProperty("SleepWatcher 已用 --")
    storage_free_text = StringProperty("设备可用空间 --")
    storage_detail_text = StringProperty("")
    battery_status_text = StringProperty("电池优化：仅 Android 设备需要设置")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ready = False
        self._syncing_settings = False
        self._modal = None
        self._stop_thread = None
        self._start_thread = None
        self._stop_in_progress = False
        self._stop_reason = None
        self._tick_event = None
        self._pending_pref_patch = {}
        self._pref_save_trigger = None
        self._reported_errors = set()
        self._timeline_start = 0.0
        self._timeline_end = 0.0
        self._timeline_events = []
        self._exporting = False
        self._audio_seconds = 0.0
        self._last_sound_label = None
        self.storage = StorageManager()
        self.store = ConfigStore(BASE_DIR / "config.yaml", self.storage.root)
        self.controller = MonitorController(self, self.storage, self.store)
        self._load_config_to_ui(self.store.config)

    # ------------------------------------------------------------- 构建
    def build(self):
        Window.clearcolor = PALETTE["bg"]
        try:
            icon_path = ASSETS_DIR / "icon.png"
            if icon_path.is_file():
                Window.set_icon(str(icon_path))
        except Exception:
            pass
        for name in ("monitor.kv", "report.kv", "history.kv", "settings.kv"):
            Builder.load_file(str(UI_DIR / name))
        self.sm = ScreenManager(transition=FadeTransition(duration=0.12))
        self.monitor_screen = MonitorScreen(name="monitor")
        self.report_screen = ReportScreen(name="report")
        self.history_screen = HistoryScreen(name="history")
        self.settings_screen = SettingsScreen(name="settings")
        self.screens = []
        for screen in (self.monitor_screen, self.report_screen, self.history_screen, self.settings_screen):
            # 关键：隐藏的 Screen 默认只有 100x100，内部按内容自适应的横向布局会在极窄宽度下
            # 产生 texture_size <-> do_layout 振荡，拖慢整个 Clock。统一先给它们窗口尺寸。
            screen.size = Window.size
            self.screens.append(screen)
            self.sm.add_widget(screen)
        Window.bind(size=self._on_window_resize)
        self.sm.current = "monitor"
        self.monitor_screen.ids.timeline.on_event_select = self.on_timeline_event
        self.report_screen.connect()
        self.pref_save_trigger = Clock.create_trigger(self._persist_pending_prefs, 0.4)
        return self.sm

    def _on_window_resize(self, _window, size):
        for screen in getattr(self, "screens", []):
            try:
                screen.size = size
            except Exception:
                pass

    def on_start(self):
        self._ready = True
        # 主线程（有 Java 栈帧）预加载 AudioBridge；采集线程是纯 native 线程，
        # pyjnius 的 FindClass 会回退到 system classloader 而看不到 APK 里的类。
        warmup_audio_bridge()
        warmup_audio_player()
        # 摄像头帧源的采集线程是纯 native 线程，必须在主线程预热 CameraBridge。
        warmup_camera_bridge()
        self._do_auto_cleanup()
        self.refresh_storage_texts()
        self._sync_settings_screen()
        self.refresh_engine_notice(self.controller.engine_status)
        self.refresh_battery_status()
        self._refresh_transport_ui_idle()
        self._update_remaining_estimate()
        self._tick_event = Clock.schedule_interval(self._tick, 1.0)
        self._tick(0.0)
        self._report_last_crash()

    def _report_last_crash(self):
        summary = crash_guard.brief()
        if not summary:
            return
        crash_guard.clear_crash()
        self.show_modal(
            "上次运行异常 · 请截图反馈",
            "检测到上次运行出现未处理异常（已记录并清除）。请把本截图发给开发者。\n\n" + summary,
        )

    def on_pause(self):
        # 返回 True 让应用进入后台而不触发 on_stop；采集线程与前台服务继续运行
        return True

    def on_resume(self):
        if self._ready:
            self.refresh_battery_status()
            self.refresh_storage_texts()

    def on_stop(self):
        try:
            self._persist_pending_prefs(0.0)
        except Exception:
            pass
        if self._modal is not None:
            try:
                self._modal.close()
            except Exception:
                pass
        try:
            if self.report_screen is not None:
                self.report_screen.on_hide()
        except Exception:
            pass
        start_thread = self._start_thread
        if start_thread is not None and start_thread.is_alive():
            start_thread.join(timeout=8.0)
        thread = self._stop_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=8.0)
        elif self.controller.phase != "stopped":
            try:
                self.controller.stop("exit")
            except Exception:
                pass
        fg.stop_foreground_service()
        fg.release_wakelock()

    # ------------------------------------------------------------- 配置
    def _load_config_to_ui(self, config: dict):
        audio_sens, motion_sens = _sens_from_thresholds(
            config.get("audio_conf_threshold", 0.6), config.get("motion_threshold", 12.0)
        )
        audio_thr, motion_thr = _thresholds_from_sens(audio_sens, motion_sens)
        self._syncing_settings = True
        try:
            self.audio_sens = audio_sens
            self.motion_sens = motion_sens
            self.audio_sens_text = f"{int(round(audio_sens * 100))}%"
            self.motion_sens_text = f"{int(round(motion_sens * 100))}%"
            self.audio_threshold_text = f"阈值 {audio_thr:.2f}"
            self.motion_threshold_text = f"阈值 {motion_thr:.1f}"
            self.pref_buffer = int(config.get("pre_buffer_seconds", 3))
            self.pref_buffer_text = f"{self.pref_buffer} 秒"
            gap = float(config.get("min_event_gap_seconds", 2.0))
            self.pref_gap = gap
            self.pref_gap_text = f"{gap:.1f} 秒"
            self.pref_enable_speech = bool(config.get("enable_speech_transcribe", True))
            self.pref_save_media = bool(config.get("save_media", True))
            self.pref_enable_audio = bool(config.get("enable_audio", True))
            self.pref_enable_video = bool(config.get("enable_video", True))
            self.pref_save_video = bool(config.get("save_video_clips", True))
            self.pref_enable_baseline = bool(config.get("enable_baseline_recording", True))
            self.pref_enable_sound_activity = bool(config.get("enable_sound_activity", True))
            self._update_mode_badge(config.get("default_record_mode", "event"))
        finally:
            self._syncing_settings = False

    def _sync_settings_screen(self):
        if not hasattr(self, "settings_screen"):
            return
        self._syncing_settings = True
        try:
            self.settings_screen.sync_from_config(self.store.config)
        finally:
            self._syncing_settings = False

    def _persist_pending_prefs(self, _dt=0.0):
        patch, self._pending_pref_patch = self._pending_pref_patch, {}
        if patch:
            try:
                self.store.update(patch, persist=True)
            except Exception:
                pass

    def _schedule_pref_save(self, patch: dict):
        self._pending_pref_patch.update(patch)
        if self.pref_save_trigger is not None:
            self.pref_save_trigger()

    def set_setting(self, key: str, value):
        if not self._ready or self._syncing_settings:
            return
        current = self.store.config
        candidate = dict(current)
        candidate[key] = value
        updated = self.store.update({key: value}, persist=True)
        if key in ("audio_conf_threshold", "motion_threshold"):
            self._load_config_to_ui(updated)
        else:
            # 只更新受影响的 UI 属性，避免重置正在拖动的灵敏度滑块
            self._syncing_settings = True
            try:
                self.pref_buffer = int(updated.get("pre_buffer_seconds", 3))
                self.pref_buffer_text = f"{self.pref_buffer} 秒"
                gap = float(updated.get("min_event_gap_seconds", 2.0))
                self.pref_gap = gap
                self.pref_gap_text = f"{gap:.1f} 秒"
                self.pref_enable_speech = bool(updated.get("enable_speech_transcribe", True))
                self.pref_save_media = bool(updated.get("save_media", True))
                self.pref_enable_audio = bool(updated.get("enable_audio", True))
                self.pref_enable_video = bool(updated.get("enable_video", True))
                self.pref_save_video = bool(updated.get("save_video_clips", True))
                self.pref_enable_baseline = bool(updated.get("enable_baseline_recording", True))
                self.pref_enable_sound_activity = bool(updated.get("enable_sound_activity", True))
                self._update_mode_badge(updated.get("default_record_mode", "event"))
            finally:
                self._syncing_settings = False
            self._sync_settings_screen()
        self.controller.apply_settings(updated)
        self._update_remaining_estimate()
        if key == "enable_speech_transcribe":
            self.refresh_engine_notice(self.controller.engine_status)

    def _update_mode_badge(self, mode: str):
        if self.controller.phase in ("starting", "calibrating", "running", "stopping"):
            mode = self.controller.mode
        self.mode_badge_text = _mode_label(mode)
        self.mode_badge_bg = hex_rgb(COLORS["accent_soft"])
        self.mode_badge_fg = hex_rgb(COLORS["accent"])

    # ---- 灵敏度滑块（主页）
    def on_audio_sens_change(self, value):
        if not self._ready or self._syncing_settings:
            return
        sens = _clamp(value)
        if abs(self.audio_sens - sens) > 1e-6:
            self.audio_sens = sens
        threshold, _motion = _thresholds_from_sens(sens, self.motion_sens)
        self.audio_sens_text = f"{int(round(sens * 100))}%"
        self.audio_threshold_text = f"阈值 {threshold:.2f}"
        self.store.update({"audio_conf_threshold": round(threshold, 3)}, persist=False)
        self._schedule_pref_save({"audio_conf_threshold": round(threshold, 3)})
        if self.controller.audio is not None:
            self.controller.audio.set_threshold(threshold)

    def on_motion_sens_change(self, value):
        if not self._ready or self._syncing_settings:
            return
        sens = _clamp(value)
        if abs(self.motion_sens - sens) > 1e-6:
            self.motion_sens = sens
        _audio, threshold = _thresholds_from_sens(self.audio_sens, sens)
        self.motion_sens_text = f"{int(round(sens * 100))}%"
        self.motion_threshold_text = f"阈值 {threshold:.1f}"
        self.store.update({"motion_threshold": round(threshold, 2)}, persist=False)
        self._schedule_pref_save({"motion_threshold": round(threshold, 2)})
        if self.controller.motion is not None:
            self.controller.motion.set_threshold(threshold)

    # ---- 设置页控件回调
    def on_buffer_slider(self, value):
        if not self._ready or self._syncing_settings:
            return
        try:
            val = int(round(float(value)))
        except (TypeError, ValueError):
            return
        val = max(1, min(5, val))
        if int(self.store.get("pre_buffer_seconds", 3)) != val:
            self.set_setting("pre_buffer_seconds", val)

    def on_gap_slider(self, value):
        if not self._ready or self._syncing_settings:
            return
        try:
            val = round(float(value) * 2.0) / 2.0
        except (TypeError, ValueError):
            return
        val = max(0.5, min(10.0, val))
        if abs(float(self.store.get("min_event_gap_seconds", 2.0)) - val) > 1e-6:
            self.set_setting("min_event_gap_seconds", val)

    def on_record_mode_chip(self, state: str, mode: str):
        if not self._ready or self._syncing_settings or state != "down" or mode not in RECORD_MODES:
            return
        if self.store.get("default_record_mode") != mode:
            self.set_setting("default_record_mode", mode)

    def on_clean_chip(self, state: str, days: int):
        if not self._ready or self._syncing_settings or state != "down":
            return
        try:
            days = int(days)
        except (TypeError, ValueError):
            return
        if int(self.store.get("auto_clean_days", 14)) != days:
            self.set_setting("auto_clean_days", days)

    def on_switch_toggle(self, key: str, active: bool):
        if not self._ready or self._syncing_settings:
            return
        active = bool(active)
        if bool(self.store.get(key, False)) != active:
            self.set_setting(key, active)

    # ------------------------------------------------------------- 存储 / 诊断 UI
    def refresh_storage_texts(self):
        try:
            stats = self.storage.stats()
        except Exception:
            stats = {"app_used": 0, "free": 0, "total": 0, "day_count": 0, "reserve": MIN_FREE_BYTES}
        self.storage_used_text = f"SleepWatcher 已用 {human_bytes(stats['app_used'])} · {stats['day_count']} 个夜晚目录"
        self.storage_free_text = f"设备可用空间 {human_bytes(stats['free'])} / 共 {human_bytes(stats['total'])}"
        self.storage_detail_text = (
            f"剩余空间低于 {human_bytes(stats['reserve'])} 时将自动停止监测；"
            "媒体与事件仅保存在 App 私有目录。"
        )

    def refresh_battery_status(self):
        flag = fg.is_ignoring_battery_optimizations()
        if flag is None:
            self.battery_status_text = "电池优化：仅 Android 设备需要设置"
        elif flag:
            self.battery_status_text = "电池优化：已忽略（允许后台运行）"
        else:
            self.battery_status_text = "电池优化：尚未忽略，建议点击「忽略电池优化」"

    def on_engine_status(self, info: dict):
        info = info or {}
        try:
            self._audio_seconds = float(info.get("audio_seconds") or 0.0)
        except (TypeError, ValueError):
            pass
        self.refresh_engine_notice(info)
        if self._last_sound_label:
            self.on_sound_state(self._last_sound_label, {})

    def refresh_engine_notice(self, status: dict):
        status = status or {}
        parts = []
        warn = False
        enabled_speech = bool(self.store.get("enable_speech_transcribe", True))
        if not status:
            self.engine_notice = "全本地离线 · 开始监测后加载本地模型"
            self.engine_notice_color = hex_rgb(COLORS["muted"])
            return
        audio_model = status.get("audio_model")
        if audio_model in ("ced_tiny", "yamnet", "custom"):
            label = "音频 YAMNet" if audio_model == "yamnet" else "音频 CED-Tiny"
            parts.append(label)
        elif audio_model:
            parts.append("音频 备用信号识别")
            warn = True
        audio_source = status.get("audio_source")
        if audio_source == "synthetic":
            parts.append("合成环境音")
            warn = True
        motion_model = status.get("motion_model")
        if motion_model == "pose_tflite":
            parts.append("体动 Pose TFLite")
        elif motion_model:
            parts.append("体动 帧差备用")
            warn = True
        if not enabled_speech:
            parts.append("梦话转写 关闭")
        elif status.get("whisper") == "ready":
            parts.append("梦话 Whisper 本地")
        elif status.get("whisper") == "unavailable":
            parts.append("梦话转写 不可用")
            warn = True
        if bool(self.store.get("save_media", True)):
            try:
                ff_ok, _ff_reason = ffmpeg_available(ASSETS_DIR, self.storage.root)
            except Exception:
                ff_ok = True
            if not ff_ok:
                # 无 FFmpeg 时录制自动降级为纯 Python WAV，属于可用功能而非故障
                parts.append("音频片段 WAV")
        notice = " · ".join(parts) if parts else "全本地离线"
        if warn:
            notice = "备用模式：" + notice
        self.engine_notice = notice
        self.engine_notice_color = hex_rgb(COLORS["amber"] if warn else COLORS["muted"])
        video_error = status.get("video_error")
        if self.controller.phase in ("starting", "calibrating", "running"):
            self.preview_badge_text = "摄像头离线" if video_error else "实时预览"
        if video_error:
            self.low_light_text = ""
            if self.controller.phase in ("calibrating", "running"):
                self.preview_hint = "摄像头不可用 · 仅音频监测中"
                self.preview_hint_color = hex_rgb(COLORS["amber"])
        elif status.get("low_light"):
            self.low_light_text = "低光增强"
        else:
            self.low_light_text = ""

    def refresh_diagnostics(self):
        self.refresh_storage_texts()

    # ------------------------------------------------------------- 提示框
    def show_modal(self, title: str, message: str, button_text: str = "知道了",
                   on_close=None, cancel_text=None, on_cancel=None):
        try:
            if self._modal is not None:
                old, self._modal = self._modal, None
                try:
                    old.close()
                except Exception:
                    pass
            overlay = ModalOverlay(title, message, button_text, on_close=on_close, host=Window,
                                   cancel_text=cancel_text, on_cancel=on_cancel)
            self._modal = overlay
            Window.add_widget(overlay)
        except Exception:
            pass

    def _close_modal(self, *_args):
        if self._modal is not None:
            try:
                self._modal.close()
            except Exception:
                pass
            self._modal = None

    # ------------------------------------------------------------- 启动 / 停止
    def toggle_monitoring(self):
        if not self._ready:
            return
        if self.controller.phase != "stopped":
            self._request_stop("user")
            return
        if self._stop_in_progress or self.controller.phase != "stopped":
            return
        self._reported_errors = set()
        self.toggle_enabled = False
        self.status_text = "正在请求权限…"
        self.status_color = PALETTE["amber"]
        self.toggle_btn_text = "准备中…"
        self.toggle_btn_bg = hex_rgb(COLORS["surface2"])
        self.toggle_btn_fg = hex_rgb(COLORS["muted"])

        def _permission_result(ok, denied):
            Clock.schedule_once(lambda _dt: self._after_permissions(ok, denied), 0)

        fg.request_runtime_permissions(_permission_result, config=self.store.config)

    def _after_permissions(self, ok: bool, denied: list):
        if self.controller.phase != "stopped":
            self.toggle_enabled = True
            return
        if not ok:
            self._refresh_transport_ui_idle()
            self.show_modal(
                "需要录音与相机权限",
                "SleepWatcher 需要麦克风权限识别鼾声/梦话、相机权限识别翻身动作。\n\n"
                "请在弹出的系统权限框中点击允许；若已永久拒绝，请到「设置 → 应用 → SleepWatcher → 权限」中手动开启。",
            )
            return
        self.status_text = "正在启动…"
        self.status_color = PALETTE["amber"]
        self.toggle_enabled = False
        self.toggle_btn_text = "准备中…"
        # 模型加载与音频设备打开（PC 的 WASAPI/安卓 AudioRecord 初始化）可能耗时数秒，
        # 放到后台线程，避免阻塞 Kivy 主循环；结果通过 Clock 回到 UI 线程。
        def _start_worker():
            try:
                started = self.controller.start()
            except Exception as exc:
                message = str(exc)
                Clock.schedule_once(lambda _dt: self._on_start_failed(message), 0)
                return
            if not started:
                Clock.schedule_once(
                    lambda _dt: self._on_start_failed("监测已在运行或正在停止，请稍后重试。"), 0
                )

        self._start_thread = threading.Thread(target=_start_worker, name="monitor-start", daemon=True)
        self._start_thread.start()

    def _on_start_failed(self, message: str):
        self._start_thread = None
        if self.controller.phase != "stopped":
            return
        self._refresh_transport_ui_idle()
        self.show_modal("无法开始监测", message)

    def on_monitoring_started(self):
        self._start_thread = None
        if self.controller.phase not in ("starting", "calibrating", "running"):
            return
        self._reported_errors = set()
        self.toggle_enabled = True
        self.toggle_btn_text = "停止监测"
        self.toggle_btn_bg = hex_rgb(COLORS["red"])
        self.toggle_btn_fg = hex_rgb(COLORS["white"])
        audio_on = bool(getattr(self.controller, "audio_enabled", True))
        video_on = bool(getattr(self.controller, "video_enabled", True))
        self.status_text = "环境校准 10s" if audio_on else "视频监测中"
        self.status_color = PALETTE["amber"]
        self.snore_count = "0"
        self.talk_count = "0"
        self.turn_count = "0"
        self.sound_state_text = "当前声学：环境校准中" if audio_on else "音频监测未开启"
        self.preview_hint = "正在打开摄像头…" if video_on else "视频监测未开启（设置页可开启）"
        self.preview_hint_color = hex_rgb(COLORS["muted"])
        self.preview_badge_text = "正在连接" if video_on else "视频关闭"
        self.low_light_text = ""
        mon = self.monitor_screen.ids
        mon.preview.clear()
        mon.waveform.levels = []
        mon.motion_curve.samples = []
        mon.motion_curve.now_ts = 0.0
        self._timeline_start = self.controller.session_started_at
        self._timeline_end = self._timeline_start
        self._timeline_events = []
        mon.timeline.start_ts = self._timeline_start
        mon.timeline.end_ts = self._timeline_end
        mon.timeline.events = []
        fg.start_foreground_service()
        fg.acquire_wakelock()
        fg.update_monitor_notification("环境校准中…")
        self._update_remaining_estimate()

    def on_calibrated_ui(self, info: dict):
        if self.controller.phase != "running":
            return
        self.status_text = "监测中"
        self.status_color = PALETTE["accent"]
        if self.monitor_screen.ids.preview.texture is not None:
            self.preview_hint = ""
        elif not getattr(self.controller, "video_enabled", True):
            self.preview_hint = "视频监测未开启（设置页可开启）"
        elif self.controller.engine_status.get("video_error"):
            self.preview_hint = "摄像头不可用 · 仅音频监测中"
            self.preview_hint_color = hex_rgb(COLORS["amber"])
        else:
            self.preview_hint = "正在打开摄像头…"
            self.preview_hint_color = hex_rgb(COLORS["muted"])
        self._timeline_start = float(self.controller.media_start_ts or info.get("ts", time.time()))
        self._timeline_end = time.time()
        self.monitor_screen.ids.timeline.start_ts = self._timeline_start
        self.monitor_screen.ids.timeline.end_ts = self._timeline_end
        fg.update_monitor_notification("睡眠监测运行中 · 点击返回查看")
        self._update_remaining_estimate()

    def on_calibration_progress(self, progress: float, remaining: float):
        if self.controller.phase != "calibrating":
            return
        remain = max(0, int(math.ceil(float(remaining))))
        self.status_text = f"环境校准 {remain}s" if remain > 0 else "环境校准完成"
        self.status_color = PALETTE["amber"]
        self.sound_state_text = "当前声学：环境校准中"

    def _refresh_transport_ui_idle(self):
        self.toggle_enabled = True
        self.toggle_btn_text = "开始监测"
        self.toggle_btn_bg = hex_rgb(COLORS["accent"])
        self.toggle_btn_fg = hex_rgb(COLORS["ink"])
        self.status_text = "已停止"
        self.status_color = hex_rgb(COLORS["muted"])
        self._update_mode_badge(self.store.get("default_record_mode", "event"))

    def _request_stop(self, reason: str = "user"):
        if self._stop_in_progress or self.controller.phase == "stopped":
            return
        self._stop_in_progress = True
        self._stop_reason = reason
        self.toggle_enabled = False
        self.toggle_btn_text = "停止中…"
        self.toggle_btn_bg = hex_rgb(COLORS["surface2"])
        self.toggle_btn_fg = hex_rgb(COLORS["muted"])
        if reason == "storage":
            self.status_text = "存储不足 · 正在停止"
            self.status_color = PALETTE["red"]
        else:
            self.status_text = "正在停止…"
            self.status_color = PALETTE["amber"]

        def _worker():
            try:
                self.controller.stop(reason)
            except Exception as exc:
                Clock.schedule_once(lambda _dt: self._on_stop_worker_error(str(exc)), 0)

        self._stop_thread = threading.Thread(target=_worker, name="monitor-stop", daemon=True)
        self._stop_thread.start()

    def _on_stop_worker_error(self, message: str):
        self._stop_in_progress = False
        self._refresh_transport_ui_idle()
        self.show_modal("停止时出现异常", message)

    def on_monitoring_stopped(self, summary: dict):
        self._stop_in_progress = False
        self._stop_thread = None
        reason = summary.get("reason", "user")
        fg.release_wakelock()
        fg.stop_foreground_service()
        self._refresh_transport_ui_idle()
        stats = summary.get("stats") or {}
        self.snore_count = str(stats.get("snore_count", 0))
        self.talk_count = str(stats.get("sleep_talk_count", 0))
        self.turn_count = str(stats.get("turn_count", 0))
        self.elapsed_text = _fmt_hms(summary.get("ended_at", 0) - summary.get("started_at", 0))
        self.sound_state_text = "当前声学：--"
        baseline_count = 0
        date_for_base = summary.get("date")
        if date_for_base:
            try:
                baseline_count = len(self.storage.baseline_clips(self.storage.load_day(date_for_base)))
            except Exception:
                baseline_count = 0
        if baseline_count:
            self.baseline_status_text = f"底稿：已保存 {baseline_count} 段（可回听回看）"
        else:
            self.baseline_status_text = "底稿：本次未产生（时长过短或已关闭）"
        self.preview_hint = "开始监测后显示摄像头预览"
        self.preview_hint_color = hex_rgb(COLORS["muted"])
        self.preview_badge_text = "视频预览"
        self.low_light_text = ""
        mon = self.monitor_screen.ids
        mon.preview.clear()
        self._timeline_end = float(summary.get("ended_at") or time.time())
        self._timeline_events = list(summary.get("events") or [])
        if not self._timeline_start:
            self._timeline_start = float(summary.get("started_at") or self._timeline_end)
        mon.timeline.start_ts = self._timeline_start
        mon.timeline.end_ts = self._timeline_end
        mon.timeline.events = list(self._timeline_events)
        self.refresh_storage_texts()
        self.refresh_engine_notice(self.controller.engine_status)
        self._update_remaining_estimate()
        self.refresh_battery_status()

        date_str = summary.get("date")
        if self.sm.current == "report" and date_str and self.report_screen.date_str == date_str:
            self._reload_report_preserving_focus(date_str)
        elif self.sm.current == "history":
            self.history_screen.refresh()
        if reason == "storage":
            stats_info = self.storage.stats()
            self.show_modal(
                "存储空间不足，已自动停止监测",
                "设备可用空间已低于安全余量，监测已停止并保存已完成的数据。\n\n"
                f"当前可用：{human_bytes(stats_info['free'])}\n"
                "请清理存储空间后重新开始监测。",
            )
        elif summary.get("error"):
            self.show_modal("保存提示", f"停止时部分数据可能未完整保存：\n{summary['error']}")
        elif reason == "user" and not (summary.get("events") or []) and baseline_count:
            self.show_modal(
                "监测已结束",
                "本次未识别到打鼾 / 梦话 / 翻身事件，属于正常情况（安静环境不会误报）。\n\n"
                f"全程底稿已保存 {baseline_count} 段，可在报告页按时间回听回看；"
                "也能导出后自行分析。",
            )

    # ------------------------------------------------------------- 进程回调（UI 线程）
    def on_waveform_update(self, levels):
        try:
            self.monitor_screen.ids.waveform.levels = list(levels)
        except Exception:
            pass

    def on_motion_update(self, ts: float, score: float, threshold: float, samples):
        try:
            curve = self.monitor_screen.ids.motion_curve
            curve.threshold = float(threshold)
            curve.now_ts = float(ts)
            curve.samples = list(samples)
        except Exception:
            pass

    def on_preview_frame(self, rgb):
        try:
            if self.controller.phase not in ("running", "calibrating", "stopping"):
                return
            preview = self.monitor_screen.ids.preview
            preview.set_frame(rgb)
            if self.preview_hint.startswith("正在打开摄像头"):
                self.preview_hint = ""
        except Exception:
            pass

    def on_sound_state(self, label: str, probs: dict):
        mapping = {"silence": "安静", "noise": "环境噪音", "snore": "疑似打鼾", "speech": "人声候选"}
        self._last_sound_label = label
        secs = int(self._audio_seconds or 0.0)
        suffix = f" · 已采集 {secs}s" if secs > 0 else ""
        self.sound_state_text = f"当前声学：{mapping.get(label, label)}{suffix}"

    def on_events_update(self, snapshot, stats: dict):
        now = time.time()
        self.snore_count = str(stats.get("snore_count", 0))
        self.talk_count = str(stats.get("sleep_talk_count", 0))
        self.turn_count = str(stats.get("turn_count", 0))
        self._timeline_events = list(snapshot or [])
        self._timeline_end = max(self._timeline_end, now)
        try:
            timeline = self.monitor_screen.ids.timeline
            timeline.events = list(self._timeline_events)
            timeline.start_ts = self._timeline_start
            timeline.end_ts = self._timeline_end
        except Exception:
            pass

    def on_clip_attached(self, clip: dict, snapshot, date_str):
        if date_str == self.controller.day_date:
            self._timeline_events = list(snapshot or [])
            try:
                self.monitor_screen.ids.timeline.events = list(self._timeline_events)
            except Exception:
                pass
        if self.sm.current == "report" and self.report_screen.day:
            try:
                day = self.storage.load_day(self.report_screen.date_str)
                if day:
                    self.report_screen.refresh_events_only(day)
            except Exception:
                pass

    def on_recorder_error(self, message: str):
        if message in self._reported_errors:
            return
        self._reported_errors.add(message)
        if "No space left" in message or "空间不足" in message:
            self._request_stop("storage")
            return
        self.show_modal(
            "媒体保存提示",
            f"{message}\n\n鼾声/梦话/翻身识别与事件记录仍会继续工作；"
            "可检查 FFmpeg 二进制、可用存储空间或文件权限。",
        )

    def on_timeline_event(self, event_id: str):
        date_str = self.controller.day_date or self._current_report_date()
        self.open_report(date_str, focus_event_id=event_id)

    # ------------------------------------------------------------- 定时刷新
    def _update_remaining_estimate(self, free_bytes=None):
        phase = self.controller.phase
        mode = self.controller.mode if phase in ("starting", "calibrating", "running", "stopping") else self.store.get("default_record_mode", "event")
        try:
            if free_bytes is None:
                free_bytes = self.storage.stats()["free"]
            baseline_on = bool(getattr(self.controller.recorder, "baseline_enabled", False))
            seconds = self.storage.estimated_recording_seconds(mode, free_bytes, baseline_on)
        except Exception:
            free_bytes, seconds = 0, 0
        new_text = _fmt_remaining(seconds, free_bytes)
        if new_text != self.remaining_text:
            self.remaining_text = new_text

    def _tick(self, _dt=0.0):
        if not self._ready:
            return
        phase = self.controller.phase
        if phase in ("calibrating", "running", "starting"):
            now = time.time()
            elapsed = _fmt_hms(now - self.controller.session_started_at)
            if elapsed != self.elapsed_text:
                self.elapsed_text = elapsed
            try:
                free = self.storage.stats()["free"]
            except Exception:
                free = 0
            self._update_remaining_estimate(free)
            baseline_on = bool(getattr(self.controller.recorder, "baseline_enabled", False))
            if not baseline_on:
                self.baseline_status_text = "底稿：已关闭（漏检不保留原始数据）"
            elif phase == "calibrating":
                self.baseline_status_text = "底稿：校准后开始写入"
            else:
                self.baseline_status_text = "底稿：录制中 · 每 5 分钟落盘"
            if phase == "running" and self.controller.media_start_ts is not None and not self._stop_in_progress:
                self._timeline_end = max(self._timeline_end, now)
                try:
                    timeline = self.monitor_screen.ids.timeline
                    if timeline.end_ts != self._timeline_end:
                        timeline.start_ts = self._timeline_start
                        timeline.end_ts = self._timeline_end
                except Exception:
                    pass
            if phase in ("calibrating", "running") and not self._stop_in_progress:
                if self.storage.is_storage_low():
                    self._request_stop("storage")

    # ------------------------------------------------------------- 导航
    def _current_report_date(self):
        return self.report_screen.date_str if hasattr(self, "report_screen") else None

    def _leave_report_if_needed(self, target: str):
        if target != "report" and hasattr(self, "report_screen"):
            self.report_screen.on_hide()

    def open_history(self):
        if not self._ready:
            return
        self._leave_report_if_needed("history")
        self.sm.current = "history"
        self.history_screen.refresh()

    def open_settings(self):
        if not self._ready:
            return
        self._leave_report_if_needed("settings")
        self._sync_settings_screen()
        self.refresh_storage_texts()
        self.refresh_battery_status()
        self.sm.current = "settings"

    def go_monitor(self):
        if not self._ready:
            return
        self._leave_report_if_needed("monitor")
        self.sm.current = "monitor"

    def open_report(self, date_str=None, focus_event_id=None):
        if not self._ready:
            return
        if not date_str:
            if self.controller.day_date:
                date_str = self.controller.day_date
            else:
                summaries = self.storage.list_days(limit=1)
                date_str = summaries[0]["date"] if summaries else local_date_str()
        day = self.storage.load_day(date_str)
        plan = None
        if day is not None:
            if day.get("session_started_at") is None and not day.get("events"):
                day = None
            else:
                plan = self.storage.build_playback_plan(day, focus_event_id=focus_event_id)
                if not focus_event_id and plan.get("focus_event_id"):
                    focus_event_id = plan.get("focus_event_id")
        if self._modal is not None:
            self._close_modal()
        self.sm.current = "report"
        self.report_screen.load(day, plan, focus_event_id=focus_event_id, autoplay=False)

    def _reload_report_preserving_focus(self, date_str: str):
        old_selected = set(self.report_screen.selected_ids)
        old_focus = self.report_screen.focus_event_id
        day = self.storage.load_day(date_str)
        if day is None:
            self.report_screen.load(None, None, None)
            return
        plan = self.storage.build_playback_plan(day, focus_event_id=old_focus)
        self.report_screen.load(day, plan, focus_event_id=old_focus, autoplay=False, preserve_selection=True)
        self.report_screen.selected_ids &= old_selected
        # 重新同步勾选框（load 重建了事件行）
        for eid, cb in self.report_screen.event_widgets.items():
            cb.active = eid in self.report_screen.selected_ids
        self.report_screen._update_selection_ui()

    def report_back(self):
        self.go_monitor()

    # ------------------------------------------------------------- 报告删除
    def delete_selected_events(self):
        screen = self.report_screen
        ids = list(screen.selected_ids)
        date_str = screen.date_str
        if not ids or not date_str:
            self.show_modal("删除选中事件", "请先在事件列表中勾选要删除的事件。")
            return
        if self.controller.phase != "stopped":
            self.show_modal("无法删除", "监测进行中，请先停止监测再删除事件与媒体。")
            return

        def _do_delete():
            try:
                result = self.storage.delete_events(date_str, ids)
            except Exception as exc:
                self.show_modal("删除失败", str(exc))
                return
            self.open_report(date_str)
            self.show_modal(
                "删除完成",
                f"已删除 {result['events']} 条事件及 {result['media']} 个关联音频/视频片段文件。\n"
                "该操作不可恢复。",
            )

        self.show_modal(
            "删除选中事件",
            f"将删除 {len(ids)} 条事件及其关联的音频/视频片段，且不可恢复。",
            button_text="确认删除", on_close=_do_delete, cancel_text="取消",
        )

    # ------------------------------------------------------------- 报告导出
    def _fill_report_summary(self, day: dict):
        summary = self.storage.summarize_day(day, now=time.time())
        self.report_date_text = f"{day.get('date', '')}  {_weekday_cn(day.get('date', ''))}"
        self.report_duration_text = _fmt_duration_cn(summary["duration"])
        self.report_snore_duration_text = _fmt_duration_cn(summary["snore_duration"])
        self.report_talk_count_text = str(summary["sleep_talk_count"])
        self.report_turn_count_text = str(summary["turn_count"])

    def _fill_report_empty_summary(self):
        self.report_date_text = "暂无记录"
        self.report_duration_text = "0分钟"
        self.report_snore_duration_text = "0秒"
        self.report_talk_count_text = "0"
        self.report_turn_count_text = "0"

    def export_report_csv(self):
        if self._exporting or not self.report_screen.date_str:
            return
        date_str = self.report_screen.date_str
        self._run_export("csv", date_str, None)

    def export_report_media(self):
        if self._exporting or not self.report_screen.date_str:
            return
        selected = list(self.report_screen.selected_ids)
        if not selected:
            self.show_modal("导出选中媒体", "请先在事件列表中勾选要导出的事件。")
            return
        self._run_export("media", self.report_screen.date_str, selected)

    def _run_export(self, kind: str, date_str: str, event_ids):
        self._exporting = True
        self.report_export_csv_enabled = False
        self.report_export_media_enabled = False
        self.report_play_enabled = self.report_play_enabled  # 不改动播放状态

        def _worker():
            ok, message = True, ""
            try:
                if kind == "csv":
                    location = self.storage.export_csv(date_str)
                    if str(location).startswith("content://"):
                        message = "已导出事件表到系统「下载/SleepWatcher」目录（sleepwatcher_%s_events.csv）。" % date_str
                    else:
                        message = f"已导出事件表：\n{location}"
                else:
                    results = self.storage.export_media(date_str, event_ids)
                    good = [r for r in results if r.get("ok")]
                    bad = [r for r in results if not r.get("ok")]
                    if not results:
                        ok = False
                        message = "选中事件没有可导出的媒体文件（可能未开启保存媒体、片段仍在编码，或事件无关联片段）。"
                    else:
                        lines = []
                        uri_count = sum(1 for r in good if str(r.get("exported", "")).startswith("content://"))
                        if uri_count:
                            audio_uri = sum(1 for r in good
                                            if r.get("kind") == "audio"
                                            and str(r.get("exported", "")).startswith("content://"))
                            video_uri = uri_count - audio_uri
                            if audio_uri:
                                lines.append(f"已保存 {audio_uri} 个音频片段到系统「下载/SleepWatcher」。")
                            if video_uri:
                                lines.append(f"已保存 {video_uri} 个视频到系统相册 Movies/SleepWatcher。")
                        for r in good:
                            loc = str(r.get("exported", ""))
                            if not loc.startswith("content://"):
                                lines.append(f"已导出：{loc}")
                        for r in bad:
                            lines.append(f"未导出 {r.get('path', '')}：{r.get('error', '未知错误')}")
                        message = "\n".join(lines) if lines else "没有导出任何文件。"
                        ok = bool(good)
            except Exception as exc:
                ok = False
                message = f"导出失败：{exc}"
            Clock.schedule_once(lambda _dt: self._export_done(ok, message), 0)

        threading.Thread(target=_worker, name="export-worker", daemon=True).start()

    def _export_done(self, ok: bool, message: str):
        self._exporting = False
        try:
            self.report_screen._update_selection_ui()
        except Exception:
            pass
        self.show_modal("导出完成" if ok else "导出未完成", message)

    # ------------------------------------------------------------- 历史 / 设置动作
    def cleanup_now(self):
        days = int(self.store.get("auto_clean_days", 14))
        if days <= 0:
            self.show_modal("自动清理已关闭", "当前保留周期为「关闭」。请先选择 3 / 7 / 14 / 30 天的保留周期，再执行清理。")
            return
        removed = self.storage.cleanup_old_days(days)
        self.refresh_storage_texts()
        if self.sm.current == "history":
            self.history_screen.refresh()
        if removed:
            self.show_modal("清理完成", f"已清理 {len(removed)} 个超过 {days} 天的日期目录：\n" + "、".join(removed[:8]))
        else:
            self.show_modal("清理完成", f"没有超过 {days} 天的旧数据需要清理。")

    def _do_auto_cleanup(self):
        try:
            days = int(self.store.get("auto_clean_days", 14))
            if days > 0:
                self.storage.cleanup_old_days(days)
            self.storage.cleanup_tmp()
        except Exception:
            pass

    def open_app_permission_settings(self):
        if fg.open_app_settings():
            return
        self.show_modal("仅 Android 设备需要", "当前运行环境不是 Android，无需设置应用权限与后台保活。")

    def request_ignore_battery(self):
        if fg.request_ignore_battery_optimizations():
            Clock.schedule_once(lambda _dt: self.refresh_battery_status(), 0.8)
            return
        if fg.is_ignoring_battery_optimizations() is None:
            self.battery_status_text = "电池优化：仅 Android 设备需要设置"
            self.show_modal("仅 Android 设备需要", "当前运行环境不是 Android，无需设置电池优化。")
        else:
            self.refresh_battery_status()


if __name__ == "__main__":
    SleepWatcherApp().run()
