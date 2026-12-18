"""存储、配置与导出管理。

目录约定（App 私有目录）::

    <root>/
      preferences.json
      data/
        2026-12-17/
          events.json
          clips/
            clip_0001_snore.webm        # 模式 A
            continuous_173...webm       # 模式 B
      tmp/                              # FFmpeg 编码临时文件
      logs/                             # FFmpeg 日志
      exports/                          # PC / 降级导出目录
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

from audio_player import media_kind, media_mime, wav_duration_seconds
from event_engine import EVENT_META, EVENT_TYPES, event_label, normalize_event

# --------------------------------------------------------------------------- 配置
DEFAULT_CONFIG = {
    "audio_conf_threshold": 0.6,
    "motion_threshold": 12.0,
    "pre_buffer_seconds": 3,
    "min_event_gap_seconds": 2.0,
    "auto_clean_days": 14,
    "enable_speech_transcribe": True,
    "save_media": True,
    "enable_audio": True,
    "enable_video": True,
    "save_video_clips": True,
    "enable_baseline_recording": True,
    "baseline_segment_seconds": 5,
    "enable_sound_activity": True,
    "default_record_mode": "event",
}
CONFIG_KEYS = tuple(DEFAULT_CONFIG.keys())
RECORD_MODES = ("event", "continuous")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# 低于该可用空间时停止监测，避免把设备存储写满
MIN_FREE_BYTES = 80 * 1024 * 1024
# 预估码率：连续录制约 320k 视频 + 32k 音频 + 封装开销；事件模式按约 1/3 占空比
ESTIMATED_KBPS = {"continuous": 420.0, "event": 140.0}
BASELINE_ESTIMATED_KBPS = 286.0  # 全程底稿：WAV 256kbps + AVI 1fps 约 30kbps
VIDEO_BITRATE_KBPS = 320
AUDIO_BITRATE_KBPS = 32


class StorageError(RuntimeError):
    pass


def _parse_bool(value, default=False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on", "y"):
            return True
        if text in ("0", "false", "no", "off", "n"):
            return False
    return default


def _clamp(value, low, high):
    try:
        return max(low, min(high, value))
    except TypeError:
        return low


def sanitize_config(raw: Optional[dict], base: Optional[dict] = None) -> dict:
    """补齐缺失项并把每个配置值限制在合法范围。"""
    result = dict(DEFAULT_CONFIG if base is None else base)
    if not isinstance(raw, dict):
        return result
    if "audio_conf_threshold" in raw:
        try:
            result["audio_conf_threshold"] = round(
                _clamp(float(raw["audio_conf_threshold"]), 0.05, 0.99), 3
            )
        except (TypeError, ValueError):
            pass
    if "motion_threshold" in raw:
        try:
            result["motion_threshold"] = round(
                _clamp(float(raw["motion_threshold"]), 1.0, 60.0), 2
            )
        except (TypeError, ValueError):
            pass
    if "pre_buffer_seconds" in raw:
        try:
            result["pre_buffer_seconds"] = int(_clamp(int(float(raw["pre_buffer_seconds"])), 1, 5))
        except (TypeError, ValueError):
            pass
    if "min_event_gap_seconds" in raw:
        try:
            result["min_event_gap_seconds"] = round(
                _clamp(float(raw["min_event_gap_seconds"]), 0.0, 30.0), 2
            )
        except (TypeError, ValueError):
            pass
    if "auto_clean_days" in raw:
        try:
            days = int(float(raw["auto_clean_days"]))
            if days <= 0:
                result["auto_clean_days"] = 0
            elif days in (3, 7, 14, 30):
                result["auto_clean_days"] = days
            elif base is None:
                result["auto_clean_days"] = max(1, min(3650, days))
            # base 非空（用户设置覆盖）时只接受 UI 提供的档位
        except (TypeError, ValueError):
            pass
    for key in ("enable_speech_transcribe", "save_media", "enable_audio",
                "enable_video", "save_video_clips", "enable_baseline_recording",
                "enable_sound_activity"):
        if key in raw:
            result[key] = _parse_bool(raw[key], result[key])
    if "baseline_segment_seconds" in raw:
        try:
            result["baseline_segment_seconds"] = int(
                _clamp(int(float(raw["baseline_segment_seconds"])), 1, 60)
            )
        except (TypeError, ValueError):
            pass
    if "default_record_mode" in raw:
        mode = str(raw["default_record_mode"]).strip().lower()
        if mode in RECORD_MODES:
            result["default_record_mode"] = mode
    return result


def _load_yaml_fallback(text: str) -> dict:
    """极简的扁平 key: value 解析器，PyYAML 不可用时兜底。"""
    data = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if " #" in value:
            value = value.split(" #", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if value.lower() in ("true", "false"):
            data[key] = value.lower() == "true"
            continue
        try:
            data[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            data[key] = float(value)
            continue
        except ValueError:
            data[key] = value
    return data


def load_config(path) -> dict:
    """读取 config.yaml；任何异常都回退到内置默认值。"""
    config_path = Path(path)
    raw = {}
    if config_path.is_file():
        try:
            text = config_path.read_text(encoding="utf-8")
            try:
                import yaml  # type: ignore

                parsed = yaml.safe_load(text)
                raw = parsed if isinstance(parsed, dict) else {}
            except ImportError:
                raw = _load_yaml_fallback(text)
        except Exception:
            raw = {}
    return sanitize_config(raw)


class ConfigStore:
    """默认配置 + 用户持久化偏好的合并视图。"""

    def __init__(self, config_path, root):
        self.config_path = Path(config_path)
        self.prefs_path = Path(root) / "preferences.json"
        self._lock = threading.RLock()
        self.defaults = load_config(self.config_path)
        self._config = dict(self.defaults)
        self._load_preferences()

    def _load_preferences(self):
        if not self.prefs_path.is_file():
            return
        try:
            raw = json.loads(self.prefs_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(raw, dict):
            self._config = sanitize_config(raw, base=self.defaults)

    @property
    def config(self) -> dict:
        with self._lock:
            return dict(self._config)

    def get(self, key, default=None):
        with self._lock:
            return self._config.get(key, default)

    def update(self, patch: dict, persist: bool = True) -> dict:
        with self._lock:
            merged = dict(self._config)
            merged.update(patch or {})
            self._config = sanitize_config(merged, base=self.defaults)
            if persist:
                self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(self.prefs_path, self._config)
            return dict(self._config)

    def reset(self):
        with self._lock:
            self._config = dict(self.defaults)
            try:
                if self.prefs_path.exists():
                    self.prefs_path.unlink()
            except OSError:
                pass
            return dict(self._config)


# --------------------------------------------------------------------------- 工具
def default_data_root() -> Path:
    """App 私有数据根目录；PC 上默认 ~/.sleepwatcher。"""
    env = os.environ.get("SLEEPWATCHER_DATA_DIR")
    if env:
        return Path(env)
    if os.environ.get("ANDROID_ARGUMENT") or os.environ.get("ANDROID_PRIVATE"):
        private = os.environ.get("ANDROID_PRIVATE")
        if private:
            return Path(private)
        try:
            from android import mActivity  # type: ignore

            return Path(mActivity.getFilesDir().getAbsolutePath())
        except Exception:
            return Path.home() / ".sleepwatcher"
    return Path.home() / ".sleepwatcher"


def local_date_str(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts).strftime("%Y-%m-%d")


def _valid_date_str(value: str) -> bool:
    if not isinstance(value, str) or not DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _safe_float(value, default=None):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def content_values_put(values, key: str, value) -> None:
    """往 Android ContentValues 写值。

    pyjnius 1.7 面对 ContentValues.put 的一堆重载时，不会把 Python int 自动装箱成
    java.lang.Integer，直接传 1 会抛 "No methods ... matching your arguments"。
    这里显式构造 Java 包装对象，失败时再退回原值以兼容其他 pyjnius 版本。
    """
    from jnius import autoclass  # type: ignore

    boxed = value
    if isinstance(value, bool):
        boxed = autoclass("java.lang.Boolean")(value)
    elif isinstance(value, int):
        boxed = autoclass("java.lang.Integer")(value)
    try:
        values.put(key, boxed)
    except Exception:
        values.put(key, value)


def _clip_index_from_name(path: str) -> int:
    match = re.search(r"clip_(\d+)", os.path.basename(path or ""))
    return int(match.group(1)) if match else 0


def human_bytes(num: float) -> str:
    try:
        num = float(num)
    except (TypeError, ValueError):
        return "--"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(num)} B"
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TB"


def format_duration(seconds: float, with_seconds: bool = True) -> str:
    try:
        seconds = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        seconds = 0
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}小时{minutes:02d}分" if not with_seconds else f"{hours}:{minutes:02d}:{secs:02d}"
    if with_seconds:
        return f"{minutes:02d}:{secs:02d}"
    return f"{minutes}分钟"


# --------------------------------------------------------------------------- 存储
class StorageManager:
    def __init__(self, root=None, clock=time.time, export_root=None):
        self.clock = clock
        self.root = Path(root) if root else default_data_root()
        self.data_dir = self.root / "data"
        self.tmp_dir = self.root / "tmp"
        self.logs_dir = self.root / "logs"
        self.fallback_export_dir = self.root / "exports"
        self.export_root = Path(export_root) if export_root else None
        for directory in (self.root, self.data_dir, self.tmp_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------- 日期与路径
    def _day_dir(self, date_str: str) -> Path:
        if not _valid_date_str(date_str):
            raise ValueError(f"invalid date: {date_str!r}")
        return self.data_dir / date_str

    def events_path(self, date_str: str) -> Path:
        return self._day_dir(date_str) / "events.json"

    def clips_dir(self, date_str: str) -> Path:
        path = self._day_dir(date_str) / "clips"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve_media(self, date_str: str, rel_path: str) -> Path:
        """只允许访问当天目录内的相对媒体路径，防目录穿越。"""
        if not rel_path or not isinstance(rel_path, str):
            raise StorageError("empty media path")
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise StorageError("unsafe media path")
        day_dir = self._day_dir(date_str).resolve()
        target = (day_dir / rel).resolve()
        try:
            target.relative_to(day_dir)
        except ValueError as exc:
            raise StorageError("media path escapes day directory") from exc
        return target

    # ------------------------------------------------------------- 读取 / 写入
    def _new_day(self, date_str: str, record_mode: str, started_at: Optional[float]) -> dict:
        now = float(started_at if started_at is not None else self.clock())
        return {
            "schema_version": 1,
            "date": date_str,
            "record_mode": record_mode,
            "session_started_at": now,
            "session_ended_at": None,
            "updated_at": now,
            "next_clip_index": 1,
            "events": [],
            "clips": [],
            "baseline_clips": [],
            "sound_activity": [],
        }

    def _normalize_day(self, raw: dict, date_str: str) -> dict:
        base = self._new_day(date_str, "event", None)
        if not isinstance(raw, dict):
            return base
        base["record_mode"] = raw.get("record_mode") if raw.get("record_mode") in RECORD_MODES else "event"
        started = _safe_float(raw.get("session_started_at"))
        ended = _safe_float(raw.get("session_ended_at"))
        updated = _safe_float(raw.get("updated_at"))
        base["session_started_at"] = started
        base["session_ended_at"] = ended
        base["updated_at"] = updated if updated is not None else (started or self.clock())
        base["events"] = []
        seen_ids = set()
        for item in raw.get("events") or []:
            ev = normalize_event(item)
            if ev is None or ev["id"] in seen_ids:
                continue
            seen_ids.add(ev["id"])
            base["events"].append(ev)
        base["events"].sort(key=lambda e: (e["start_ts"], e["id"]))
        clips = []
        for item in raw.get("clips") or []:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                continue
            clip = {
                "path": item["path"],
                "kind": "continuous" if item.get("kind") == "continuous" else "clip",
                "start_ts": _safe_float(item.get("start_ts")),
                "end_ts": _safe_float(item.get("end_ts")),
                "size_bytes": int(item.get("size_bytes") or 0),
            }
            if item.get("event_id"):
                clip["event_id"] = str(item["event_id"])
            clips.append(clip)
        base["clips"] = clips
        base["baseline_clips"] = []
        for item in raw.get("baseline_clips") or []:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                continue
            kind = item.get("kind")
            if kind not in ("baseline_audio", "baseline_video"):
                continue
            base["baseline_clips"].append({
                "path": item["path"],
                "kind": kind,
                "start_ts": _safe_float(item.get("start_ts")),
                "end_ts": _safe_float(item.get("end_ts")),
                "size_bytes": int(item.get("size_bytes") or 0),
            })
        base["baseline_clips"].sort(key=lambda c: (c.get("start_ts") or 0.0, c["path"]))
        base["sound_activity"] = []
        seen_sa = set()
        for item in raw.get("sound_activity") or []:
            if not isinstance(item, dict):
                continue
            start = _safe_float(item.get("start_ts"))
            end = _safe_float(item.get("end_ts"))
            if start is None or end is None or end <= start:
                continue
            key = (round(start, 3), round(end, 3))
            if key in seen_sa:
                continue
            seen_sa.add(key)
            base["sound_activity"].append({
                "id": str(item.get("id") or f"sa_{int(start*1000)}"),
                "start_ts": start,
                "end_ts": end,
                "peak": _clamp(float(item.get("peak") or 0.0), 0.0, 1.0),
                "label": str(item.get("label") or "noise"),
                "confidence": _clamp(float(item.get("confidence") or 0.0), 0.0, 1.0),
                "windows": max(0, int(item.get("windows") or 0)),
            })
        base["sound_activity"].sort(key=lambda a: (a["start_ts"], a["id"]))
        derived_next = 1
        for clip in clips:
            derived_next = max(derived_next, _clip_index_from_name(clip["path"]) + 1)
        try:
            stored_next = int(raw.get("next_clip_index") or 1)
        except (TypeError, ValueError):
            stored_next = 1
        base["next_clip_index"] = max(1, stored_next, derived_next)
        # 自愈：异步片段编码与会话结束之间可能出现「WAV 已落盘、clips 已登记，
        # 但事件 media_path 仍是 null」的竞态；以 clips[].event_id 为准补回关联，
        # 保证报告页能回放、导出能找到文件，且不额外触发写盘。
        clips_by_event: dict = {}
        for c in clips:
            eid = c.get("event_id")
            if not eid or not c.get("path"):
                continue
            # .avi 是独立的 MJPEG 视频片段，其它（.wav/.webm）是主片段
            field = "video_media_path" if str(c["path"]).lower().endswith(".avi") else "media_path"
            clips_by_event.setdefault((eid, field), c)
        for ev in base["events"]:
            for field in ("media_path", "video_media_path"):
                if ev.get(field):
                    continue
                clip = clips_by_event.get((ev["id"], field))
                if clip is None or not clip.get("path"):
                    continue
                try:
                    media = self._day_dir(date_str) / clip["path"]
                    if not media.is_file() or media.stat().st_size == 0:
                        continue
                except (OSError, ValueError):
                    continue
                ev[field] = clip["path"]
                if field == "media_path":
                    if clip.get("start_ts") is not None:
                        ev["clip_start_ts"] = float(clip["start_ts"])
                    if clip.get("end_ts") is not None:
                        ev["clip_end_ts"] = float(clip["end_ts"])
        return base

    def load_day(self, date_str: str) -> Optional[dict]:
        if not _valid_date_str(date_str):
            return None
        path = self.events_path(date_str)
        if not path.is_file():
            return None
        with self._lock:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                # 损坏的元数据不阻塞新会话：重命名保留现场，返回 None
                try:
                    path.replace(path.with_name(f"events.corrupt.{int(self.clock())}.json"))
                except OSError:
                    pass
                return None
            return self._normalize_day(raw, date_str)

    def save_day(self, day: dict) -> None:
        date_str = day.get("date")
        if not _valid_date_str(date_str or ""):
            raise ValueError("day dict missing valid date")
        path = self.events_path(date_str)
        with self._lock:
            day = self._normalize_day(day, date_str)
            day["updated_at"] = float(self.clock())
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(path, day)

    def _require_day(self, date_str: str) -> dict:
        day = self.load_day(date_str)
        if day is None:
            raise StorageError(f"day not found: {date_str}")
        return day

    # ------------------------------------------------------------- 会话
    def start_session(self, record_mode: str, started_at: Optional[float] = None, date_str: Optional[str] = None) -> dict:
        if record_mode not in RECORD_MODES:
            raise ValueError(f"invalid record_mode: {record_mode}")
        ts = float(started_at if started_at is not None else self.clock())
        if date_str is None:
            date_str = local_date_str(ts)
        with self._lock:
            day = self.load_day(date_str) or self._new_day(date_str, record_mode, ts)
            day["record_mode"] = record_mode
            day["session_started_at"] = ts
            day["session_ended_at"] = None
            day["updated_at"] = ts
            self.save_day(day)
            return self.load_day(date_str)

    def finish_session(self, date_str: str, ended_at: Optional[float] = None, continuous_clip: Optional[dict] = None) -> Optional[dict]:
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                return None
            day["session_ended_at"] = float(ended_at if ended_at is not None else self.clock())
            if continuous_clip:
                self._merge_clip(day, continuous_clip)
            self.save_day(day)
            return self.load_day(date_str)

    def _merge_clip(self, day: dict, clip: dict) -> None:
        path = clip.get("path")
        if not isinstance(path, str):
            return
        normalized = {
            "path": path,
            "kind": "continuous" if clip.get("kind") == "continuous" else "clip",
            "start_ts": _safe_float(clip.get("start_ts")),
            "end_ts": _safe_float(clip.get("end_ts")),
            "size_bytes": int(clip.get("size_bytes") or 0),
        }
        if clip.get("event_id"):
            normalized["event_id"] = str(clip["event_id"])
        day["clips"] = [c for c in day.get("clips", []) if c.get("path") != path]
        day["clips"].append(normalized)

    def delete_events(self, date_str: str, event_ids: Iterable[str]) -> dict:
        """删除选中事件及其关联媒体（含 clips 索引），监测进行中禁止操作。"""
        ids = {str(x) for x in event_ids}
        if not ids:
            return {"events": 0, "media": 0}
        with self._lock:
            day = self._require_day(date_str)
            if day.get("session_started_at") is not None and day.get("session_ended_at") is None:
                raise StorageError("监测进行中，停止监测后才能删除")
            events = day.get("events") or []
            kept = [e for e in events if e["id"] not in ids]
            removed_events = len(events) - len(kept)
            if not removed_events:
                return {"events": 0, "media": 0}
            paths = set()
            for ev in events:
                if ev["id"] not in ids:
                    continue
                for field in ("media_path", "video_media_path"):
                    if ev.get(field):
                        paths.add(ev[field])
            for clip in day.get("clips") or []:
                if clip.get("event_id") in ids and clip.get("path"):
                    paths.add(clip["path"])
            day["events"] = kept
            day["clips"] = [c for c in (day.get("clips") or []) if c.get("path") not in paths]
            removed_media = 0
            for rel in paths:
                try:
                    target = self.resolve_media(date_str, rel)
                    if target.is_file():
                        target.unlink()
                        removed_media += 1
                except (OSError, ValueError, StorageError):
                    pass
            day["updated_at"] = self.clock()
            self.save_day(day)
            return {"events": removed_events, "media": removed_media}

    def upsert_sound_activity(self, date_str: str, item: dict) -> dict:
        """登记一段声音活动（有声音但未形成事件的时间窗口）。

        以 (start_ts, end_ts) 去重；同一区间重复提交时合并峰值，避免重复刷屏。
        """
        if not isinstance(item, dict):
            raise ValueError("invalid sound activity")
        start = _safe_float(item.get("start_ts"))
        end = _safe_float(item.get("end_ts"))
        if start is None or end is None or end <= start:
            raise ValueError("invalid sound activity time range")
        clean = {
            "id": str(item.get("id") or f"sa_{int(start*1000)}"),
            "start_ts": start,
            "end_ts": end,
            "peak": _clamp(float(item.get("peak") or 0.0), 0.0, 1.0),
            "label": str(item.get("label") or "noise"),
            "confidence": _clamp(float(item.get("confidence") or 0.0), 0.0, 1.0),
            "windows": max(0, int(item.get("windows") or 0)),
        }
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                raise StorageError(f"day not found: {date_str}")
            items = day.setdefault("sound_activity", [])
            for old in items:
                if abs(float(old.get("start_ts") or 0) - start) < 0.01 and \
                   abs(float(old.get("end_ts") or 0) - end) < 0.01:
                    old["peak"] = max(float(old.get("peak") or 0), clean["peak"])
                    old["windows"] = max(int(old.get("windows") or 0), clean["windows"])
                    self.save_day(day)
                    return old
            items.append(clean)
            items.sort(key=lambda a: (a["start_ts"], a["id"]))
            self.save_day(day)
            return clean

    def sound_activities(self, day: dict) -> list[dict]:
        """返回按时间排序的声音活动（只读副本）。"""
        items = (day or {}).get("sound_activity") or []
        return [dict(a) for a in sorted(items, key=lambda a: (a.get("start_ts") or 0.0, a.get("id", "")))]

    def upsert_event(self, date_str: str, event: dict) -> dict:
        ev = normalize_event(event)
        if ev is None:
            raise ValueError("invalid event")
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                raise StorageError(f"day not found: {date_str}")
            replaced = False
            for index, old in enumerate(day["events"]):
                if old["id"] == ev["id"]:
                    day["events"][index] = ev
                    replaced = True
                    break
            if not replaced:
                day["events"].append(ev)
            day["events"].sort(key=lambda e: (e["start_ts"], e["id"]))
            self.save_day(day)
            return ev

    def update_event(self, date_str: str, event_id: str, patch: dict) -> Optional[dict]:
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                return None
            for index, old in enumerate(day["events"]):
                if old["id"] == event_id:
                    merged = dict(old)
                    merged.update(patch or {})
                    merged["id"] = event_id
                    clean = normalize_event(merged)
                    if clean is None:
                        return None
                    day["events"][index] = clean
                    day["events"].sort(key=lambda e: (e["start_ts"], e["id"]))
                    self.save_day(day)
                    return clean
            return None

    def attach_clip(self, date_str: str, event_id: Optional[str], clip: dict,
                   field: str = "media_path") -> Optional[dict]:
        """登记片段，并在事件存在时回填指定媒体字段 / clip_start_ts。

        field="media_path" 用于音频/主片段，"video_media_path" 用于独立的视频片段。
        """
        rel_path = clip.get("path")
        if not isinstance(rel_path, str):
            return None
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                return None
            self._merge_clip(day, {**clip, "event_id": event_id} if event_id else clip)
            updated_event = None
            if event_id:
                for index, old in enumerate(day["events"]):
                    if old["id"] == event_id:
                        old = dict(old)
                        old[field] = rel_path
                        # 时间轴基准只由主片段（音频/音视频）决定，视频片段不覆盖
                        if field == "media_path":
                            if clip.get("start_ts") is not None:
                                old["clip_start_ts"] = float(clip["start_ts"])
                            if clip.get("end_ts") is not None:
                                old["clip_end_ts"] = float(clip["end_ts"])
                        clean = normalize_event(old)
                        if clean:
                            clean["id"] = event_id
                            day["events"][index] = clean
                            day["events"].sort(key=lambda e: (e["start_ts"], e["id"]))
                            updated_event = clean
                        break
            self.save_day(day)
            return updated_event

    def attach_baseline_clip(self, date_str: str, clip: dict) -> Optional[dict]:
        """登记一段全程底稿（与事件切片分离，删除事件时不受影响）。"""
        path = clip.get("path")
        if not isinstance(path, str) or clip.get("kind") not in ("baseline_audio", "baseline_video"):
            return None
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                return None
            base = day.setdefault("baseline_clips", [])
            clean = {
                "path": path,
                "kind": clip["kind"],
                "start_ts": _safe_float(clip.get("start_ts")),
                "end_ts": _safe_float(clip.get("end_ts")),
                "size_bytes": int(clip.get("size_bytes") or 0),
            }
            base = [c for c in base if c.get("path") != path]
            base.append(clean)
            base.sort(key=lambda c: (c.get("start_ts") or 0.0, c["path"]))
            day["baseline_clips"] = base
            day["updated_at"] = self.clock()
            self.save_day(day)
            return clean

    def baseline_clips(self, day: dict) -> list[dict]:
        """返回按开始时间排序的底稿片段（只读副本）。"""
        items = (day or {}).get("baseline_clips") or []
        return [dict(c) for c in sorted(items, key=lambda c: (c.get("start_ts") or 0.0, c.get("path", "")))]

    def reserve_clip_path(self, date_str: str, prefix: str = "clip", event_type: str = "", ext: str = "webm"):
        """为片段分配唯一相对路径，并持久化递增序号。"""
        with self._lock:
            day = self.load_day(date_str)
            if day is None:
                day = self._new_day(date_str, "event", None)
            clips_dir = self.clips_dir(date_str)
            while True:
                index = int(day.get("next_clip_index") or 1)
                day["next_clip_index"] = index + 1
                suffix = f"_{event_type}" if event_type else ""
                filename = f"{prefix}_{index:04d}{suffix}.{ext}"
                rel = f"clips/{filename}"
                abs_path = clips_dir / filename
                if not abs_path.exists() and all(c.get("path") != rel for c in day.get("clips", [])):
                    break
            self.save_day(day)
            return rel, abs_path

    def reserve_continuous_path(self, date_str: str, started_at: float, ext: str = "webm"):
        """为连续录制分配路径；ext 供无 FFmpeg 时的 WAV 降级使用。"""
        suffix = f".{ext}"
        name = f"continuous_{int(started_at * 1000)}{suffix}"
        with self._lock:
            for attempt in range(10):
                candidate = name if attempt == 0 else name.replace(suffix, f"_{attempt}{suffix}")
                rel = f"clips/{candidate}"
                day = self.load_day(date_str)
                existing = {c.get("path") for c in (day or {}).get("clips", [])}
                abs_path = self.clips_dir(date_str) / candidate
                if rel not in existing and not abs_path.exists():
                    return rel, abs_path
            rel = f"clips/continuous_{int(started_at * 1000)}_{uuid.uuid4().hex[:6]}{suffix}"
            return rel, self.clips_dir(date_str) / os.path.basename(rel)

    # ------------------------------------------------------------- 汇总 / 历史
    def summarize_day(self, day: dict, now: Optional[float] = None) -> dict:
        events = day.get("events") or []
        counts = {t: 0 for t in EVENT_TYPES}
        durations = {t: 0.0 for t in EVENT_TYPES}
        for ev in events:
            etype = ev.get("type")
            if etype in counts:
                counts[etype] += 1
                durations[etype] += max(0.0, ev.get("end_ts", 0) - ev.get("start_ts", 0))
        started = _safe_float(day.get("session_started_at"))
        ended = _safe_float(day.get("session_ended_at"))
        if started is None:
            duration = 0.0
        else:
            end_ref = ended if ended is not None else (now if now is not None else self.clock())
            duration = max(0.0, end_ref - started)
        clips = day.get("clips") or []
        active = started is not None and ended is None
        return {
            "date": day.get("date"),
            "record_mode": day.get("record_mode", "event"),
            "session_started_at": started,
            "session_ended_at": ended,
            "active": active,
            "duration": duration,
            "total_events": len(events),
            "snore_count": counts["snore"],
            "sleep_talk_count": counts["sleep_talk"],
            "turn_count": counts["turn"],
            "snore_duration": durations["snore"],
            "sleep_talk_duration": durations["sleep_talk"],
            "turn_duration": durations["turn"],
            "clip_count": len(clips),
            "has_media": any((self._day_dir(day["date"]) / c["path"]).is_file() for c in clips if c.get("path")),
            "updated_at": day.get("updated_at"),
        }

    def list_days(self, limit: Optional[int] = None) -> list[dict]:
        summaries = []
        now = self.clock()
        if self.data_dir.is_dir():
            for entry in sorted(self.data_dir.iterdir(), key=lambda p: p.name, reverse=True):
                if not entry.is_dir() or not _valid_date_str(entry.name):
                    continue
                day = self.load_day(entry.name)
                if day is None or day.get("session_started_at") is None:
                    continue
                summaries.append(self.summarize_day(day, now=now))
                if limit is not None and len(summaries) >= limit:
                    break
        return summaries

    def weekly_trend(self, end_date: Optional[str] = None) -> dict:
        """最近 7 个自然日（含 end_date）的打鼾/翻身频次。"""
        if end_date is None:
            end_date = local_date_str(self.clock())
        try:
            end = datetime.strptime(end_date, "%Y-%m-%d").date()
        except ValueError:
            end = datetime.fromtimestamp(self.clock()).date()
        dates = [(end - timedelta(days=offset)) for offset in range(6, -1, -1)]
        weekdays = "一二三四五六日"
        labels, snore, turn = [], [], []
        for day_date in dates:
            date_str = day_date.strftime("%Y-%m-%d")
            day = self.load_day(date_str)
            counts = {"snore": 0, "turn": 0}
            if day:
                for ev in day.get("events", []):
                    if ev.get("type") in counts:
                        counts[ev["type"]] += 1
            labels.append(f"{day_date.month}/{day_date.day} 周{weekdays[day_date.weekday()]}")
            snore.append(counts["snore"])
            turn.append(counts["turn"])
        return {"dates": [d.strftime("%Y-%m-%d") for d in dates], "labels": labels, "snore_counts": snore, "turn_counts": turn}

    # ------------------------------------------------------------- 清理 / 容量
    def cleanup_old_days(self, retention_days: int, now: Optional[float] = None) -> list[str]:
        """删除严格早于 cutoff 日期（保留 N 天）的日期目录，返回被删日期列表。"""
        try:
            retention_days = int(retention_days)
        except (TypeError, ValueError):
            return []
        if retention_days <= 0:
            return []
        now_ts = float(now if now is not None else self.clock())
        cutoff = (datetime.fromtimestamp(now_ts) - timedelta(days=retention_days)).date()
        removed = []
        with self._lock:
            if not self.data_dir.is_dir():
                return removed
            # 按日期名排序遍历，保证返回值顺序与文件系统实现（ext4/NTFS）无关
            for entry in sorted(self.data_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or not _valid_date_str(entry.name):
                    continue
                try:
                    folder_date = datetime.strptime(entry.name, "%Y-%m-%d").date()
                except ValueError:
                    continue
                if folder_date >= cutoff:
                    continue
                try:
                    shutil.rmtree(entry)
                    removed.append(entry.name)
                except OSError:
                    continue
        return sorted(removed)

    def stats(self) -> dict:
        app_used = 0
        day_count = 0
        if self.data_dir.is_dir():
            for dirpath, _dirnames, filenames in os.walk(self.data_dir):
                for filename in filenames:
                    try:
                        app_used += os.path.getsize(os.path.join(dirpath, filename))
                    except OSError:
                        pass
            day_count = sum(1 for p in self.data_dir.iterdir() if p.is_dir() and _valid_date_str(p.name))
        try:
            usage = shutil.disk_usage(self.root)
            total, free = usage.total, usage.free
        except OSError:
            total, free = 0, 0
        return {
            "app_used": app_used,
            "total": total,
            "free": free,
            "device_used": max(0, total - free),
            "day_count": day_count,
            "reserve": MIN_FREE_BYTES,
        }

    def estimated_recording_seconds(self, mode: str = "event", free_bytes: Optional[float] = None,
                                    baseline_enabled: bool = False) -> float:
        if free_bytes is None:
            free_bytes = self.stats()["free"]
        usable = max(0.0, float(free_bytes) - MIN_FREE_BYTES)
        kbps = ESTIMATED_KBPS.get(mode, ESTIMATED_KBPS["event"])
        # 全程底稿与事件/连续录制并行写盘：WAV 16kHz/单声道/PCM16 ≈ 256kbps，
        # AVI 1fps 抽帧 ≈ 30kbps。真机实测每段 5 分钟约 9.6MB，与 286kbps 吻合。
        if baseline_enabled:
            kbps += BASELINE_ESTIMATED_KBPS
        return usable / max(1.0, kbps * 1000.0 / 8.0)

    def is_storage_low(self) -> bool:
        """可用空间低于安全余量，或无法读取磁盘信息时返回 True 之外的情况。"""
        free = self.stats()["free"]
        if free <= 0:
            return False  # 桌面上磁盘信息不可用时不误停
        return free <= MIN_FREE_BYTES

    def cleanup_tmp(self, older_than_seconds: float = 6 * 3600) -> None:
        """清理异常退出遗留的临时文件，不触碰正在写入的近期文件。"""
        now = self.clock()
        if not self.tmp_dir.is_dir():
            return
        for entry in self.tmp_dir.iterdir():
            try:
                if entry.is_file() and now - entry.stat().st_mtime > older_than_seconds:
                    entry.unlink()
            except OSError:
                continue

    # ------------------------------------------------------------- 导出
    def _desktop_export_dir(self) -> Path:
        if self.export_root is not None:
            self.export_root.mkdir(parents=True, exist_ok=True)
            return self.export_root
        candidate = Path.home() / "Downloads" / "SleepWatcher"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".probe_{uuid.uuid4().hex[:6]}"
            probe.write_bytes(b"")
            probe.unlink()
            return candidate
        except OSError:
            self.fallback_export_dir.mkdir(parents=True, exist_ok=True)
            return self.fallback_export_dir

    @staticmethod
    def _is_android() -> bool:
        return bool(os.environ.get("ANDROID_ARGUMENT") or os.environ.get("ANDROID_PRIVATE"))

    def _publish_android(self, local_path: Path, filename: str, mime: str, is_video: bool) -> str:
        """Android 10+ 通过 MediaStore 写入公共目录；旧系统直接写公共目录。"""
        from jnius import autoclass, cast  # type: ignore
        from android import mActivity  # type: ignore

        resolver = mActivity.getContentResolver()
        SDK_INT = autoclass("android.os.Build$VERSION").SDK_INT
        if SDK_INT >= 29:
            MediaStore = autoclass("android.provider.MediaStore")
            ContentValues = autoclass("android.content.ContentValues")
            if is_video:
                collection = autoclass("android.provider.MediaStore$Video$Media").EXTERNAL_CONTENT_URI
                relative_dir = "Movies/SleepWatcher"
            else:
                collection = autoclass("android.provider.MediaStore$Downloads").EXTERNAL_CONTENT_URI
                relative_dir = "Download/SleepWatcher"
            values = ContentValues()
            content_values_put(values, "_display_name", filename)
            content_values_put(values, "mime_type", mime)
            content_values_put(values, "relative_path", relative_dir)
            content_values_put(values, "is_pending", 1)
            uri = resolver.insert(collection, values)
            if uri is None:
                raise StorageError("MediaStore insert failed")
            try:
                self._copy_to_uri(resolver, uri, local_path)
                values.clear()
                content_values_put(values, "is_pending", 0)
                resolver.update(uri, values, None, None)
            except Exception:
                try:
                    resolver.delete(uri, None, None)
                except Exception:
                    pass
                raise
            try:
                from jnius import cast as _cast  # type: ignore

                return str(uri.toString())
            except Exception:
                return "content://media (SleepWatcher)"

        # Android 9 及以下：直接写公共目录（需 WRITE_EXTERNAL_STORAGE）
        Environment = autoclass("android.os.Environment")
        File = autoclass("java.io.File")
        if is_video:
            public_dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES)
        else:
            public_dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        target_dir = File(public_dir.getAbsolutePath(), "SleepWatcher")
        target_dir.mkdirs()
        target = File(target_dir, filename)
        self._copy_to_java_file(local_path, target)
        return str(target.getAbsolutePath())

    @staticmethod
    def _copy_to_uri(resolver, uri, local_path: Path) -> None:
        from jnius import autoclass, cast  # type: ignore

        pfd = resolver.openFileDescriptor(uri, "w")
        if pfd is None:
            raise StorageError("cannot open output uri")
        FileOutputStream = autoclass("java.io.FileOutputStream")
        FileInputStream = autoclass("java.io.FileInputStream")
        out_stream = FileOutputStream(pfd.getFileDescriptor())
        in_stream = None
        try:
            in_stream = FileInputStream(str(local_path))
            in_ch = in_stream.getChannel()
            out_ch = out_stream.getChannel()
            size = in_ch.size()
            position = 0
            while position < size:
                moved = in_ch.transferTo(position, size - position, out_ch)
                if moved <= 0:
                    break
                position += moved
            out_ch.force(True)
        finally:
            try:
                if in_stream is not None:
                    in_stream.close()
            except Exception:
                pass
            for closable in (out_stream, pfd):
                try:
                    closable.close()
                except Exception:
                    pass

    def _publish_mediastore(self, local_path: Path, filename: str, mime: str, is_video: bool) -> str:
        """把本地文件发布到系统相册/下载目录。"""
        if self._is_android():
            return self._publish_android(local_path, filename, mime, is_video)
        target_dir = self._desktop_export_dir()
        target = target_dir / filename
        if target.exists():
            target = target_dir / f"{target.stem}_{int(time.time())}{target.suffix}"
        shutil.copy2(local_path, target)
        return str(target)

    def export_csv(self, date_str: str) -> str:
        with self._lock:
            day = self._require_day(date_str)
        rows = sorted(day.get("events", []), key=lambda e: (e["start_ts"], e["id"]))
        filename = f"sleepwatcher_{date_str}_events.csv"
        local_path = self.tmp_dir / f"{uuid.uuid4().hex}_{filename}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "date", "category", "event_id", "type", "label", "start_time", "end_time",
                "start_ts", "end_ts", "duration_seconds", "confidence",
                "transcript", "media_path",
            ])
            for ev in rows:
                writer.writerow([
                    date_str,
                    "event",
                    ev["id"],
                    ev["type"],
                    event_label(ev["type"]),
                    datetime.fromtimestamp(ev["start_ts"]).isoformat(timespec="milliseconds"),
                    datetime.fromtimestamp(ev["end_ts"]).isoformat(timespec="milliseconds"),
                    f"{ev['start_ts']:.3f}",
                    f"{ev['end_ts']:.3f}",
                    f"{max(0.0, ev['end_ts'] - ev['start_ts']):.3f}",
                    f"{ev.get('confidence', 0.0):.3f}",
                    ev.get("transcript", ""),
                    ev.get("media_path") or "",
                ])
            # 声音活动：有声音但未形成事件，单独一行类别，便于离线分析
            for activity in self.sound_activities(day):
                writer.writerow([
                    date_str,
                    "sound_activity",
                    activity.get("id", ""),
                    "sound",
                    "声音活动（未识别成事件）",
                    datetime.fromtimestamp(activity["start_ts"]).isoformat(timespec="milliseconds"),
                    datetime.fromtimestamp(activity["end_ts"]).isoformat(timespec="milliseconds"),
                    f"{activity['start_ts']:.3f}",
                    f"{activity['end_ts']:.3f}",
                    f"{max(0.0, activity['end_ts'] - activity['start_ts']):.3f}",
                    f"{activity.get('confidence', 0.0):.3f}",
                    f"peak={activity.get('peak', 0.0):.3f}",
                    "",
                ])
        try:
            location = self._publish_mediastore(local_path, filename, "text/csv", is_video=False)
        except Exception:
            # MediaStore 失败时至少保证用户能在 App 私有导出目录拿到文件
            fallback = self.fallback_export_dir / filename
            fallback.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, fallback)
            location = str(fallback)
        finally:
            try:
                local_path.unlink()
            except OSError:
                pass
        return location

    def export_media(self, date_str: str, event_ids: Optional[Iterable[str]] = None) -> list[dict]:
        """导出选中事件关联的媒体（同一文件只导出一次）。"""
        with self._lock:
            day = self._require_day(date_str)
        events = day.get("events", [])
        selected = set(event_ids) if event_ids is not None else None
        rel_paths = []
        for ev in events:
            if selected is not None and ev["id"] not in selected:
                continue
            for field in ("media_path", "video_media_path"):
                rel = ev.get(field)
                if rel and rel not in rel_paths:
                    rel_paths.append(rel)
        # 模式 B：事件本身不绑定独立片段，只要选中了事件就导出整夜连续文件
        continuous = [c for c in day.get("clips", []) if c.get("kind") == "continuous"]
        selected_any = selected is None or any(ev["id"] in selected for ev in events)
        if continuous and selected_any:
            for clip in continuous:
                if clip["path"] not in rel_paths and any(
                    ev["id"] in (selected if selected is not None else {e["id"] for e in events})
                    for ev in events
                ):
                    rel_paths.append(clip["path"])

        results = []
        for rel in rel_paths:
            try:
                abs_path = self.resolve_media(date_str, rel)
                if not abs_path.is_file() or abs_path.stat().st_size == 0:
                    results.append({"path": rel, "ok": False, "error": "媒体文件不存在或为空"})
                    continue
                filename = f"SleepWatcher_{date_str}_{abs_path.name}"
                # WAV 是纯音频：必须用 audio/* mime 并写入下载目录，不能被当成视频塞进相册
                kind = media_kind(rel)
                location = self._publish_mediastore(
                    abs_path, filename, media_mime(rel), is_video=(kind == "video")
                )
                results.append({"path": rel, "ok": True, "exported": location, "kind": kind})
            except Exception as exc:  # 单个失败不影响其他文件
                results.append({"path": rel, "ok": False, "error": str(exc)})
        return results

    # ------------------------------------------------------------- 回放计划
    def build_playback_plan(self, day: dict, focus_event_id: Optional[str] = None,
                          media_field: str = "media_path") -> dict:
        """生成 UI 播放器所需的轨道 / 起点 / 标记信息（不依赖 Kivy）。

        media_field="video_media_path" 时按事件的独立视频片段生成计划。
        """
        date_str = day.get("date")
        events = day.get("events") or []
        clips = day.get("clips") or []
        mode = day.get("record_mode", "event")
        active = day.get("session_started_at") is not None and day.get("session_ended_at") is None
        focus = next((e for e in events if e["id"] == focus_event_id), None) if focus_event_id else None

        def marker(event: dict, base_ts: float, duration: float) -> dict:
            offset = max(0.0, min(duration, event["start_ts"] - base_ts)) if duration > 0 else 0.0
            return {
                "event_id": event["id"],
                "type": event["type"],
                "label": event_label(event["type"]),
                "offset_seconds": offset,
                "end_offset_seconds": max(offset, min(duration, event["end_ts"] - base_ts)) if duration > 0 else offset,
                "fraction": (offset / duration) if duration > 0 else 0.0,
            }

        plan = {
            "date": date_str,
            "mode": mode,
            "available": False,
            "recording": active,
            "reason": "",
            "media_path": None,
            "media_field": media_field,
            "media_kind": "video",
            "abs_path": None,
            "base_ts": None,
            "duration": 0.0,
            "markers": [],
            "focus_event_id": focus["id"] if focus else focus_event_id,
            "play_start_seconds": 0.0,
            "event": focus,
        }

        if active:
            plan["reason"] = "session_active"
            return plan

        if mode == "continuous":
            continuous = [c for c in clips if c.get("kind") == "continuous"]
            if not continuous:
                plan["reason"] = "no_media"
                return plan
            clip = continuous[-1]
            base_ts = clip.get("start_ts")
            if base_ts is None:
                base_ts = day.get("session_started_at") or (min((e["start_ts"] for e in events), default=0.0))
            end_ts = clip.get("end_ts") or day.get("session_ended_at")
            duration = max(0.1, (end_ts - base_ts)) if base_ts is not None and end_ts is not None else 0.0
            markers = [marker(ev, base_ts, duration) for ev in sorted(events, key=lambda e: e["start_ts"])]
            # 声音活动：有声音但未形成事件的时间点，用琥珀竖线标记，点击跳到底稿对应位置
            for activity in self.sound_activities(day):
                offset = max(0.0, min(duration, float(activity["start_ts"]) - base_ts))
                markers.append({
                    "event_id": activity.get("id") or f"sa_{int(activity['start_ts']*1000)}",
                    "type": "sound",
                    "label": "声音活动",
                    "offset_seconds": offset,
                    "end_offset_seconds": max(
                        offset, min(duration, float(activity["end_ts"]) - base_ts)
                    ),
                    "fraction": (offset / duration) if duration > 0 else 0.0,
                })
            markers.sort(key=lambda m: m["offset_seconds"])
            plan.update({
                "media_path": clip["path"],
                "base_ts": base_ts,
                "duration": duration,
                "markers": markers,
                "media_kind": media_kind(clip["path"]),
            })
            if focus:
                plan["play_start_seconds"] = max(0.0, min(duration, focus["start_ts"] - base_ts))
            if not focus and markers:
                first = next((ev for ev in sorted(events, key=lambda e: e["start_ts"])), None)
                plan["focus_event_id"] = first["id"] if first else None
                plan["event"] = first
            elif not focus and events:
                first = events[0]
                plan["focus_event_id"] = first["id"]
                plan["event"] = first
        else:
            if focus is None:
                candidates = sorted([e for e in events if e.get(media_field)], key=lambda e: e["start_ts"])
                if not candidates:
                    candidates = sorted([e for e in events if e.get("type")], key=lambda e: e["start_ts"])
                focus = candidates[0] if candidates else None
                plan["event"] = focus
                plan["focus_event_id"] = focus["id"] if focus else None
            if focus is None or not focus.get(media_field):
                plan["reason"] = "no_media"
                return plan
            clip = next((c for c in clips if c.get("path") == focus[media_field]), None)
            base_ts = None
            end_ts = None
            if clip:
                base_ts = clip.get("start_ts")
                end_ts = clip.get("end_ts")
            if base_ts is None:
                base_ts = focus.get("clip_start_ts") if focus.get("clip_start_ts") is not None else focus["start_ts"]
            if end_ts is None:
                end_ts = focus.get("clip_end_ts") if focus.get("clip_end_ts") is not None else focus["end_ts"]
            duration = max(0.1, (end_ts or base_ts) - base_ts)
            same_media = [e for e in events if e.get(media_field) == focus[media_field]]
            markers = [marker(ev, base_ts, duration) for ev in sorted(same_media, key=lambda e: e["start_ts"])]
            plan.update({
                "media_path": focus[media_field],
                "base_ts": base_ts,
                "duration": duration,
                "markers": markers,
                "media_kind": media_kind(focus["media_path"]),
                "play_start_seconds": max(0.0, min(duration, focus["start_ts"] - base_ts)),
            })

        try:
            abs_path = self.resolve_media(date_str, plan["media_path"])
            if abs_path.is_file() and abs_path.stat().st_size > 0:
                plan["abs_path"] = str(abs_path)
                plan["available"] = True
                plan["media_kind"] = media_kind(plan["media_path"])
                if plan["media_kind"] == "audio":
                    # WAV 头里的帧数是最可信的时长；用它校准标记位置与进度条分母，
                    # 避免事件 wallclock 时间戳与真实采样秒数出现微小漂移。
                    real = wav_duration_seconds(abs_path)
                    if real > 0.1:
                        for item in plan["markers"]:
                            off = max(0.0, min(real, float(item["offset_seconds"])))
                            end = max(off, min(real, float(item["end_offset_seconds"])))
                            item["offset_seconds"] = off
                            item["end_offset_seconds"] = end
                            item["fraction"] = off / real
                        plan["duration"] = real
                        plan["play_start_seconds"] = max(0.0, min(real, plan["play_start_seconds"]))
            else:
                plan["reason"] = "media_missing"
        except StorageError:
            plan["reason"] = "media_missing"
        return plan
