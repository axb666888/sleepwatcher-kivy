"""FFmpeg 封装与两种录制模式，以及无 FFmpeg 时的 WAV 降级。

模式 A（event）：
    音频/视频分片同时进入内存环形预缓冲；事件触发后，把「预缓冲 + 触发后 N 秒」
    写成独立片段，异步编码并回填事件 media_path。

模式 B（continuous）：
    单个 FFmpeg 进程持续写入一条 webm。视频帧走 stdin(MJPEG pipe)，音频 PCM 走
    127.0.0.1 临时 TCP 流；两路都使用 wallclock 时间戳以保持长时间音画同步。
    事件只标记到 events.json，不切分视频。

FFmpeg 不可用（Android 包默认不含该外部资产）时自动降级为纯 Python WAV：
    模式 A 每个事件写一条 16kHz/单声道/PCM16 的 .wav；模式 B 写一条连续 .wav。
    WAV 由标准库 wave 生成，不依赖任何二进制；ffpyplayer 内置解码可直接回放。
    事件识别与 events.json 记录在任何情况下都不会被录制失败阻断。
"""

from __future__ import annotations

import atexit
import math
import os
import queue
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from pipeline_audio import SAMPLE_RATE, _android_native_dir, _is_android, _stage_executable
from storage_manager import AUDIO_BITRATE_KBPS, VIDEO_BITRATE_KBPS
from video_clips import write_mjpeg_avi

AUDIO_CHUNK_BYTES_PER_SEC = SAMPLE_RATE * 2
POST_ROLL_SECONDS = 5.0
EVENT_TAIL_SECONDS = 1.5
MAX_CLIP_SECONDS = 60.0
MAX_ACTIVE_JOBS = 8
CONTINUOUS_GRACE_SECONDS = 2.5
FFMPEG_TIMEOUT_SECONDS = 30.0
ENCODE_TIMEOUT_SECONDS = 45.0
DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BASELINE_SEGMENT_SECONDS = 300.0
BASELINE_MIN_SECONDS = 10.0
# 底稿视频只做 1fps 抽帧回看：5 分钟约 300 帧（几 MB），避免手机内存爆炸
BASELINE_VIDEO_FPS = 1.0


class RecorderError(RuntimeError):
    pass


# =========================================================================== FFmpeg 定位/探测
def locate_ffmpeg_binary(assets_dir=None, root=None, explicit=None) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() and path.stat().st_size > 16 else None
    env_bin = os.environ.get("SLEEPWATCHER_FFMPEG")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    ff_dir = assets_dir / "ffmpeg-android"

    def usable(candidate: Path) -> Optional[Path]:
        try:
            if not candidate.is_file() or candidate.stat().st_size < 16:
                return None
        except OSError:
            return None
        if os.access(candidate, os.X_OK) or os.name == "nt":
            return candidate
        root_path = Path(root) if root else Path.home() / ".sleepwatcher"
        return _stage_executable(candidate, root_path, candidate.name) or candidate

    if _is_android():
        native = _android_native_dir()
        if native:
            for name in ("libffmpeg.so", "ffmpeg", "ffmpeg-bin"):
                candidate = native / name
                if candidate.is_file() and candidate.stat().st_size > 16:
                    return candidate
        for relative in (
            "ffmpeg-android/arm64-v8a/libffmpeg.so", "ffmpeg-android/libffmpeg.so",
            "ffmpeg-android/ffmpeg", "ffmpeg-android/arm64-v8a/ffmpeg",
        ):
            found = usable(assets_dir / relative)
            if found:
                return found
        found = shutil.which("ffmpeg")
        return Path(found) if found else None

    # PC：优先环境变量与系统 PATH，避免误执行 Android 二进制
    for name in ("ffmpeg.exe", "ffmpeg"):
        found = shutil.which(name)
        if found and Path(found).is_file():
            return Path(found)
    for relative in ("ffmpeg-android/ffmpeg.exe", "ffmpeg-android/ffmpeg"):
        candidate = assets_dir / relative
        if candidate.is_file() and candidate.stat().st_size > 16:
            if os.name == "nt" and candidate.suffix.lower() != ".exe":
                continue
            return candidate
    return None


@lru_cache(maxsize=8)
def probe_ffmpeg(ffmpeg_bin: str) -> tuple[bool, str, str]:
    """返回 (是否可用, 原因, 版本信息)。检查 webm 所需编码器。"""
    try:
        result = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12,
        )
    except Exception as exc:
        return False, f"FFmpeg 无法运行: {exc}", ""
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    missing = [name for name in ("libvpx", "libopus") if name not in text]
    version = ""
    for line in text.splitlines():
        if "ffmpeg version" in line.lower():
            version = line.strip()[:120]
            break
    if result.returncode != 0:
        return False, f"FFmpeg 探测失败（退出码 {result.returncode}）", version
    if missing:
        return False, f"FFmpeg 缺少 WebM 编码器: {', '.join(missing)}", version
    return True, "", version


def ffmpeg_available(assets_dir=None, root=None, explicit=None) -> tuple[bool, str]:
    binary = locate_ffmpeg_binary(assets_dir, root, explicit)
    if binary is None:
        return False, "未找到 FFmpeg 可执行文件"
    ok, reason, _version = probe_ffmpeg(str(binary))
    return ok, reason


# =========================================================================== 环形缓冲
@dataclass
class MediaUnit:
    seq: int
    ts_start: float
    ts_end: float
    data: bytes


class MediaRingBuffer:
    def __init__(self, max_seconds: float = 3.0):
        self.max_seconds = max(0.5, float(max_seconds))
        self._items: deque[MediaUnit] = deque()
        self._seq = 0
        self._newest_ts: Optional[float] = None

    def clear(self):
        self._items.clear()
        self._seq = 0
        self._newest_ts = None

    def set_max_seconds(self, seconds: float):
        self.max_seconds = max(0.5, float(seconds))
        self._prune()

    def _prune(self):
        if self._newest_ts is None:
            return
        horizon = self._newest_ts - self.max_seconds
        while self._items and self._items[0].ts_end < horizon:
            self._items.popleft()

    def push(self, ts_start: float, ts_end: float, data: bytes) -> MediaUnit:
        self._seq += 1
        unit = MediaUnit(self._seq, float(ts_start), float(ts_end), bytes(data))
        self._items.append(unit)
        self._newest_ts = unit.ts_end if self._newest_ts is None else max(self._newest_ts, unit.ts_end)
        self._prune()
        return unit

    def snapshot(self, since_ts: float, until_ts: float) -> list[MediaUnit]:
        """返回 ts_end >= since_ts 且 ts_start <= until_ts 的分片快照。"""
        return [u for u in self._items if u.ts_end >= since_ts and u.ts_start <= until_ts + 1e-6]

    def __len__(self):
        return len(self._items)


# =========================================================================== FFmpeg 参数
def _video_encode_args(fps: float, video_input_args: list[str], audio_input_args: list[str],
                       output_path: Path, has_video: bool, has_audio: bool, video_map="0:v:0",
                       audio_map="1:a:0") -> list[str]:
    args: list[str] = []
    if has_video:
        args += video_input_args
    if has_audio:
        args += audio_input_args
    if has_video:
        args += [
            "-map", video_map,
            "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
            "-b:v", f"{VIDEO_BITRATE_KBPS}k", "-g", str(max(1, int(round(fps * 2)))),
            "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        ]
    if has_audio:
        args += [
            "-map", audio_map,
            "-c:a", "libopus", "-b:a", f"{AUDIO_BITRATE_KBPS}k", "-ar", "48000", "-ac", "1",
        ]
    if not has_video:
        args += ["-vn"]
    if not has_audio:
        args += ["-an"]
    # wallclock 输入时间戳是 Unix 纪元秒；强制把输出起点平移到 0，保证播放器时长正常
    args += ["-avoid_negative_ts", "make_zero", "-f", "webm", str(output_path)]
    return args


def build_clip_encode_command(ffmpeg_bin: str, video_path: Optional[Path], audio_path: Optional[Path],
                              output_path: Path, fps: float) -> list[str]:
    base = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    video_args = []
    audio_args = []
    if video_path is not None:
        video_args = ["-f", "mjpeg", "-framerate", f"{max(1.0, float(fps)):.3f}", "-i", str(video_path)]
    if audio_path is not None:
        audio_args = ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", str(audio_path)]
    return base + _video_encode_args(
        fps, video_args, audio_args, output_path,
        has_video=video_path is not None, has_audio=audio_path is not None,
        video_map="0:v:0", audio_map="1:a:0" if video_path is not None else "0:a:0",
    )


def build_continuous_encode_command(ffmpeg_bin: str, audio_port: int, output_path: Path,
                                    fps: float, has_video: bool) -> list[str]:
    base = [ffmpeg_bin, "-hide_banner", "-loglevel", "warning", "-nostdin", "-y"]
    video_args = []
    if has_video:
        video_args = [
            "-f", "mjpeg", "-use_wallclock_as_timestamps", "1", "-thread_queue_size", "1024",
            "-i", "pipe:0",
        ]
    # 音频是连续不断的 PCM 流：按采样数自然生成从 0 开始的 PTS，不叠加 wallclock；
    # 视频是突发写入的 MJPEG：用 wallclock 记录真实采集间隔，FFmpeg 会把首帧归一到 0。
    audio_args = [
        "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
        # PCM 参数已由 -f/-ar/-ac 决定，无需探测等待：避免 FFmpeg 为音频探测长时间阻塞，
        # 导致多路输入启动顺序下视频输入暂时不被消费。
        "-probesize", "32", "-analyzeduration", "0",
        "-thread_queue_size", "1024",
        "-i", f"tcp://127.0.0.1:{int(audio_port)}",
    ]
    return base + _video_encode_args(
        fps, video_args, audio_args, output_path,
        has_video=has_video, has_audio=True,
        video_map="0:v:0", audio_map="1:a:0" if has_video else "0:a:0",
    )


# =========================================================================== 模式 A：事件触发录制
@dataclass
class _ClipJob:
    event_id: str
    event_type: str
    date_str: str
    window_start: float
    trigger_ts: float
    capture_until: float
    cap_until: float
    audio_units: list[MediaUnit] = field(default_factory=list)
    video_units: list[MediaUnit] = field(default_factory=list)
    last_audio_seq: int = 0
    last_video_seq: int = 0
    finalizing: bool = False
    wav_fallback: bool = False
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])


class EventClipRecorder:
    mode = "event"

    def __init__(self, storage, day_date: str, config: dict, assets_dir=None, root=None,
                 ffmpeg_bin=None, on_clip_ready=None, on_error=None, clock=time.time,
                 fps: float = 7.0, post_roll_seconds: float = POST_ROLL_SECONDS,
                 pre_buffer_seconds: Optional[float] = None):
        self.storage = storage
        self.date_str = day_date
        self.config = dict(config or {})
        self.clock = clock
        self.fps = max(1.0, float(fps))
        self.post_roll_seconds = float(post_roll_seconds)
        self.save_media = bool(self.config.get("save_media", True))
        self.save_video_clips = bool(self.config.get("save_video_clips", True))
        pre = self.config.get("pre_buffer_seconds", 3) if pre_buffer_seconds is None else pre_buffer_seconds
        self.pre_buffer_seconds = max(1.0, min(5.0, float(pre or 3)))
        self.assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.root = Path(root) if root else Path(storage.root)
        self.tmp_dir = self.root / "tmp"
        self.logs_dir = self.root / "logs"
        self.ffmpeg_bin = locate_ffmpeg_binary(self.assets_dir, self.root, ffmpeg_bin)
        self.on_clip_ready = on_clip_ready
        self.on_error = on_error

        self._lock = threading.RLock()
        self._active = False
        self._session_started_at = 0.0
        self._audio_ring = MediaRingBuffer(self.pre_buffer_seconds)
        self._video_ring = MediaRingBuffer(self.pre_buffer_seconds)
        self._active_jobs: list[_ClipJob] = []
        self._jobs_by_event: dict[str, _ClipJob] = {}
        self._assigned_events: set[str] = set()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._ffmpeg_ready: Optional[tuple[bool, str]] = None
        self._error_reported = False
        self._closed = False

    # ------------------------------------------------------------- 生命周期
    def start_session(self, started_at: Optional[float] = None):
        with self._lock:
            self._active = True
            self._session_started_at = float(started_at if started_at is not None else self.clock())
            self._audio_ring.clear()
            self._video_ring.clear()
            self._active_jobs = []
            self._jobs_by_event = {}
            self._assigned_events = set()
            self._error_reported = False
            self._ffmpeg_ready = None

    def stop_session(self, ended_at: Optional[float] = None):
        with self._lock:
            self._active = False
            jobs = list(self._active_jobs)
            self._active_jobs = []
            for job in jobs:
                self._submit_job_locked(job)
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_session()

    # ------------------------------------------------------------- 推送媒体
    def push_audio(self, pcm: bytes, ts_start: float, ts_end: float):
        if not pcm:
            return
        with self._lock:
            if not self._active or not self.save_media:
                return
            unit = self._audio_ring.push(ts_start, ts_end, pcm)
            for job in self._active_jobs:
                if unit.seq > job.last_audio_seq:
                    job.audio_units.append(unit)
                    job.last_audio_seq = unit.seq
            self._collect_finished_locked(ts_end)

    def push_video(self, jpeg: bytes, ts_start: float, ts_end: Optional[float] = None):
        if not jpeg:
            return
        ts_end = ts_start if ts_end is None else ts_end
        with self._lock:
            if not self._active or not self.save_media:
                return
            unit = self._video_ring.push(ts_start, ts_end, jpeg)
            for job in self._active_jobs:
                if unit.seq > job.last_video_seq:
                    job.video_units.append(unit)
                    job.last_video_seq = unit.seq
            self._collect_finished_locked(ts_end)

    def set_pre_buffer(self, seconds: float):
        try:
            seconds = max(1.0, min(5.0, float(seconds)))
        except (TypeError, ValueError):
            return
        with self._lock:
            self.pre_buffer_seconds = seconds
            self._audio_ring.set_max_seconds(seconds)
            self._video_ring.set_max_seconds(seconds)

    # ------------------------------------------------------------- 事件触发
    def trigger_event(self, event: dict, is_new: bool = True):
        if not self.save_media:
            return
        event_id = event.get("id")
        event_type = event.get("type", "snore")
        if not event_id:
            return
        start_ts = float(event.get("start_ts", 0.0))
        end_ts = float(event.get("end_ts", start_ts))
        now = float(self.clock())
        prepare_job = None
        submit_jobs: list[_ClipJob] = []
        with self._lock:
            if not self._active:
                return
            job = self._jobs_by_event.get(event_id)
            if job is not None:
                if job.finalizing:
                    return
                # 事件仍在持续：适度后延结束点，但不超过片段最大长度
                desired = max(job.trigger_ts + self.post_roll_seconds, end_ts + EVENT_TAIL_SECONDS)
                job.capture_until = max(job.capture_until, min(job.cap_until, desired))
                return
            if event_id in self._assigned_events:
                return
            self._assigned_events.add(event_id)

            if self._ffmpeg_ready is None:
                self._ffmpeg_ready = self._check_ffmpeg()
            ffmpeg_ok = bool(self._ffmpeg_ready[0])
            # 关键：FFmpeg 缺失时不再直接放弃片段，仍收集音频供 WAV 降级编码
            window_start = start_ts - self.pre_buffer_seconds
            trigger_ts = max(now, end_ts)
            cap_until = window_start + MAX_CLIP_SECONDS
            desired = max(trigger_ts + self.post_roll_seconds, end_ts + EVENT_TAIL_SECONDS)
            capture_until = min(cap_until, desired)
            job = _ClipJob(
                event_id=str(event_id), event_type=str(event_type), date_str=self.date_str,
                window_start=window_start, trigger_ts=trigger_ts,
                capture_until=capture_until, cap_until=cap_until,
                wav_fallback=not ffmpeg_ok,
            )
            audio_snap = self._audio_ring.snapshot(window_start, now + 1e-3)
            video_snap = self._video_ring.snapshot(window_start, now + 1e-3)
            job.audio_units.extend(audio_snap)
            job.video_units.extend(video_snap)
            job.last_audio_seq = audio_snap[-1].seq if audio_snap else 0
            job.last_video_seq = video_snap[-1].seq if video_snap else 0
            self._jobs_by_event[job.event_id] = job
            # 如果触发瞬间就已经超过 capture_until（极端情况），直接收尾
            if now >= job.capture_until:
                submit_jobs.append(job)
                prepare_job = job
            else:
                self._active_jobs.append(job)
                if len(self._active_jobs) > MAX_ACTIVE_JOBS:
                    oldest = self._active_jobs.pop(0)
                    submit_jobs.append(oldest)
        for job in submit_jobs:
            self._submit_job(job)

    def _check_ffmpeg(self) -> tuple[bool, str]:
        if self.ffmpeg_bin is None:
            return False, "未找到 FFmpeg 可执行文件，事件仍会记录，但无法保存音视频片段"
        ok, reason, _version = probe_ffmpeg(str(self.ffmpeg_bin))
        if not ok:
            return False, reason
        return True, ""

    def _collect_finished_locked(self, newest_media_ts: float):
        finished = []
        remaining = []
        for job in self._active_jobs:
            if newest_media_ts >= job.capture_until:
                finished.append(job)
            else:
                remaining.append(job)
        self._active_jobs = remaining
        for job in finished:
            self._submit_job_locked(job)

    def _submit_job_locked(self, job: _ClipJob):
        if job.finalizing:
            return
        job.finalizing = True
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clip-encode")
        executor = self._executor
        try:
            executor.submit(self._encode_job, job)
        except RuntimeError:
            pass

    def _submit_job(self, job: _ClipJob):
        with self._lock:
            self._submit_job_locked(job)

    # ------------------------------------------------------------- 片段编码
    def _encode_wav_job(self, job: _ClipJob):
        """无 FFmpeg 时把事件音频写成 16kHz/单声道/PCM16 WAV（纯标准库）。"""
        audio_units = [u for u in job.audio_units if u.data]
        tmp_files: list[Path] = []
        try:
            if not audio_units:
                return
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            rel_path, abs_path = self.storage.reserve_clip_path(
                job.date_str, prefix="clip", event_type=job.event_type, ext="wav"
            )
            part_output = self.tmp_dir / f"clip_{job.job_id}.wav.part"
            tmp_files.append(part_output)
            with wave.open(str(part_output), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(SAMPLE_RATE)
                writer.writeframes(b"".join(u.data for u in audio_units))
            if part_output.stat().st_size < 128:
                raise RecorderError("WAV 片段为空")
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part_output, abs_path)
            clip = {
                "path": rel_path,
                "kind": "clip",
                "event_id": job.event_id,
                "start_ts": float(min(u.ts_start for u in audio_units)),
                "end_ts": float(max(u.ts_end for u in audio_units)),
                "size_bytes": int(abs_path.stat().st_size),
            }
            updated_event = None
            try:
                updated_event = self.storage.attach_clip(job.date_str, job.event_id, clip)
            except Exception as exc:
                self._report_error(f"WAV 片段元数据写入失败: {exc}")
            if self.on_clip_ready:
                try:
                    self.on_clip_ready(clip, updated_event)
                except Exception:
                    pass
        except Exception as exc:
            self._report_error(f"事件音频 WAV 保存失败: {exc}")
        finally:
            for path in tmp_files:
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass
            with self._lock:
                job.audio_units.clear()
                job.video_units.clear()

    def _encode_avi_job(self, job: _ClipJob, video_units: list):
        """把同一事件的 JPEG 帧封成独立 MJPEG/AVI 视频片段，回填 video_media_path。

        与音频片段并行保存，互不覆盖；AVI 里没有音轨，音频仍由 WAV/WebM 承载。
        """
        frames = [u.data for u in video_units if u.data]
        if not frames:
            return
        part = None
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            rel_path, abs_path = self.storage.reserve_clip_path(
                job.date_str, prefix="clip", event_type=job.event_type, ext="avi"
            )
            part = self.tmp_dir / f"clip_{job.job_id}.avi.part"
            fps = self._effective_video_fps(video_units)
            info = write_mjpeg_avi(part, frames, fps=fps)
            if info["size_bytes"] < 512:
                raise RecorderError("AVI 片段为空")
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, abs_path)
            part = None
            clip = {
                "path": rel_path,
                "kind": "clip",
                "event_id": job.event_id,
                "start_ts": float(min(u.ts_start for u in video_units)),
                "end_ts": float(max(u.ts_end for u in video_units)),
                "size_bytes": int(abs_path.stat().st_size),
            }
            try:
                self.storage.attach_clip(job.date_str, job.event_id, clip,
                                         field="video_media_path")
            except Exception as exc:
                self._report_error(f"视频片段元数据写入失败: {exc}")
            if self.on_clip_ready:
                try:
                    self.on_clip_ready(clip, None)
                except Exception:
                    pass
        except Exception as exc:
            self._report_error(f"事件视频片段保存失败: {exc}")
        finally:
            if part is not None:
                try:
                    if part.exists():
                        part.unlink()
                except OSError:
                    pass

    def _encode_job(self, job: _ClipJob):
        # 主片段（WebM/WAV）先占用序号，独立的 AVI 视频片段随后写入；
        # video_units 需提前拷贝，因为 WAV 降级路径的 finally 会清空 job 缓冲。
        video_snapshot = list(job.video_units) if (self.save_video_clips and self.save_media) else []
        try:
            return self._encode_job_primary(job)
        finally:
            if video_snapshot:
                self._encode_avi_job(job, video_snapshot)

    def _encode_job_primary(self, job: _ClipJob):
        if job.wav_fallback:
            return self._encode_wav_job(job)
        audio_units = list(job.audio_units)
        video_units = list(job.video_units)
        tmp_files: list[Path] = []
        try:
            if not audio_units and not video_units:
                return
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            audio_path = video_path = None
            if audio_units:
                audio_path = self.tmp_dir / f"clip_{job.job_id}.pcm"
                tmp_files.append(audio_path)
                with open(audio_path, "wb") as handle:
                    for unit in audio_units:
                        handle.write(unit.data)
            if video_units:
                video_path = self.tmp_dir / f"clip_{job.job_id}.mjpeg"
                tmp_files.append(video_path)
                with open(video_path, "wb") as handle:
                    for unit in video_units:
                        handle.write(unit.data)

            rel_path, abs_path = self.storage.reserve_clip_path(
                job.date_str, prefix="clip", event_type=job.event_type, ext="webm"
            )
            part_output = self.tmp_dir / f"clip_{job.job_id}.webm.part"
            tmp_files.append(part_output)
            encode_fps = self._effective_video_fps(video_units)
            cmd = build_clip_encode_command(
                str(self.ffmpeg_bin), video_path, audio_path, part_output, encode_fps
            )
            log_path = self.logs_dir / f"ffmpeg_{job.date_str}.log"
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with open(log_path, "ab") as log_handle:
                log_handle.write(f"\n[clip {job.job_id}] {' '.join(cmd)}\n".encode("utf-8", "replace"))
                log_handle.flush()
                result = subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=log_handle,
                    stdin=subprocess.DEVNULL, timeout=ENCODE_TIMEOUT_SECONDS,
                )
            if result.returncode != 0 or not part_output.is_file() or part_output.stat().st_size < 128:
                raise RecorderError(f"FFmpeg 片段编码失败（退出码 {result.returncode}）")
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part_output, abs_path)
            all_units = audio_units + video_units
            clip_start = min(u.ts_start for u in all_units)
            clip_end = max(u.ts_end for u in all_units)
            clip = {
                "path": rel_path,
                "kind": "clip",
                "event_id": job.event_id,
                "start_ts": float(clip_start),
                "end_ts": float(clip_end),
                "size_bytes": int(abs_path.stat().st_size),
            }
            updated_event = None
            try:
                updated_event = self.storage.attach_clip(job.date_str, job.event_id, clip)
            except Exception as exc:
                self._report_error(f"片段元数据写入失败: {exc}")
            if self.on_clip_ready:
                try:
                    self.on_clip_ready(clip, updated_event)
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            self._report_error("FFmpeg 片段编码超时，片段已跳过")
        except Exception as exc:
            self._report_error(f"事件片段保存失败: {exc}")
        finally:
            for path in tmp_files:
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    pass
            with self._lock:
                job.audio_units.clear()
                job.video_units.clear()

    def _effective_video_fps(self, video_units: list[MediaUnit]) -> float:
        """按片段内实际帧间隔估算帧率，避免摄像头降帧时 MJPEG 时长与音频错位。"""
        if len(video_units) < 2:
            return self.fps
        timestamps = sorted(u.ts_end for u in video_units)
        diffs = [b - a for a, b in zip(timestamps, timestamps[1:]) if 0.0 < (b - a) < 5.0]
        if not diffs:
            return self.fps
        median_dt = sorted(diffs)[len(diffs) // 2]
        if median_dt <= 0:
            return self.fps
        return max(1.0, min(30.0, 1.0 / median_dt))

    def _report_error(self, message: str):
        # FFmpeg 缺失只提示一次；编码失败逐条提示（调用方负责去重/展示）
        if self._error_reported and "FFmpeg" in message:
            return
        self._error_reported = True
        if self.on_error:
            try:
                self.on_error(message)
            except Exception:
                pass


# =========================================================================== 模式 B：整夜连续录制
class ContinuousRecorder:
    mode = "continuous"

    def __init__(self, storage, day_date: str, config: dict, assets_dir=None, root=None,
                 ffmpeg_bin=None, on_clip_ready=None, on_error=None, clock=time.time,
                 fps: float = 7.0):
        self.storage = storage
        self.date_str = day_date
        self.config = dict(config or {})
        self.clock = clock
        self.fps = max(1.0, float(fps))
        self.save_media = bool(self.config.get("save_media", True))
        self.assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.root = Path(root) if root else Path(storage.root)
        self.tmp_dir = self.root / "tmp"
        self.logs_dir = self.root / "logs"
        self.ffmpeg_bin = locate_ffmpeg_binary(self.assets_dir, self.root, ffmpeg_bin)
        self.on_clip_ready = on_clip_ready
        self.on_error = on_error

        self._lock = threading.RLock()
        self._active = False
        self._started = False
        self._starting = False
        self._failed = False
        self._error_reported = False
        self._session_started_at = 0.0
        self._first_media_ts: Optional[float] = None
        self._last_video_ts: Optional[float] = None
        self._last_audio_end: Optional[float] = None
        self._video_enabled = False
        self._prestart_audio: deque[tuple[bytes, float, float]] = deque()
        self._prestart_bytes = 0
        self._cmd: list[str] = []

        self._proc: Optional[subprocess.Popen] = None
        self._stdin = None
        self._log_handle = None
        self._audio_server: Optional[socket.socket] = None
        self._audio_conn: Optional[socket.socket] = None
        self._audio_queue: Optional[queue.Queue] = None
        self._audio_thread: Optional[threading.Thread] = None
        self._video_queue: Optional[queue.Queue] = None
        self._video_thread: Optional[threading.Thread] = None
        self._rel_path: Optional[str] = None
        self._abs_path: Optional[Path] = None
        self._tmp_output: Optional[Path] = None
        self._frame_count = 0
        self._audio_bytes = 0
        self._wav_mode = False
        self._wav_writer = None

    # ------------------------------------------------------------- 生命周期
    def start_session(self, started_at: Optional[float] = None):
        with self._lock:
            self._active = True
            self._started = False
            self._starting = False
            self._failed = False
            self._wav_mode = False
            self._wav_writer = None
            self._error_reported = False
            self._session_started_at = float(started_at if started_at is not None else self.clock())
            self._first_media_ts = None
            self._last_video_ts = None
            self._last_audio_end = None
            self._video_enabled = False
            self._prestart_audio.clear()
            self._prestart_bytes = 0
            self._frame_count = 0
            self._audio_bytes = 0
            self._video_queue = None
            self._video_thread = None

    def _report_error(self, message: str, once: bool = False):
        if once and self._error_reported:
            return
        self._error_reported = True
        if self.on_error:
            try:
                self.on_error(message)
            except Exception:
                pass

    def set_pre_buffer(self, seconds: float):
        # 连续模式没有预缓冲概念，保留空实现以统一接口
        return

    # ------------------------------------------------------------- 启动 FFmpeg
    def _check_ffmpeg_locked(self) -> bool:
        """FFmpeg 缺失时不再判定为失败，而是切到纯 Python WAV 连续录制。"""
        if self.ffmpeg_bin is None:
            self._wav_mode = True
            return False
        ok, reason, _version = probe_ffmpeg(str(self.ffmpeg_bin))
        if not ok:
            self._wav_mode = True
            return False
        return True

    def _ensure_started(self, trigger_ts: float, has_video: bool):
        """首次拿到视频帧（或音频超时兜底）时启动 FFmpeg。"""
        with self._lock:
            if self._started or self._starting or self._failed or not self._active or not self.save_media:
                return self._started
            self._starting = True
        try:
            if not self._check_ffmpeg_locked():
                if self._wav_mode:
                    self._start_wav(trigger_ts)
                    with self._lock:
                        self._started = True
                        self._starting = False
                    return True
                with self._lock:
                    self._starting = False
                    self._failed = True
                return False
            self._start_ffmpeg(has_video, trigger_ts)
            with self._lock:
                self._started = True
                self._starting = False
            return True
        except Exception as exc:
            with self._lock:
                self._starting = False
                self._failed = True
            self._report_error(f"连续录制启动失败: {exc}", once=True)
            self._cleanup_failed_resources()
            return False

    def _start_wav(self, trigger_ts: float):
        """连续模式的 WAV 降级：一条持续写入的 16kHz/单声道/PCM16 文件。"""
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        rel_path, abs_path = self.storage.reserve_continuous_path(
            self.date_str, self._session_started_at, ext="wav"
        )
        tmp_output = self.tmp_dir / f"continuous_{uuid.uuid4().hex}.wav"
        writer = wave.open(str(tmp_output), "wb")
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        first_ts = None
        while self._prestart_audio:
            data, ts_start, ts_end = self._prestart_audio.popleft()
            writer.writeframes(data)
            first_ts = ts_start if first_ts is None else min(first_ts, ts_start)
            self._last_audio_end = ts_end if self._last_audio_end is None else max(self._last_audio_end, ts_end)
            self._audio_bytes += len(data)
        self._prestart_bytes = 0
        self._wav_writer = writer
        self._tmp_output = tmp_output
        self._rel_path = rel_path
        self._abs_path = abs_path
        self._video_enabled = False
        self._first_media_ts = first_ts if first_ts is not None else trigger_ts
        self._cmd = []

    def _write_wav_locked(self, pcm: bytes, ts_end: float):
        writer = self._wav_writer
        if writer is None or self._failed:
            return
        try:
            writer.writeframes(pcm)
        except Exception as exc:
            self._failed = True
            self._report_error(f"连续 WAV 写入失败: {exc}", once=True)
            return
        self._last_audio_end = float(ts_end) if self._last_audio_end is None else max(self._last_audio_end, float(ts_end))
        self._audio_bytes += len(pcm)

    def _start_ffmpeg(self, has_video: bool, trigger_ts: float):
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        rel_path, abs_path = self.storage.reserve_continuous_path(self.date_str, self._session_started_at)
        tmp_output = self.tmp_dir / f"continuous_{uuid.uuid4().hex}.webm"
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(10.0)
        port = server.getsockname()[1]
        cmd = build_continuous_encode_command(str(self.ffmpeg_bin), port, tmp_output, self.fps, has_video)
        log_path = self.logs_dir / f"ffmpeg_{self.date_str}.log"
        log_handle = open(log_path, "ab")
        log_handle.write(f"\n[continuous {self._session_started_at:.3f}] {' '.join(cmd)}\n".encode("utf-8", "replace"))
        log_handle.flush()
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_handle,
                bufsize=0,
            )
        except Exception:
            log_handle.close()
            try:
                server.close()
            except Exception:
                pass
            raise

        audio_queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        first_ts = None
        if has_video:
            # 有视频时以首帧为时间轴 0 点：丢弃启动前零星音频，避免音画起点错位
            self._prestart_audio.clear()
            self._prestart_bytes = 0
            first_ts = trigger_ts
        else:
            # 仅音频兜底：把预启动阶段收集的音频（最多约 2.5s）一次送入
            while self._prestart_audio:
                data, ts_start, _ts_end = self._prestart_audio.popleft()
                audio_queue.put(data)
                first_ts = ts_start if first_ts is None else min(first_ts, ts_start)
                self._audio_bytes += len(data)
            self._prestart_bytes = 0
        if first_ts is None:
            first_ts = trigger_ts

        self._proc = proc
        self._stdin = proc.stdin
        self._log_handle = log_handle
        self._audio_server = server
        self._audio_queue = audio_queue
        self._tmp_output = tmp_output
        self._rel_path = rel_path
        self._abs_path = abs_path
        self._video_enabled = has_video
        self._first_media_ts = first_ts if first_ts is not None else trigger_ts
        self._cmd = cmd
        self._audio_thread = threading.Thread(
            target=self._audio_writer_loop, args=(server, audio_queue),
            name="ffmpeg-audio-writer", daemon=True,
        )
        self._audio_thread.start()
        video_queue: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=600)
        self._video_queue = video_queue
        self._video_thread = threading.Thread(
            target=self._video_writer_loop, args=(proc.stdin, video_queue),
            name="ffmpeg-video-writer", daemon=True,
        )
        self._video_thread.start()

    def _video_writer_loop(self, stdin, video_queue: "queue.Queue[Optional[bytes]]"):
        """独立线程向 FFmpeg pipe:0 写 MJPEG，避免管道背压卡住采集与音频转发线程。"""
        try:
            while True:
                item = video_queue.get()
                if item is None:
                    break
                stdin.write(item)
                stdin.flush()
        except Exception as exc:
            with self._lock:
                if self._active and not self._failed:
                    self._failed = True
                    self._report_error(f"FFmpeg 视频通道异常: {exc}", once=True)

    def _audio_writer_loop(self, server: socket.socket, audio_queue: "queue.Queue[Optional[bytes]]"):
        conn = None
        try:
            conn, _addr = server.accept()
            conn.settimeout(10.0)
            # 不能在持有 self._lock 的情况下等待主线程写视频管道：
            # FFmpeg 打开第二路输入时需要立即读到音频数据，这里阻塞会导致双向等待。
            self._audio_conn = conn
            while True:
                item = audio_queue.get()
                if item is None:
                    break
                conn.sendall(item)
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        except Exception as exc:
            if self._active:
                with self._lock:
                    self._failed = True
                self._report_error(f"FFmpeg 音频通道异常: {exc}", once=True)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            try:
                server.close()
            except OSError:
                pass

    # ------------------------------------------------------------- 媒体推送
    def push_audio(self, pcm: bytes, ts_start: float, ts_end: float):
        if not pcm:
            return
        with self._lock:
            if not self._active or not self.save_media or self._failed:
                return
            if self._started:
                if self._wav_mode:
                    self._write_wav_locked(bytes(pcm), ts_end)
                    return
                # 已启动：边界内音频直接进入发送队列
                self._enqueue_audio_locked(bytes(pcm), ts_end)
                return
            if self._starting:
                # 另一个线程正在启动 FFmpeg：丢弃这一个 0.1s 分片，避免与原缓冲重复或丢失竞态
                return
            self._prestart_audio.append((bytes(pcm), float(ts_start), float(ts_end)))
            self._prestart_bytes += len(pcm)
            max_bytes = int((CONTINUOUS_GRACE_SECONDS + 0.3) * AUDIO_CHUNK_BYTES_PER_SEC)
            while self._prestart_bytes > max_bytes and len(self._prestart_audio) > 1:
                old_data, _s, _e = self._prestart_audio.popleft()
                self._prestart_bytes -= len(old_data)
            should_start_audio_only = (
                ts_end - self._session_started_at >= CONTINUOUS_GRACE_SECONDS
                and self._last_video_ts is None
            )

        # 预启动缓冲里已包含当前分片；若此刻启动，由 _start_ffmpeg 一次性冲刷，避免重复写入
        if should_start_audio_only:
            self._ensure_started(ts_end, has_video=False)

    def _enqueue_audio_locked(self, pcm: bytes, ts_end: float):
        if self._audio_queue is None or self._failed:
            return
        try:
            self._audio_queue.put_nowait(pcm)
        except Exception:
            return
        self._last_audio_end = float(ts_end) if self._last_audio_end is None else max(self._last_audio_end, float(ts_end))
        self._audio_bytes += len(pcm)
        self._check_process_locked()

    def push_video(self, jpeg: bytes, ts_start: float, ts_end: Optional[float] = None):
        if not jpeg:
            return
        ts_end = ts_start if ts_end is None else ts_end
        with self._lock:
            self._last_video_ts = float(ts_end) if self._last_video_ts is None else max(self._last_video_ts, float(ts_end))
            if not self._active or not self.save_media or self._failed:
                return
            if self._started and not self._video_enabled:
                return
            need_start = not self._started and not self._starting
        if need_start:
            if not self._ensure_started(ts_start, has_video=True):
                return
        with self._lock:
            if not self._started or not self._video_enabled or self._failed:
                return
            video_queue = self._video_queue
        if video_queue is None:
            return
        # 只入队，不直接写管道：FFmpeg 启动探测或编码背压时，采集/音频线程仍可继续供数，
        # 避免“写视频管道阻塞 -> 音频断供 -> FFmpeg 卡在音频探测”的双向等待（Linux FFmpeg 4.4 易触发）。
        try:
            video_queue.put_nowait(jpeg)
        except queue.Full:
            try:
                video_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                video_queue.put_nowait(jpeg)
            except queue.Full:
                return
        with self._lock:
            self._frame_count += 1
            if self._first_media_ts is None:
                self._first_media_ts = float(ts_start)
            self._check_process_locked()

    def _check_process_locked(self):
        proc = self._proc
        if proc is None or self._failed:
            return
        code = proc.poll()
        if code is not None:
            self._failed = True
            self._report_error(f"FFmpeg 连续录制进程提前退出（退出码 {code}）", once=True)

    # ------------------------------------------------------------- 停止与收尾
    def stop_session(self, ended_at: Optional[float] = None):
        with self._lock:
            was_active = self._active
            self._active = False
            started = self._started
            proc, stdin, audio_queue, audio_thread = self._proc, self._stdin, self._audio_queue, self._audio_thread
            video_queue, video_thread = self._video_queue, self._video_thread
            failed = self._failed
            if self._wav_mode and self._wav_writer is not None:
                # 先 close 写全 WAV 头，后面的通用收尾逻辑会 os.replace 并登记 clip
                try:
                    self._wav_writer.close()
                except Exception:
                    pass
                self._wav_writer = None
        if not started:
            self._cleanup_failed_resources()
            return None
        # 先通知音频线程收尾、关闭视频管道 EOF；部分 FFmpeg（如 Ubuntu 22.04 的 4.4）
        # 在音视频双输入时对 TCP 半关闭/管道 EOF 的收尾较慢，会滞留在写尾阶段不退出。
        # 主动关闭音频连接并限时等待，避免 stop_session 被单个进程拖住整个停止流程。
        if audio_queue is not None:
            try:
                audio_queue.put(None)
            except Exception:
                pass
        if video_queue is not None:
            try:
                video_queue.put_nowait(None)
            except queue.Full:
                try:
                    video_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    video_queue.put_nowait(None)
                except queue.Full:
                    pass
        # 先让视频写线程把已入队的帧刷进管道，再关闭 stdin EOF
        if video_thread is not None and video_thread is not threading.current_thread():
            video_thread.join(timeout=5.0)
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        if audio_thread is not None:
            audio_thread.join(timeout=3.0)
        conn = self._audio_conn
        if conn is not None:
            self._audio_conn = None
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        server = self._audio_server
        if server is not None:
            self._audio_server = None
            try:
                server.close()
            except OSError:
                pass
        returncode = None
        if proc is not None:
            try:
                returncode = proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                try:
                    # 发送 SIGINT：FFmpeg 会走正常收尾流程写完 WebM 尾部（Windows 用 terminate）
                    if os.name == "nt":
                        proc.terminate()
                    else:
                        proc.send_signal(signal.SIGINT)
                    returncode = proc.wait(timeout=5.0)
                except Exception:
                    try:
                        proc.kill()
                        returncode = proc.wait(timeout=3.0)
                    except Exception:
                        returncode = None
                # SIGINT 正常收尾时 FFmpeg 退出码可能为 255 / -2，只要输出文件完整即视为成功
                if returncode not in (0, 255, -2):
                    failed = True
        log_handle, self._log_handle = self._log_handle, None
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass
        conn, self._audio_conn = self._audio_conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        server, self._audio_server = self._audio_server, None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        self._proc = None
        self._stdin = None
        self._audio_queue = None
        self._audio_thread = None
        self._video_queue = None
        self._video_thread = None

        tmp_output, abs_path, rel_path = self._tmp_output, self._abs_path, self._rel_path
        self._tmp_output = None
        clip = None
        if not failed and tmp_output is not None and tmp_output.is_file() and tmp_output.stat().st_size > 512:
            try:
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_output, abs_path)
                start_ts = self._first_media_ts if self._first_media_ts is not None else self._session_started_at
                candidates = [t for t in (self._last_audio_end, self._last_video_ts) if t is not None]
                end_ts = max(candidates + [start_ts])
                clip = {
                    "path": rel_path,
                    "kind": "continuous",
                    "start_ts": float(start_ts),
                    "end_ts": float(end_ts),
                    "size_bytes": int(abs_path.stat().st_size),
                }
                try:
                    self.storage.attach_clip(self.date_str, None, clip)
                except Exception as exc:
                    self._report_error(f"连续录制元数据写入失败: {exc}", once=True)
                if self.on_clip_ready:
                    try:
                        self.on_clip_ready(clip, None)
                    except Exception:
                        pass
            except Exception as exc:
                self._report_error(f"连续录制文件收尾失败: {exc}", once=True)
                clip = None
        else:
            if not failed and returncode not in (0, None):
                self._report_error(f"FFmpeg 连续录制异常结束（退出码 {returncode}）", once=True)
            if tmp_output is not None and tmp_output.exists():
                try:
                    tmp_output.unlink()
                except OSError:
                    pass
        return clip

    def _cleanup_failed_resources(self):
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
        for sock_name in ("_audio_conn", "_audio_server"):
            sock = getattr(self, sock_name, None)
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
                setattr(self, sock_name, None)
        tmp_output = self._tmp_output
        if tmp_output is not None and tmp_output.exists():
            try:
                tmp_output.unlink()
            except OSError:
                pass

    def close(self):
        try:
            self.stop_session()
        except Exception:
            pass




# =========================================================================== 全程底稿录制（兜底）
class BaselineRecorder:
    """与事件检测无关的全程底稿：低码率 WAV + 低帧率 AVI 分片。

    不依赖 FFmpeg、不依赖任何识别结果；即使漏检也能回听/回看整段。
    由 Recorder 门面并行驱动，不改动已验证的事件/连续录制器内部逻辑。
    """

    def __init__(self, storage, day_date: str, config: dict, fps: float = 7.0,
                 on_error=None, clock=time.time, root=None):
        self.storage = storage
        self.date_str = day_date
        self.config = dict(config or {})
        self.clock = clock
        self.fps = max(1.0, float(fps))
        self.on_error = on_error
        self.root = Path(root) if root else Path(storage.root)
        self.tmp_dir = self.root / "tmp"
        self.enabled = bool(self.config.get("enable_baseline_recording", True)) and bool(
            self.config.get("save_media", True)
        )
        self.audio_enabled = bool(self.config.get("enable_audio", True))
        self.video_enabled = bool(self.config.get("enable_video", True)) and bool(
            self.config.get("save_video_clips", True)
        )
        seg = self.config.get("baseline_segment_seconds", 5)
        try:
            self.segment_seconds = max(1.0, min(60.0, float(seg))) * 60.0
        except (TypeError, ValueError):
            self.segment_seconds = 300.0
        self._lock = threading.RLock()
        self._active = False
        self._seg_start = 0.0
        self._seg_end = 0.0
        self._wav_writer = None
        self._audio_tmp = None
        self._audio_abs = None
        self._audio_rel = None
        self._segment_no = 0
        self._video_frames: list[bytes] = []
        self._last_video_ts = 0.0

    # --------------------------------------------------------- 生命周期
    def start_session(self, started_at=None):
        with self._lock:
            self._active = bool(self.enabled)
            if not self._active:
                return
            self._seg_start = float(started_at if started_at is not None else self.clock())
            self._seg_end = self._seg_start
            self._segment_index = 0
            self._reset_segment()

    def stop_session(self, ended_at=None):
        with self._lock:
            if not self._active:
                return
            self._active = False
            self._flush_segment_locked()

    def close(self):
        try:
            self.stop_session()
        except Exception:
            pass

    # ---------------------------------------------------------- 媒体推送
    def push_audio(self, pcm: bytes, ts_start: float, ts_end: float):
        if not pcm:
            return
        with self._lock:
            if not self._active or not self.audio_enabled or self._wav_writer is None:
                return
            try:
                self._wav_writer.writeframes(pcm)
            except Exception as exc:
                self._report_error(f"底稿音频写入失败: {exc}")
                return
            self._seg_end = max(self._seg_end, float(ts_end))
            self._rotate_if_due_locked(float(ts_end))

    def push_video(self, jpeg: bytes, ts_start: float, ts_end=None):
        if not jpeg or jpeg[:2] != b"\xff\xd8":
            return
        with self._lock:
            if not self._active or not self.video_enabled:
                return
            stamp = float(ts_start)
            # 1fps 抽帧：距上一帧不足 1 秒就跳过，避免 5 分钟缓存上千帧导致手机 OOM
            if self._video_frames and stamp - self._last_video_ts < (1.0 / BASELINE_VIDEO_FPS) - 1e-6:
                return
            if len(self._video_frames) >= 600:
                self._rotate_if_due_locked(stamp)
            self._video_frames.append(bytes(jpeg))
            self._last_video_ts = stamp
            self._seg_end = max(self._seg_end, float(ts_end or stamp))
            self._rotate_if_due_locked(float(ts_end or stamp))

    # ---------------------------------------------------------- 分片写盘
    def _next_segment_no_locked(self) -> int:
        """底稿使用独立序号空间，不占用事件片段的 next_clip_index。"""
        clips_dir = self.storage.clips_dir(self.date_str)
        clips_dir.mkdir(parents=True, exist_ok=True)
        day = self.storage.load_day(self.date_str) or {}
        used = {c.get("path") for c in (day.get("clips") or [])}
        used |= {c.get("path") for c in (day.get("baseline_clips") or [])}
        while True:
            self._segment_index += 1
            if not any(
                f"baseline_{self._segment_index:04d}." in str(p) for p in used
            ) and not any(clips_dir.glob(f"baseline_{self._segment_index:04d}.*")):
                return self._segment_index

    def _base_path(self, no: int, ext: str):
        filename = f"baseline_{no:04d}.{ext}"
        return f"clips/{filename}", self.storage.clips_dir(self.date_str) / filename

    def _reset_segment(self):
        self._video_frames = []
        self._last_video_ts = 0.0
        self._wav_writer = None
        self._audio_tmp = None
        self._audio_abs = None
        self._audio_rel = None
        self._segment_no = self._next_segment_no_locked()
        if not self.audio_enabled:
            return
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            rel, abs_path = self._base_path(self._segment_no, "wav")
            tmp = self.tmp_dir / f"baseline_{uuid.uuid4().hex}.wav"
            writer = wave.open(str(tmp), "wb")
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(SAMPLE_RATE)
            self._wav_writer = writer
            self._audio_tmp = tmp
            self._audio_abs = abs_path
            self._audio_rel = rel
        except Exception as exc:
            self._report_error(f"底稿音频分片启动失败: {exc}")

    def _rotate_if_due_locked(self, newest_ts: float):
        if newest_ts - self._seg_start < self.segment_seconds:
            return
        self._flush_segment_locked()
        self._seg_start = newest_ts
        self._seg_end = newest_ts
        if self._active:
            self._reset_segment()

    def _flush_segment_locked(self):
        span = self._seg_end - self._seg_start
        if span < BASELINE_MIN_SECONDS:
            self._discard_segment_locked()
            return
        writer = self._wav_writer
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                self._report_error(f"底稿音频分片收尾失败: {exc}")
            try:
                if self._audio_tmp and self._audio_abs and self._audio_tmp.is_file():
                    os.replace(str(self._audio_tmp), str(self._audio_abs))
                    self._attach({
                        "path": self._audio_rel, "kind": "baseline_audio",
                        "start_ts": self._seg_start, "end_ts": self._seg_end,
                        "size_bytes": int(self._audio_abs.stat().st_size),
                    })
            except Exception as exc:
                self._report_error(f"底稿音频分片保存失败: {exc}")
        frames = [f for f in self._video_frames if f]
        self._video_frames = []
        if frames and self.video_enabled:
            try:
                rel, abs_path = self._base_path(self._segment_no, "avi")
                info = write_mjpeg_avi(abs_path, frames, fps=BASELINE_VIDEO_FPS)
                if info.get("size_bytes", 0) < 512:
                    raise RecorderError("底稿视频分片为空")
                self._attach({
                    "path": rel, "kind": "baseline_video",
                    "start_ts": self._seg_start, "end_ts": self._seg_end,
                    "size_bytes": int(abs_path.stat().st_size),
                })
            except Exception as exc:
                self._report_error(f"底稿视频分片保存失败: {exc}")
        self._wav_writer = None
        self._audio_tmp = None

    def _discard_segment_locked(self):
        writer = self._wav_writer
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if self._audio_tmp:
            try:
                self._audio_tmp.unlink(missing_ok=True)
            except Exception:
                pass
        self._wav_writer = None
        self._audio_tmp = None
        self._video_frames = []

    def _attach(self, clip: dict):
        attach = getattr(self.storage, "attach_baseline_clip", None)
        if callable(attach):
            attach(self.date_str, clip)
        else:
            day = self.storage.load_day(self.date_str)
            if isinstance(day, dict):
                day.setdefault("baseline_clips", []).append(clip)
                self.storage.save_day(day)

    def _report_error(self, message: str):
        if callable(self.on_error):
            try:
                self.on_error(message)
            except Exception:
                pass

# =========================================================================== 录制门面
class Recorder:
    """按模式选择 EventClipRecorder / ContinuousRecorder，并向控制器暴露统一接口。"""

    def __init__(self, mode: str, storage, day_date: str, config: dict, assets_dir=None,
                 root=None, ffmpeg_bin=None, on_clip_ready=None, on_error=None,
                 clock=time.time, fps: float = 7.0):
        if mode not in ("event", "continuous"):
            raise ValueError(f"invalid record mode: {mode}")
        self.mode = mode
        self.storage = storage
        self.date_str = day_date
        self.config = dict(config or {})
        kwargs = dict(
            assets_dir=assets_dir, root=root, ffmpeg_bin=ffmpeg_bin,
            on_clip_ready=on_clip_ready, on_error=on_error, clock=clock, fps=fps,
        )
        if mode == "event":
            self._impl = EventClipRecorder(storage, day_date, config, **kwargs)
        else:
            self._impl = ContinuousRecorder(storage, day_date, config, **kwargs)
        self.on_clip_ready = on_clip_ready
        self.on_error = on_error
        self._baseline = BaselineRecorder(
            storage, day_date, config, fps=fps, on_error=on_error, clock=clock, root=root
        )

    @property
    def baseline_enabled(self) -> bool:
        return bool(getattr(self._baseline, "enabled", False))

    @property
    def pre_buffer_seconds(self) -> float:
        return float(getattr(self._impl, "pre_buffer_seconds", 0.0))

    @property
    def ffmpeg_bin(self) -> Optional[Path]:
        return self._impl.ffmpeg_bin

    def start_session(self, started_at: Optional[float] = None):
        if self.mode == "event":
            self._impl.start_session(started_at)
        else:
            self._impl.start_session(started_at)
        self._baseline.start_session(started_at)

    def push_audio(self, pcm: bytes, ts_start: float, ts_end: float):
        self._impl.push_audio(pcm, ts_start, ts_end)
        self._baseline.push_audio(pcm, ts_start, ts_end)

    def push_video(self, jpeg: bytes, ts_start: float, ts_end: Optional[float] = None):
        self._impl.push_video(jpeg, ts_start, ts_end)
        self._baseline.push_video(jpeg, ts_start, ts_end)

    def trigger_event(self, event: dict, is_new: bool = True):
        if self.mode == "event":
            self._impl.trigger_event(event, is_new=is_new)

    def stop_session(self, ended_at: Optional[float] = None):
        self._baseline.stop_session(ended_at)
        return self._impl.stop_session(ended_at)

    def set_pre_buffer(self, seconds: float):
        self._impl.set_pre_buffer(seconds)

    def close(self):
        try:
            self._baseline.close()
        finally:
            closer = getattr(self._impl, "close", None)
            if callable(closer):
                closer()


def _close_on_exit(recorder):
    try:
        recorder.close()
    except Exception:
        pass


__all__ = [
    "Recorder", "RecorderError", "MediaRingBuffer", "MediaUnit",
    "EventClipRecorder", "ContinuousRecorder", "BaselineRecorder", "locate_ffmpeg_binary",
    "probe_ffmpeg", "ffmpeg_available", "build_clip_encode_command",
    "build_continuous_encode_command",
]
