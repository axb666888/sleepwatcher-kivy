"""纯音频片段（WAV）回放后端与波形包络计算。

为什么需要独立后端：Kivy 的 ``kivy.core.video`` (VideoFFPy) 在
``_next_frame_run`` 里会一直等到 ``src_pix_fmt`` 非空才调用 ``_finish_setup``；
纯音频文件的 ``src_pix_fmt`` 始终为空，因此 ``on_load`` / ``on_frame`` / ``on_eos``
都不会触发，直接用它播放 .wav 表现为「点了回放没反应」。

后端优先级：
    * Android：``android.media.MediaPlayer`` (pyjnius)，系统解码器，时长/seek 可靠；
    * 其他/降级：``kivy.core.audio.SoundLoader`` (ffpyplayer / SDL2)。

两者统一暴露 load / play / pause / seek / position / duration / is_playing / close，
由 main.py 的 PlayerSurface 用 Clock 轮询驱动进度条与结束判定。
"""

from __future__ import annotations

import array
import math
import os
import wave
from pathlib import Path

AUDIO_EXTS = frozenset({".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac"})
VIDEO_EXTS = frozenset({".webm", ".mp4", ".mkv", ".mov", ".avi"})
MIME_BY_EXT = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg",
    ".flac": "audio/flac", ".3gp": "video/3gpp",
    ".webm": "video/webm", ".mp4": "video/mp4", ".mkv": "video/x-matroska",
    ".mov": "video/quicktime", ".avi": "video/x-msvideo",
}


def media_kind(path) -> str:
    """按扩展名区分纯音频与音视频文件；未知扩展名按视频处理（保守兼容旧行为）。"""
    suffix = Path(str(path or "")).suffix.lower()
    if suffix in AUDIO_EXTS:
        return "audio"
    return "video"


def media_mime(path) -> str:
    return MIME_BY_EXT.get(Path(str(path or "")).suffix.lower(), "application/octet-stream")


def wav_duration_seconds(path) -> float:
    """从 WAV 头直接算真实时长，避免 wallclock 时间戳漂移影响进度条。"""
    try:
        with wave.open(str(path), "rb") as reader:
            rate = reader.getframerate()
            frames = reader.getnframes()
            if rate > 0 and frames > 0:
                return frames / float(rate)
    except Exception:
        pass
    return 0.0


def wave_envelope(path, slots: int = 64) -> list[float]:
    """按时间等分读取 WAV 的 RMS 包络（恒定内存，适合整夜长文件）。

    返回 0~1 的归一化列表；读不到 PCM16 数据时返回空列表，由 UI 降级为纯色背景。
    """
    try:
        slots = max(8, int(slots))
        with wave.open(str(path), "rb") as reader:
            if reader.getsampwidth() != 2 or reader.getnframes() <= 0:
                return []
            channels = max(1, reader.getnchannels())
            total = reader.getnframes()
            step = max(1, total // slots)
            values: list[float] = []
            for index in range(slots):
                start = index * step
                if start >= total:
                    values.append(0.0)
                    continue
                reader.setpos(start)
                raw = reader.readframes(min(step, total - start))
                samples = array.array("h")
                samples.frombytes(raw)
                if channels > 1:
                    samples = samples[::channels]
                if not samples:
                    values.append(0.0)
                    continue
                rms = math.sqrt(sum(float(s) * s for s in samples) / len(samples))
                values.append(rms / 32768.0)
        peak = max(values) if values else 0.0
        if peak <= 1e-6:
            return [0.0] * len(values)
        return [min(1.0, v / peak) for v in values]
    except Exception:
        return []


# =========================================================================== 后端
class AndroidMediaPlayerBackend:
    """Android 系统 MediaPlayer：主线程调用，Java 调用栈完整，无需 ClassLoader 预热。"""

    name = "android-mediaplayer"

    def __init__(self, path):
        from jnius import autoclass  # type: ignore

        self._cls = autoclass("android.media.MediaPlayer")
        self._mp = self._cls()
        self._mp.setDataSource(str(path))
        self._mp.prepare()
        self._playing = False

    def play(self):
        self._mp.start()
        self._playing = True

    def pause(self):
        try:
            self._mp.pause()
        finally:
            self._playing = False

    def seek(self, seconds: float):
        self._mp.seekTo(int(max(0.0, float(seconds)) * 1000))

    @property
    def position(self) -> float:
        try:
            return max(0.0, float(self._mp.getCurrentPosition()) / 1000.0)
        except Exception:
            return 0.0

    @property
    def duration(self) -> float:
        try:
            return max(0.0, float(self._mp.getDuration()) / 1000.0)
        except Exception:
            return 0.0

    @property
    def is_playing(self) -> bool:
        try:
            return bool(self._mp.isPlaying())
        except Exception:
            return self._playing

    @property
    def error(self) -> str:
        return ""

    def close(self):
        self._playing = False
        for method in ("reset", "release"):
            try:
                getattr(self._mp, method)()
            except Exception:
                pass
        self._mp = None


class SoundLoaderBackend:
    """桌面 / 通用降级：Kivy SoundLoader（ffpyplayer 或 SDL2）。"""

    name = "kivy-soundloader"

    def __init__(self, path):
        # 优先 SDL2 mixer：不经过 FFmpeg 的 abuffersink，避免部分构建上报
        # "Channel layout change is not supported" 后进度停滞。
        self._sound = None
        self._provider = ""
        try:
            from kivy.core.audio.audio_sdl2 import SoundSDL2  # type: ignore

            candidate = SoundSDL2(source=str(path))
            if candidate is not None and float(candidate.length or 0.0) > 0:
                self._sound = candidate
                self._provider = "sdl2"
        except Exception:
            pass
        if self._sound is None:
            from kivy.core.audio import SoundLoader  # type: ignore

            self._sound = SoundLoader.load(str(path))
            self._provider = "soundloader"
        if self._sound is None:
            raise RuntimeError("SoundLoader 无法加载音频文件")
        self._paused_at = 0.0
        self._error = ""

    def play(self):
        resume_at, self._paused_at = self._paused_at, 0.0
        self._sound.play()
        if resume_at > 0.05 and hasattr(self._sound, "seek"):
            try:
                self._sound.seek(resume_at)
            except Exception:
                pass

    def pause(self):
        try:
            self._paused_at = self.position
        except Exception:
            self._paused_at = 0.0
        # SoundLoader 没有 pause：stop 会重置位置，恢复时再 seek 回去
        self._sound.stop()

    def seek(self, seconds: float):
        target = max(0.0, float(seconds))
        self._paused_at = 0.0
        if hasattr(self._sound, "seek"):
            try:
                self._sound.seek(target)
                return
            except Exception:
                pass
        # 无法 seek 时至少让进度条同步到实际起点
        self._paused_at = target

    @property
    def position(self) -> float:
        try:
            return max(0.0, float(self._sound.get_pos()))
        except Exception:
            return self._paused_at

    @property
    def duration(self) -> float:
        try:
            return max(0.0, float(self._sound.length))
        except Exception:
            return 0.0

    @property
    def is_playing(self) -> bool:
        try:
            return str(self._sound.state) == "play"
        except Exception:
            return False

    @property
    def error(self) -> str:
        return self._error

    def close(self):
        try:
            self._sound.stop()
        except Exception:
            pass
        try:
            self._sound.unload()
        except Exception:
            pass
        self._sound = None


def _is_android() -> bool:
    return bool(os.environ.get("ANDROID_ARGUMENT") or os.environ.get("ANDROID_PRIVATE"))


def create_audio_backend(path, android: bool | None = None):
    """创建音频后端；全部失败时返回 (None, 原因文本)。"""
    if android is None:
        android = _is_android()
    errors = []
    candidates = [AndroidMediaPlayerBackend, SoundLoaderBackend] if android else [SoundLoaderBackend]
    for cls in candidates:
        try:
            # 降级成功时仍把前面后端的失败原因带回，方便日志诊断
            return cls(path), "；".join(errors)
        except Exception as exc:
            errors.append(f"{cls.name}: {exc}")
    return None, "；".join(errors) or "没有可用的音频回放后端"


def warmup_audio_player() -> bool:
    """在主线程预加载 android.media.MediaPlayer 类，避免后续 autoclass 失败。PC 上安全返回 False。"""
    if not _is_android():
        return False
    try:
        from jnius import autoclass  # type: ignore

        autoclass("android.media.MediaPlayer")
        return True
    except Exception:
        return False


__all__ = [
    "AUDIO_EXTS", "VIDEO_EXTS", "MIME_BY_EXT", "media_kind", "media_mime",
    "wav_duration_seconds", "wave_envelope", "AndroidMediaPlayerBackend",
    "SoundLoaderBackend", "create_audio_backend", "warmup_audio_player",
]
