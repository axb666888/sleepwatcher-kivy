"""全局崩溃捕获：把 traceback 落盘，并在下次启动时显示（无需 adb / root）。

Android 上 native 崩溃无法被 Python 捕获，但 Python 层未处理异常（含后台线程）
会经过 sys.excepthook / threading.excepthook；记录后即可定位绝大多数闪退。
"""
from __future__ import annotations

import os
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

LOG_NAME = "sleepwatcher_crash.log"
MAX_KEEP = 8000


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    for raw in (os.environ.get("ANDROID_PRIVATE"), os.environ.get("ANDROID_ARGUMENT")):
        if raw:
            try:
                paths.append(Path(raw) / LOG_NAME)
            except (TypeError, ValueError):
                pass
    try:
        from android import mActivity  # type: ignore

        paths.append(Path(str(mActivity.getFilesDir().getAbsolutePath())) / LOG_NAME)
    except Exception:
        pass
    try:
        paths.append(Path(__file__).resolve().parent / LOG_NAME)
    except Exception:
        pass
    return paths


def log_path() -> Path | None:
    """返回第一个已存在或可写的日志文件路径。"""
    for path in _candidate_paths():
        try:
            if path.exists():
                return path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)
            return path
        except Exception:
            continue
    return None


def record(exc_type, exc_value, exc_tb, origin: str = "main") -> None:
    path = log_path()
    text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    header = f"===== {datetime.now().isoformat(timespec='seconds')} [{origin}] =====\n"
    if path is not None:
        try:
            old = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
            path.write_text((old + header + text)[-MAX_KEEP:], encoding="utf-8")
        except Exception:
            pass
    # 同时输出到 logcat，便于 adb 抓取
    try:
        sys.stderr.write("SleepWatcher CRASH " + header + text)
        sys.stderr.flush()
    except Exception:
        pass


def read_crash() -> str:
    path = log_path()
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""


def clear_crash() -> None:
    path = log_path()
    if path is not None:
        try:
            path.write_text("", encoding="utf-8")
        except Exception:
            pass


def brief(limit: int = 520) -> str:
    """生成可直接在弹窗里展示的精简崩溃摘要（含异常类型与最后调用位置）。"""
    text = read_crash()
    if not text:
        return ""
    record_text = text.split("=====")[-1] if "=====" in text else text
    lines = [ln.rstrip() for ln in record_text.strip().splitlines() if ln.strip()]
    frames = [ln.strip() for ln in lines if ln.lstrip().startswith('File "')]
    exc_lines = [ln for ln in lines if not ln.lstrip().startswith('File "')]
    tail = exc_lines[-1] if exc_lines else (lines[-1] if lines else "")
    parts = []
    if frames:
        parts.append("位置：" + " <- ".join(frames[-2:])[-220:])
    if tail:
        parts.append("异常：" + tail[-220:])
    out = "\n".join(parts) or text[-limit:]
    return out[-limit:]


def install() -> None:
    previous_main = sys.excepthook
    previous_thread = getattr(threading, "excepthook", None)

    def main_hook(exc_type, exc_value, exc_tb):
        try:
            record(exc_type, exc_value, exc_tb, "main")
        finally:
            try:
                previous_main(exc_type, exc_value, exc_tb)
            except Exception:
                pass

    def thread_hook(args):
        try:
            record(args.exc_type, args.exc_value, args.exc_traceback,
                   getattr(args.thread, "name", "thread"))
        finally:
            if previous_thread is not None:
                try:
                    previous_thread(args)
                except Exception:
                    pass

    sys.excepthook = main_hook
    if previous_thread is not None:
        threading.excepthook = thread_hook
