"""CI 诊断用：在 Linux 上复现连续录制的 FFmpeg 双输入管道，抓取线程阻塞位置。

不参与打包（tests/ 已在 buildozer.spec 的 exclude_dirs 中），也不影响 pytest 用例。
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import make_jpeg  # noqa: E402
from recorder import build_continuous_encode_command  # noqa: E402


def _emit(title: str, text: str):
    safe = (text or "").replace("%", "%25").replace("\r", "").replace("\n", " ")[:1700]
    print(f"::error title={title}::{safe}", flush=True)


def main() -> int:
    ffmpeg = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").is_file() else "ffmpeg"
    tmp = Path(tempfile.mkdtemp(prefix="diag_cont_"))
    output = tmp / "out.webm"
    log_path = tmp / "ff.log"
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    cmd = build_continuous_encode_command(ffmpeg, port, output, 10.0, True)
    log_handle = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=log_handle, bufsize=0)
    state = {"run": True, "audio": 0, "frames": 0, "audio_err": "", "video_err": ""}

    def audio_loop():
        conn = None
        try:
            conn, _ = server.accept()
            conn.settimeout(10.0)
            chunk = b"\x00" * 3200
            while state["run"]:
                conn.sendall(chunk)
                state["audio"] += len(chunk)
                time.sleep(0.05)
            conn.shutdown(socket.SHUT_WR)
        except Exception as exc:
            state["audio_err"] = repr(exc)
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

    def video_loop():
        try:
            for i in range(70):
                proc.stdin.write(make_jpeg(i, size=(320, 240)))
                proc.stdin.flush()
                state["frames"] = i + 1
                time.sleep(0.09)
        except Exception as exc:
            state["video_err"] = repr(exc)

    threading.Thread(target=audio_loop, daemon=True).start()
    video_thread = threading.Thread(target=video_loop, daemon=True)
    video_thread.start()
    for sec in range(1, 7):
        time.sleep(1.0)
        print(f"t={sec}s frames={state['frames']} audio={state['audio']} "
              f"vt_alive={video_thread.is_alive()} poll={proc.poll()}", flush=True)
        if not video_thread.is_alive() and sec >= 2:
            break

    parts = []
    try:
        out = subprocess.run(
            ["ps", "-Lo", "pid,tid,stat,wchan:24,comm", "-p", str(proc.pid)],
            capture_output=True, text=True, timeout=10,
        ).stdout
        for line in out.splitlines():
            line = " ".join(line.split())
            if line and not line.startswith("PID"):
                parts.append("PS:" + line)
    except Exception as exc:
        parts.append(f"ps_err:{exc}")
    try:
        state["run"] = False
        parts.append(f"frames={state['frames']} audio={state['audio']} "
                     f"audio_err={state['audio_err']} video_err={state['video_err']}")
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip().replace("\n", " / ")
        parts.append("LOG:" + tail[-900:])
        parts.append(f"OUT_SIZE:{output.stat().st_size if output.exists() else 0}")
    except Exception as exc:
        parts.append(f"collect_err:{exc}")
    _emit("FFmpeg pipeline diag", " || ".join(parts))
    try:
        proc.kill()
    except Exception:
        pass
    try:
        log_handle.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # pragma: no cover - CI 诊断脚本兜底
        _emit("FFmpeg pipeline diag script error", repr(exc))
        sys.exit(0)
