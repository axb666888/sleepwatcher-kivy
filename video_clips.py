"""纯 Python 的 MJPEG/AVI 事件片段写入（不依赖 FFmpeg / 原生编码器）。

Camera2 帧在管线里已经是 JPEG（``MotionPipeline._encode_jpeg``），所以把若干
JPEG 直接封进标准 AVI 容器即可得到一个可回放的视频片段：RIFF/AVI + avih +
strl(strh/strf) + movi(00dc) + idx1。ffpyplayer（Kivy 视频 Provider）与系统
播放器都能解 MJPG 流。

提供 ``write_mjpeg_avi`` 与 ``jpeg_size`` 两个无副作用函数，便于单测用真实
ffprobe / ffpyplayer 验证产物。
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterable

AVI_HASINDEX = 0x10
_CHUNK_ID = b"00dc"


def jpeg_size(data: bytes):
    """从 JPEG SOF 标记读出 (width, height)，解析失败返回 None。"""
    if not data or data[:2] != b"\xff\xd8":
        return None
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            break
        length = struct.unpack_from(">H", data, i)[0]
        if length < 2 or i + length > n:
            break
        # SOF0/1/2/3/5/6/7/9/10/11/13/14/15，跳过 C4/C8/CC 等 DHT/JPG 标记
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if length >= 7:
                h, w = struct.unpack_from(">HH", data, i + 3)
                return int(w), int(h)
            return None
        i += length
    return None


def _chunk(ckid: bytes, payload: bytes) -> bytes:
    out = ckid + struct.pack("<I", len(payload)) + payload
    if len(payload) % 2:
        out += b"\x00"
    return out


def _list(ckid: bytes, payload: bytes) -> bytes:
    return b"LIST" + struct.pack("<I", 4 + len(payload)) + ckid + payload


def _avih(frames: int, fps: float, width: int, height: int, max_bytes: int) -> bytes:
    micro = int(round(1_000_000 / fps)) if fps > 0 else 0
    return struct.pack(
        "<14I",
        micro,                       # dwMicroSecPerFrame
        int(max_bytes * fps),          # dwMaxBytesPerSec
        0,                            # dwPaddingGranularity
        AVI_HASINDEX,                 # dwFlags
        frames,                       # dwTotalFrames
        0,                            # dwInitialFrames
        1,                            # dwStreams
        max_bytes,                    # dwSuggestedBufferSize
        width, height,
        0, 0, 0, 0,                   # dwReserved[4]
    )


def _strh(frames: int, fps: float, max_bytes: int, width: int, height: int) -> bytes:
    # AVIStreamHeader = 56 字节：8(fcc) + 8(flags/priority/lang) + 32(8 DWORD) + 8(rcFrame)
    return (
        b"vids" + b"MJPG" +
        struct.pack("<IHH", 0, 0, 0) +
        struct.pack(
            "<8I",
            0,                        # dwInitialFrames
            1,                        # dwScale
            max(1, int(round(fps))), # dwRate
            0,                        # dwStart
            frames,                   # dwLength
            max_bytes,                # dwSuggestedBufferSize
            0xFFFFFFFF,               # dwQuality (default)
            0,                        # dwSampleSize
        ) +
        struct.pack("<hhhh", 0, 0, width, height)
    )


def _strf(width: int, height: int, max_bytes: int) -> bytes:
    return struct.pack(
        "<IiiHH4sIiiII",
        40,                           # biSize
        width, height,                 # biWidth, biHeight
        1, 24,                        # biPlanes, biBitCount
        b"MJPG",                      # biCompression
        max_bytes,                    # biSizeImage
        0, 0, 0, 0,
    )


def write_mjpeg_avi(path, frames: Iterable[bytes], fps: float = 7.0,
                   width: int = 0, height: int = 0) -> dict:
    """把 JPEG 帧写成 AVI，返回 {"path","frames","fps","width","height","duration","size_bytes"}。"""
    frames = [f for f in frames if f and f[:2] == b"\xff\xd8"]
    if not frames:
        raise ValueError("没有可用的 JPEG 帧")
    fps = max(1.0, float(fps))
    size = jpeg_size(frames[0])
    if size is None:
        raise ValueError("无法从 JPEG 解析画面尺寸")
    width = int(width) or size[0]
    height = int(height) or abs(size[1])
    max_bytes = max(len(f) for f in frames)
    count = len(frames)

    movi_payload = bytearray()
    index = bytearray()
    offset = 0  # 相对 movi 数据区（'movi' 四字符之后）起始
    for data in frames:
        chunk = _chunk(_CHUNK_ID, data)
        movi_payload += chunk
        index += b"00dc" + struct.pack("<III", AVI_HASINDEX, offset, len(data))
        offset += len(chunk)

    hdrl = _list(
        b"hdrl",
        _chunk(b"avih", _avih(count, fps, width, height, max_bytes)) +
        _list(
            b"strl",
            _chunk(b"strh", _strh(count, fps, max_bytes, width, height)) +
            _chunk(b"strf", _strf(width, height, max_bytes)),
        ),
    )
    body = b"AVI " + hdrl + _list(b"movi", bytes(movi_payload)) + _chunk(b"idx1", bytes(index))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "wb") as handle:
        handle.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    tmp.replace(out)
    return {
        "path": str(out),
        "frames": count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": count / fps,
        "size_bytes": out.stat().st_size,
    }


__all__ = ["write_mjpeg_avi", "jpeg_size"]
