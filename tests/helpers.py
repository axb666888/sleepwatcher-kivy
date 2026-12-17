"""测试辅助：合成音频、JPEG 帧与时间戳。"""
import io
import math

import numpy as np
from PIL import Image, ImageDraw

SR = 16000


def pcm_snore(seconds=0.1, amplitude=0.34, freq=90.0):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    rng = np.random.default_rng(int(freq) + n)
    x = amplitude * np.sin(2 * np.pi * freq * t) + 0.12 * amplitude * np.sin(2 * np.pi * freq * 2 * t)
    x = x + rng.normal(0.0, 0.01, n)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def pcm_band_speech(seconds=1.0, seed=7):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, n)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    spec[(freqs < 350) | (freqs > 3200)] = 0
    band = np.fft.irfft(spec, n)
    band = band / (np.std(band) + 1e-9)
    x = band * (0.45 + 0.35 * np.sin(2 * np.pi * 4 * t)) * 0.28
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def pcm_noise(seconds=1.0, seed=3, amplitude=0.15):
    n = int(SR * seconds)
    rng = np.random.default_rng(seed)
    x = rng.normal(0, amplitude, n)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def pcm_silence(seconds=1.0, seed=5):
    n = int(SR * seconds)
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.0005, n)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def make_jpeg(seed=0, size=(640, 480), color=(80, 160, 220)):
    w, h = size
    im = Image.new("RGB", (w, h), (9, 16, 28))
    draw = ImageDraw.Draw(im)
    x = (seed * 23) % max(1, w - 140)
    draw.rectangle((x, 100, x + 120, 330), fill=color)
    draw.ellipse((x + 20, 40, x + 100, 110), fill=(230, 210, 170))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def decode_pcm_seconds(pcm_bytes):
    return len(pcm_bytes) / 2.0 / SR


def hz(dt):
    return 1.0 / max(dt, 1e-6)


def sine_frames():
    return None
