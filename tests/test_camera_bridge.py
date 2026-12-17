"""Android Camera2 桥接的 PC 侧逻辑测试（无需设备）。"""
import sys
import types

import numpy as np
import pytest

import camera_bridge as cb


class _Raw:
    """模拟 pyjnius 把 Java byte[] 转成的 ByteArray。"""

    def __init__(self, data):
        self._data = data

    def tostring(self):
        return self._data


class _FakeBridge:
    def __init__(self, frames, width=64, height=48, error="", start_error=""):
        self._frames = list(frames)
        self.width_v, self.height_v = width, height
        self.error_v = error
        self.start_error = start_error
        self.stopped = False
        self.started_with = None

    def start(self, ctx, w, h):
        self.started_with = (ctx, w, h)
        return self.start_error

    def width(self):
        return self.width_v

    def height(self):
        return self.height_v

    def error(self):
        return self.error_v

    def read(self):
        if not self._frames:
            return None
        return _Raw(self._frames.pop(0))

    def stop(self):
        self.stopped = True


def _nv21(width=64, height=48, y=128, u=128, v=128):
    plane_y = np.full((height, width), y, np.uint8)
    vu = np.full((height // 2, width // 2, 2), 0, np.uint8)
    vu[:, :, 0] = v
    vu[:, :, 1] = u
    return plane_y.tobytes() + vu.tobytes()


@pytest.fixture
def android_module(monkeypatch):
    fake = types.ModuleType("android")
    fake.mActivity = object()
    monkeypatch.setitem(sys.modules, "android", fake)
    return fake


def test_nv21_to_bgr_cv2_and_numpy_agree(monkeypatch):
    data = _nv21(y=140, u=100, v=170)
    monkeypatch.setattr(cb, "_CV2_YUV_FAILED", False)
    fast = cb.nv21_to_bgr(data, 64, 48)
    assert fast.shape == (48, 64, 3) and fast.dtype == np.uint8
    monkeypatch.setattr(cb, "_CV2_YUV_FAILED", True)
    slow = cb.nv21_to_bgr(data, 64, 48)
    assert slow.shape == fast.shape
    # OpenCV 内部用 studio-swing 系数并做整数查表，与标准 BT.601 full-range
    # 公式在饱和色上有十几级偏差；降级实现只需保证画面可用，不做逐像素等价。
    assert np.abs(fast.astype(int) - slow.astype(int)).max() <= 16
    assert not np.allclose(fast[:, :, 0], fast[:, :, 2]), "彩色 V/U 应影响 B/R 通道"


def test_nv21_to_bgr_rejects_short_data():
    with pytest.raises(ValueError):
        cb.nv21_to_bgr(b"\x00" * 10, 64, 48)


def test_android_camera_source_read_loop(monkeypatch, android_module):
    bridge = _FakeBridge([_nv21(), _nv21(y=100), None])
    monkeypatch.setattr(cb, "_BRIDGE_CLASS", bridge)
    src = cb.AndroidCameraSource(64, 48)
    src.open()
    assert bridge.started_with == (android_module.mActivity, 64, 48)
    assert src.name == "camera2"
    first = src.read()
    assert first is not None and first.shape == (48, 64, 3)
    assert src.read() is not None
    assert src.read() is None
    assert src.error == ""
    src.release()
    assert bridge.stopped and src._bridge is None


def test_android_camera_source_bad_length_and_error(monkeypatch, android_module):
    monkeypatch.setattr(cb, "_BRIDGE_CLASS", _FakeBridge([b"\x00" * 5], error="camera disconnected"))
    src = cb.AndroidCameraSource(64, 48)
    src.open()
    assert src.read() is None
    assert src.error == "camera disconnected"


def test_android_camera_source_start_failure(monkeypatch, android_module):
    monkeypatch.setattr(cb, "_BRIDGE_CLASS", _FakeBridge([], start_error="CAMERA permission denied"))
    src = cb.AndroidCameraSource(64, 48)
    with pytest.raises(RuntimeError, match="摄像头启动失败"):
        src.open()


def test_warmup_requires_java_helper(monkeypatch):
    monkeypatch.setattr(cb, "_BRIDGE_CLASS", None)
    assert cb.warmup_camera_bridge() is False
    assert "CameraBridge" in cb._BRIDGE_WARMUP_ERROR or cb._BRIDGE_WARMUP_ERROR
    monkeypatch.setattr(cb, "_BRIDGE_CLASS", object())
    assert cb.warmup_camera_bridge() is True


def test_motion_pipeline_selects_camera2_on_android(monkeypatch):
    import pipeline_motion as pm

    monkeypatch.setattr(pm, "_is_android", lambda: True)
    pipe = pm.MotionPipeline({}, pace=False)
    assert isinstance(pipe._source, cb.AndroidCameraSource)
    assert pipe.source_name == "camera2"
    assert pipe.camera_disabled is False
