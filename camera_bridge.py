"""Android Camera2 采集桥接（供 MotionPipeline 当摄像头源使用）。

p4a 的 OpenCV 构建关闭了 Java bindings，``cv2.VideoCapture`` 在 Android 上
没有摄像头后端；Kivy 的 camera provider 也不能在纯 Python 工作线程里用。
因此复用 AudioBridge 的模式：Java 侧用一个 HandlerThread 处理全部 Camera2
回调，把最新一帧 YUV_420_888 合成 NV21 缓存起来，Python 侧只做 pull。

pyjnius 的 autoclass 依赖当前 Java 调用栈里的 ClassLoader；采集线程是纯
native 线程，直接 FindClass 会看不到 APK dex 里的 org.sleepwatcher.CameraBridge。
App.on_start 在主线程调用 warmup_camera_bridge() 预加载即可命中全局缓存。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 无 OpenCV 时走 numpy 兜底
    cv2 = None

from pipeline_audio import _log

_BRIDGE_CLASS = None
_BRIDGE_WARMUP_ERROR = ""
_CV2_YUV_FAILED = False


def warmup_camera_bridge() -> bool:
    """在主 Python 线程（有 Java 栈帧）预加载 org.sleepwatcher.CameraBridge。"""
    global _BRIDGE_CLASS, _BRIDGE_WARMUP_ERROR
    if _BRIDGE_CLASS is not None:
        return True
    try:
        from jnius import autoclass  # type: ignore

        _BRIDGE_CLASS = autoclass("org.sleepwatcher.CameraBridge")
        _log("CameraBridge 预热成功")
        return True
    except Exception as exc:
        _BRIDGE_WARMUP_ERROR = str(exc)
        _log(f"CameraBridge 预热失败: {exc}")
        return False


def _bridge():
    """返回已缓存的 Java 类；未预热时尝试即时加载（子线程可能失败）。"""
    if _BRIDGE_CLASS is not None:
        return _BRIDGE_CLASS
    warmup_camera_bridge()
    return _BRIDGE_CLASS


def nv21_to_bgr(data: bytes, width: int, height: int) -> np.ndarray:
    """把紧密排列的 NV21 转成 BGR 帧，供 MotionPipeline 复用现有处理逻辑。"""
    expected = width * height * 3 // 2
    if len(data) < expected:
        raise ValueError(f"NV21 数据长度不足: {len(data)} < {expected}")
    raw = np.frombuffer(data[:expected], dtype=np.uint8)
    global _CV2_YUV_FAILED
    if cv2 is not None and not _CV2_YUV_FAILED:
        try:
            return cv2.cvtColor(raw.reshape((height + height // 2, width)), cv2.COLOR_YUV2BGR_NV21)
        except Exception:
            # 某些裁剪过的 OpenCV 构建缺少 YUV2BGR_NV21，退回 numpy 实现。
            _CV2_YUV_FAILED = True
    # 无 OpenCV（或缺少该颜色转换）时用 numpy 手写 YUV->BGR，保持接口一致
    y = raw[: width * height].reshape(height, width).astype(np.float32)
    vu = raw[width * height :].reshape(height // 2, width // 2, 2)
    u = vu[:, :, 1].astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    v = vu[:, :, 0].astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    b = np.clip(y + 1.772 * u, 0, 255)
    g = np.clip(y - 0.344136 * u - 0.714136 * v, 0, 255)
    r = np.clip(y + 1.402 * v, 0, 255)
    return np.dstack((b, g, r)).astype(np.uint8)


def rotate_bgr(frame: np.ndarray, degrees: int) -> np.ndarray:
    """按 Camera2 的传感器方向补偿，把画面转正（顺时针角度）。"""
    deg = int(degrees) % 360
    if deg == 0:
        return frame
    if cv2 is not None:
        code = {90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(deg)
        if code is not None:
            return cv2.rotate(frame, code)
    # numpy 兜底：np.rot90 为逆时针，顺时针 90 度等价于 k=3
    k = {90: 3, 180: 2, 270: 1}.get(deg)
    return np.rot90(frame, k).copy() if k else frame


class AndroidCameraSource:
    """与 OpenCVCameraSource 同接口的 Android Camera2 帧源。"""

    name = "camera2"

    def __init__(self, width: int = 640, height: int = 480, fps: float = 7.0):
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.rotation = 0
        self._bridge = None
        self._error = ""
        self._frames = 0

    @property
    def error(self) -> str:
        return self._error

    def open(self):
        bridge = _bridge()
        if bridge is None:
            raise RuntimeError(
                f"CameraBridge 未加载（预热诊断: {_BRIDGE_WARMUP_ERROR or '未执行'}）；"
                "请确认 APK 内含 camerabridge recipe"
            )
        try:
            from android import mActivity  # type: ignore
        except Exception as exc:
            raise RuntimeError(f"无法获取 Android Activity: {exc}") from exc
        err = bridge.start(mActivity, self.width, self.height)
        if err:
            raise RuntimeError(f"摄像头启动失败: {err}")
        w, h = int(bridge.width()), int(bridge.height())
        if w <= 0 or h <= 0:
            bridge.stop()
            raise RuntimeError("摄像头返回了无效的帧尺寸")
        self.width, self.height = w, h
        try:
            self.rotation = int(bridge.rotation())
        except Exception:
            self.rotation = 0
        self._bridge = bridge
        self._error = ""
        self._frames = 0
        _log(f"Camera2 采集已启动: {w}x{h} 方向补偿 {self.rotation}°")

    def read(self) -> Optional[np.ndarray]:
        bridge = self._bridge
        if bridge is None:
            return None
        try:
            raw = bridge.read()
        except Exception as exc:
            self._error = f"CameraBridge.read 失败: {exc}"
            return None
        if raw is None:
            err = ""
            try:
                err = str(bridge.error() or "")
            except Exception:
                pass
            if err:
                self._error = err
            return None
        try:
            data = raw.tostring()
        except Exception:
            data = bytes(raw)
        if not data:
            return None
        if len(data) != self.width * self.height * 3 // 2:
            try:
                self._error = str(bridge.error() or "") or (
                    f"帧长度异常: {len(data)} != {self.width * self.height * 3 // 2}"
                )
            except Exception:
                pass
            return None
        try:
            frame = nv21_to_bgr(data, self.width, self.height)
        except Exception as exc:
            self._error = f"NV21 转换失败: {exc}"
            return None
        self._frames += 1
        if self.rotation:
            try:
                frame = rotate_bgr(frame, self.rotation)
            except Exception as exc:
                self._error = f"画面方向校正失败: {exc}"
        if self._frames == 1:
            _log(f"首个摄像头帧到达: {self.width}x{self.height} -> {frame.shape[1]}x{frame.shape[0]}")
        return frame

    def release(self):
        bridge, self._bridge = self._bridge, None
        if bridge is not None:
            try:
                bridge.stop()
                _log(f"Camera2 采集已停止，共 {self._frames} 帧")
            except Exception as exc:
                self._error = f"CameraBridge.stop 失败: {exc}"
