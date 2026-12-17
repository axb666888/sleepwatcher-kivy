"""视频采集、低光增强、姿态/帧差动作识别与体动判定。

体动判定：连续 3 帧动作分数 >= 阈值 -> 输出 turn 检测；姿态模式下分数取
多个人体关键点位移的中位数，单点抖动不会抬高结果；模型缺失时使用帧差备用。
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

try:  # OpenCV 在 PC / Android 均随项目安装
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 无 OpenCV 时仅影响摄像头
    cv2 = None

from camera_bridge import AndroidCameraSource, warmup_camera_bridge
from pipeline_audio import DEFAULT_ASSETS_DIR, TFLiteRunner, TFLiteUnavailable, _is_android

CONFIRM_FRAMES = 3
DEFAULT_FPS = 7.0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
PREVIEW_WIDTH = 320


class MotionPipelineError(RuntimeError):
    pass


# =========================================================================== 低光增强
def enhance_low_light(frame_bgr: np.ndarray):
    """低照度时按亮度做 gamma 提亮，返回 (增强后的 BGR, 原平均亮度, 是否增强)。"""
    if cv2 is None:
        return frame_bgr, 128.0, False
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        luma = float(gray.mean())
    except Exception:
        return frame_bgr, 128.0, False
    if luma >= 50.0:
        return frame_bgr, luma, False
    gamma = max(0.42, min(0.90, 0.42 + luma / 110.0))
    table = np.array(
        [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
        dtype=np.uint8,
    )
    enhanced = cv2.LUT(frame_bgr, table)
    # 极暗画面在提亮后再做一次温和的对比度拉伸（限制幅度，避免放大噪点）
    if luma < 18.0:
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.08, beta=4)
    return enhanced, luma, True


# =========================================================================== 动作估计器
class FrameDiffEstimator:
    """无需模型的帧差动作分数（0~100），带自适应底噪基线。"""

    source = "frame_diff"

    def __init__(self, width: int = 160, height: int = 120):
        self.width = width
        self.height = height
        self._prev = None
        self._baseline: Optional[float] = None

    def reset(self):
        self._prev = None
        self._baseline = None

    def _to_gray_small(self, rgb_frame: np.ndarray) -> np.ndarray:
        if cv2 is not None:
            gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
            small = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        arr = np.asarray(rgb_frame, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
        step_y = max(1, arr.shape[0] // self.height)
        step_x = max(1, arr.shape[1] // self.width)
        return arr[::step_y, ::step_x][: self.height, : self.width].astype(np.float32)

    def measure(self, rgb_frame: np.ndarray, ts: float):
        gray = self._to_gray_small(rgb_frame)
        if self._prev is None or self._prev.shape != gray.shape:
            self._prev = gray
            return 0.0, None
        diff = gray - self._prev
        # 自动曝光/低光 gamma 增强会让整帧一起变亮或变暗，减去全局均值后只保留
        # 结构性变化，避免「画面整体亮度跳一下」被误判成翻身/体动。
        mean_diff = float(np.mean(np.abs(diff - float(np.mean(diff)))))
        self._prev = gray
        if self._baseline is None:
            self._baseline = mean_diff
            return 0.0, None
        delta = max(0.0, mean_diff - self._baseline * 1.15 - 0.6)
        # 基线缓慢跟随（只小幅吸收持续变化，避免把翻身本身学成背景）
        self._baseline = 0.94 * self._baseline + 0.06 * mean_diff
        score = float(min(100.0, delta * 2.8))
        return score, None


class PoseTFLiteEstimator:
    """单模型姿态估计适配器（33 关键点，见 assets/tflite/README.md 契约）。"""

    source = "pose_tflite"

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.runner = TFLiteRunner(self.model_path)
        shape = self.runner.input_shape
        if len(shape) != 4 or int(shape[-1]) != 3:
            raise TFLiteUnavailable(f"pose 模型输入需为 [1,H,W,3] NHWC，实际 {shape}")
        self.input_h = int(shape[1])
        self.input_w = int(shape[2])
        if self.input_h < 32 or self.input_w < 32:
            raise TFLiteUnavailable(f"pose 模型输入尺寸过小: {shape}")
        numel = int(self.runner.output_numel)
        if numel % 33 != 0 or numel // 33 not in (3, 4, 5):
            raise TFLiteUnavailable(
                f"pose 模型需输出 33x3/4/5 关键点（[1,33,3] 等），实际 {self.runner.output_shape}"
            )
        self.cols = numel // 33
        self._prev_points: Optional[np.ndarray] = None

    def reset(self):
        self._prev_points = None

    def _preprocess(self, rgb_frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("OpenCV 不可用，无法预处理姿态模型输入")
        resized = cv2.resize(rgb_frame, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        return resized.astype(np.float32) / 255.0

    @staticmethod
    def normalize_points(raw: np.ndarray, cols: int, input_w: int, input_h: int) -> np.ndarray:
        """把 [33, cols] 输出整理为 [33, 3]（x, y, visibility），坐标归一化到 0..1。"""
        arr = np.asarray(raw, dtype=np.float32).reshape(33, cols)
        x = arr[:, 0].astype(np.float64)
        y = arr[:, 1].astype(np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        if np.any(finite) and (np.nanmax(np.abs(x[finite])) > 2.0 or np.nanmax(np.abs(y[finite])) > 2.0):
            # 像素坐标输出 -> 按输入尺寸归一化
            x = x / max(1.0, float(input_w))
            y = y / max(1.0, float(input_h))
        if cols >= 4:
            vis = arr[:, 3].astype(np.float64)
            if cols >= 5:
                vis = vis * arr[:, 4].astype(np.float64)
            vis = np.where(np.isfinite(vis), vis, 0.0)
        else:
            vis = np.ones(33, dtype=np.float64)
        vis = np.clip(vis, 0.0, 1.0)
        x = np.where(finite, x, 0.0)
        y = np.where(finite, y, 0.0)
        return np.stack([x, y, vis], axis=1).astype(np.float32)

    @staticmethod
    def score_from_points(prev_points: Optional[np.ndarray], curr_points: np.ndarray) -> tuple[float, np.ndarray]:
        """基于关键点位移中位数的动作分数：0~100（相当于画面宽高的百分比）。"""
        valid_vis = curr_points[:, 2] >= 0.25
        if prev_points is None or prev_points.shape != curr_points.shape:
            return 0.0, curr_points
        valid = valid_vis & (prev_points[:, 2] >= 0.25)
        if int(np.sum(valid)) < 4:
            return 0.0, curr_points
        dx = curr_points[valid, 0].astype(np.float64) - prev_points[valid, 0].astype(np.float64)
        dy = curr_points[valid, 1].astype(np.float64) - prev_points[valid, 1].astype(np.float64)
        dist = np.sqrt(dx * dx + dy * dy)
        # 中位数天然过滤单点跳变；只有至少 4 个有效点参与
        score = float(np.clip(np.median(dist) * 100.0, 0.0, 100.0))
        return score, curr_points

    def measure(self, rgb_frame: np.ndarray, ts: float):
        features = self._preprocess(rgb_frame)
        output = self.runner.predict(features.reshape(self.runner.input_shape))
        points = self.normalize_points(output, self.cols, self.input_w, self.input_h)
        score, points = self.score_from_points(self._prev_points, points)
        self._prev_points = points
        return score, points


# =========================================================================== 摄像头输入
class OpenCVCameraSource:
    name = "opencv"

    def __init__(self, index: int = 0, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT,
                 fps: float = DEFAULT_FPS):
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._cap = None

    def open(self):
        if cv2 is None:
            raise RuntimeError("OpenCV 不可用，无法打开摄像头")
        cap = cv2.VideoCapture(self.index)
        if not cap or not cap.isOpened():
            try:
                if cap:
                    cap.release()
            except Exception:
                pass
            raise RuntimeError("摄像头打开失败（可能被占用或未授权）")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._cap = cap

    def read(self):
        if self._cap is None:
            return None
        try:
            ok, frame = self._cap.read()
        except Exception:
            return None
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return None
        return frame

    def release(self):
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


# =========================================================================== 视频管线
class MotionPipeline:
    def __init__(
        self,
        config: dict,
        assets_dir=None,
        on_video_frame: Optional[Callable[[bytes, float], None]] = None,
        on_preview: Optional[Callable[[float, np.ndarray], None]] = None,
        on_motion_sample: Optional[Callable[[float, float, float], None]] = None,
        on_detection: Optional[Callable[[dict], None]] = None,
        on_status: Optional[Callable[[dict], None]] = None,
        source=None,
        estimator=None,
        clock: Callable[[], float] = time.time,
        fps: float = DEFAULT_FPS,
        camera_index: int = 0,
        camera_width: int = DEFAULT_WIDTH,
        camera_height: int = DEFAULT_HEIGHT,
        pace: bool = True,
    ):
        self.config = dict(config or {})
        self.assets_dir = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
        self.clock = clock
        self.fps = max(1.0, float(fps))
        self.pace = bool(pace)
        self.on_video_frame = on_video_frame
        self.on_preview = on_preview
        self.on_motion_sample = on_motion_sample
        self.on_detection = on_detection
        self.on_status = on_status

        self._lock = threading.RLock()
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._threshold = float(self.config.get("motion_threshold", 12.0))
        self._detect_enabled = False
        self._conf_reset = True
        self._recent_flags: list[tuple[float, bool]] = []
        self.video_error = ""
        self.low_light = False
        self.last_score = 0.0

        # ---- 摄像头源
        # OpenCV 的 p4a 构建关闭了 java bindings，videoio 没有 Android camera backend，
        # 调用 VideoCapture 有 native 崩溃风险；Android 走 Camera2 + Java 桥接的帧源。
        if source is not None:
            self._source = source
        elif _is_android():
            self._source = AndroidCameraSource(camera_width, camera_height, self.fps)
        else:
            self._source = OpenCVCameraSource(camera_index, camera_width, camera_height, self.fps)
        self.source_name = str(getattr(self._source, "name", "camera"))
        # 保留字段供状态/契约使用：现在 Android 也有真实帧源，不再硬降级。
        self.camera_disabled = False

        # ---- 动作估计器：优先 TFLite Pose，失败自动帧差备用
        self._custom_estimator = estimator is not None
        self.estimator = estimator
        self.model_reason = ""
        if self.estimator is None:
            model_path = self.assets_dir / "tflite" / "pose.tflite"
            try:
                self.estimator = PoseTFLiteEstimator(model_path)
            except Exception as exc:
                self.model_reason = str(exc)
                self.estimator = FrameDiffEstimator()
        self.model_source = str(getattr(self.estimator, "source", "custom"))
        self._status_emitted_error = ""

    # ------------------------------------------------------------- 状态/配置
    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def motion_model_source(self) -> str:
        return self.model_source

    def status_info(self) -> dict:
        return {
            "video_source": self.source_name,
            "video_error": self.video_error,
            "low_light": self.low_light,
            "motion_model": self.model_source,
            "motion_model_reason": self.model_reason,
            "threshold": self._threshold,
            "fps": self.fps,
        }

    def _emit_status(self):
        if self.on_status:
            try:
                self.on_status(self.status_info())
            except Exception:
                pass

    def set_threshold(self, value: float):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if math.isfinite(value):
            self._threshold = max(1.0, min(60.0, value))

    def set_detection_enabled(self, enabled: bool):
        with self._lock:
            self._detect_enabled = bool(enabled)
            self._conf_reset = True
            self._recent_flags = []

    def _fallback_estimator(self, reason: str):
        if self.model_source == "frame_diff":
            return
        self.model_reason = reason
        self.estimator = FrameDiffEstimator()
        self.model_source = "frame_diff"
        self._emit_status()

    # ------------------------------------------------------------- 生命周期
    def start(self):
        with self._lock:
            if self._running.is_set():
                return
            self._running.set()
            self.video_error = ""
            self._status_emitted_error = ""
            self._recent_flags = []
            self._conf_reset = True
            if self.camera_disabled:
                self._set_video_error("Android 摄像头采集未启用 · 仅音频监测")
            else:
                if isinstance(self._source, AndroidCameraSource):
                    # start() 由 UI 主线程调用，此处仍有 Java 栈帧，可用于预加载类。
                    warmup_camera_bridge()
                self._thread = threading.Thread(target=self._loop, name="motion-pipeline", daemon=True)
                self._thread.start()
        self._emit_status()

    def stop(self):
        self._running.clear()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=4.0)
        try:
            self._source.release()
        except Exception:
            pass

    # ------------------------------------------------------------- 采集循环
    def _open_source(self) -> bool:
        try:
            self._source.open()
        except Exception as exc:
            detail = f"摄像头不可用：{exc}"
            source_error = getattr(self._source, "error", "")
            if source_error:
                detail = f"{detail}（{source_error}）"
            self._set_video_error(detail)
            return False
        if self.video_error:
            self.video_error = ""
            self._emit_status()
        return True

    def _set_video_error(self, message: str):
        self.video_error = message
        if self._status_emitted_error != message:
            self._status_emitted_error = message
            self._emit_status()

    def _loop(self):
        opened = False
        next_open = 0.0
        failures = 0
        interval = 1.0 / self.fps
        next_frame = time.monotonic()
        while self._running.is_set():
            if not opened:
                now = time.monotonic()
                if now < next_open:
                    time.sleep(min(0.1, next_open - now))
                    continue
                if not self._open_source():
                    next_open = time.monotonic() + 5.0
                    continue
                opened = True
                failures = 0
                next_frame = time.monotonic()

            frame = None
            try:
                frame = self._source.read()
            except Exception:
                frame = None
            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                failures += 1
                if failures >= 12:
                    opened = False
                    failures = 0
                    try:
                        self._source.release()
                    except Exception:
                        pass
                    source_error = getattr(self._source, "error", "")
                    hint = f"（{source_error}）" if source_error else ""
                    self._set_video_error(f"摄像头读取中断，正在重试…{hint}")
                    next_open = time.monotonic() + 2.0
                else:
                    time.sleep(0.05)
                continue

            if not self._running.is_set():
                break
            ts = float(self.clock())
            try:
                self._process_frame(frame, ts)
            except Exception as exc:
                self._set_video_error(f"视频处理异常：{exc}")
                if self._running.is_set():
                    time.sleep(0.05)

            if self.pace:
                next_frame += interval
                remaining = next_frame - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                elif remaining < -interval * 3:
                    next_frame = time.monotonic()

    def _encode_jpeg(self, frame_bgr: np.ndarray) -> Optional[bytes]:
        if cv2 is None:
            return None
        try:
            ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            return encoded.tobytes() if ok else None
        except Exception:
            return None

    def _make_preview(self, rgb_frame: np.ndarray) -> np.ndarray:
        if cv2 is None:
            step = max(1, rgb_frame.shape[1] // PREVIEW_WIDTH)
            return rgb_frame[::step, ::step].copy()
        h, w = rgb_frame.shape[:2]
        target_w = min(PREVIEW_WIDTH, w)
        target_h = max(1, int(round(h * target_w / max(1, w))))
        return cv2.resize(rgb_frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def _process_frame(self, frame_bgr: np.ndarray, ts: float):
        frame_bgr = np.asarray(frame_bgr)
        if frame_bgr.ndim == 2:
            frame_bgr = np.repeat(frame_bgr[..., None], 3, axis=2)
        if frame_bgr.shape[2] == 4:
            frame_bgr = frame_bgr[:, :, :3]
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)

        enhanced_bgr, luma, enhanced = enhance_low_light(frame_bgr)
        self.low_light = enhanced
        if cv2 is not None:
            rgb_full = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb_full = enhanced_bgr[:, :, ::-1].copy()

        # 预览（缩小的 RGB）与录制（JPEG）使用同一帧
        try:
            preview = self._make_preview(rgb_full)
            if self.on_preview:
                self.on_preview(ts, preview)
        except Exception:
            pass
        jpeg = self._encode_jpeg(enhanced_bgr)
        if jpeg and self.on_video_frame:
            try:
                self.on_video_frame(jpeg, ts)
            except Exception:
                pass

        # 动作分数
        score = 0.0
        try:
            score, _points = self.estimator.measure(rgb_full, ts)
            score = float(max(0.0, min(100.0, score)))
        except Exception as exc:
            if self.model_source != "frame_diff":
                self._fallback_estimator(f"姿态模型推理失败，已切换帧差备用：{exc}")
                try:
                    score, _points = self.estimator.measure(rgb_full, ts)
                    score = float(max(0.0, min(100.0, score)))
                except Exception:
                    score = 0.0
            else:
                score = 0.0
        self.last_score = score

        threshold = self._threshold
        if self.on_motion_sample:
            try:
                self.on_motion_sample(ts, score, threshold)
            except Exception:
                pass

        with self._lock:
            if self._conf_reset:
                self._recent_flags = []
                self._conf_reset = False
            enabled = self._detect_enabled
            if not enabled:
                # 校准阶段仍记录滑动窗，但启用时会清空
                self._recent_flags.append((ts, score >= threshold))
                if len(self._recent_flags) > CONFIRM_FRAMES:
                    self._recent_flags.pop(0)
                return
            self._recent_flags.append((ts, score >= threshold))
            if len(self._recent_flags) > CONFIRM_FRAMES:
                self._recent_flags.pop(0)
            confirmed = len(self._recent_flags) == CONFIRM_FRAMES and all(flag for _t, flag in self._recent_flags)
            start_ts = self._recent_flags[0][0] if confirmed else ts

        if confirmed and self.on_detection and self._running.is_set():
            confidence = max(0.55, min(0.99, 0.55 + 0.44 * min(1.0, score / max(threshold * 2.0, 1e-6))))
            payload = {
                "type": "turn",
                "start_ts": float(start_ts),
                "end_ts": float(ts),
                "confidence": float(confidence),
                "source": "video",
            }
            try:
                self.on_detection(payload)
            except Exception:
                pass
