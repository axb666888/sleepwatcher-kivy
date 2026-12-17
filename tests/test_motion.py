import threading
import time

import numpy as np
import pytest

from pipeline_motion import (
    FrameDiffEstimator, MotionPipeline, PoseTFLiteEstimator,
    enhance_low_light,
)


class GateFrameSource:
    name = "fake_camera"

    def __init__(self, frames, block=True, fail_open=False):
        self.frames = frames
        self.block = block
        self.fail_open = fail_open
        self.allow = threading.Event()
        self.stopped = threading.Event()
        self.idx = 0
        self.opened = False
        self.released = False
        if not block:
            self.allow.set()

    def open(self):
        if self.fail_open:
            raise RuntimeError("camera busy")
        self.opened = True

    def read(self):
        if self.block and not self.allow.is_set():
            self.allow.wait(timeout=5.0)
        if self.stopped.is_set() or self.released:
            return None
        if self.idx >= len(self.frames):
            self.stopped.wait(timeout=0.02)
            return None
        frame = self.frames[self.idx]
        self.idx += 1
        return frame

    def release(self):
        self.released = True


class SeqEstimator:
    source = "pose_tflite"

    def __init__(self, scores, fail=False):
        self.scores = list(scores)
        self.i = 0
        self.fail = fail
        self._lock = threading.Lock()

    def measure(self, rgb_frame, ts):
        if self.fail:
            raise RuntimeError("pose boom")
        with self._lock:
            score = self.scores[min(self.i, len(self.scores) - 1)]
            self.i += 1
            return float(score), None


class StepClock:
    def __init__(self, start=1000.0, step=0.14):
        self.t = start
        self.step = step
        self.calls = 0

    def __call__(self):
        value = self.t + self.calls * self.step
        self.calls += 1
        return value


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _frames(n, h=120, w=160):
    frames = []
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 1] = 20
        frame[30:90, max(0, 10 + i * 12): max(20, 50 + i * 12)] = (80, 140, 210)
        frames.append(frame)
    return frames


# --------------------------------------------------------------------------- 组件
def test_low_light_enhancement_brightens_dark_frame():
    dark = np.full((60, 80, 3), 8, dtype=np.uint8)
    enhanced, luma, flag = enhance_low_light(dark)
    assert flag is True and luma < 20
    assert float(enhanced.mean()) > float(dark.mean()) * 2
    bright = np.full((60, 80, 3), 140, dtype=np.uint8)
    _same, luma2, flag2 = enhance_low_light(bright)
    assert flag2 is False and luma2 == pytest.approx(140.0, abs=1.0)


def test_pose_point_normalization_and_single_point_filter():
    raw = np.zeros((1, 33, 3), dtype=np.float32)
    raw[0, :, 0] = 0.5
    raw[0, :, 1] = 0.5
    pts = PoseTFLiteEstimator.normalize_points(raw, 3, 256, 256)
    assert pts.shape == (33, 3) and np.allclose(pts[:, 2], 1.0)
    static, prev = PoseTFLiteEstimator.score_from_points(None, pts)
    assert static == 0.0
    static2, _ = PoseTFLiteEstimator.score_from_points(prev, pts.copy())
    assert static2 == 0.0
    moved = pts.copy()
    moved[:, 0] += 0.20
    moved[:, 1] += 0.05
    score, _ = PoseTFLiteEstimator.score_from_points(pts, moved)
    assert score == pytest.approx(np.hypot(0.20, 0.05) * 100.0, abs=1.0)
    # 单个关键点大幅跳变，其余点不动 -> 中位数位移仍为 0
    jitter = pts.copy()
    jitter[0, 0] += 0.8
    score_jitter, _ = PoseTFLiteEstimator.score_from_points(pts, jitter)
    assert score_jitter == pytest.approx(0.0, abs=1e-6)
    # 可见度过滤：可见点少于 4 个时不出分
    hidden = pts.copy()
    hidden[:, 2] = 0.05
    hidden[0, 2] = 1.0
    hidden[0, 0] += 0.5
    score_hidden, _ = PoseTFLiteEstimator.score_from_points(pts, hidden)
    assert score_hidden == 0.0
    # 像素坐标自动归一化且带 visibility 列
    raw4 = np.zeros((33, 4), dtype=np.float32)
    raw4[:, 0] = 128.0
    raw4[:, 1] = 64.0
    raw4[:, 3] = 0.9
    pts4 = PoseTFLiteEstimator.normalize_points(raw4, 4, 256, 256)
    assert np.allclose(pts4[:, 0], 128.0 / 256.0) and np.allclose(pts4[:, 2], 0.9)
    with pytest.raises(Exception):
        PoseTFLiteEstimator.normalize_points(np.zeros((10, 3), dtype=np.float32), 3, 256, 256)


def test_frame_diff_estimator_scores_motion_not_static_noise():
    est = FrameDiffEstimator()
    rng = np.random.default_rng(1)
    static = rng.integers(25, 35, size=(120, 160, 3), dtype=np.uint8)
    for _ in range(8):
        score, _ = est.measure(static, 0.0)
    assert score < 3.0
    moving = static.copy()
    moving[20:100, 40:100] = (200, 220, 240)
    score_move, _ = est.measure(moving, 0.1)
    assert score_move > 12.0
    # 同一画面继续输入，分数回落
    score_after, _ = est.measure(moving.copy(), 0.2)
    assert score_after < 3.0
    # 重置后首帧得分为 0
    est.reset()
    assert est.measure(moving, 0.3)[0] == 0.0


# --------------------------------------------------------------------------- MotionPipeline
def test_motion_pipeline_requires_three_consecutive_frames(tmp_path):
    frames = _frames(8)
    source = GateFrameSource(frames)
    clock = StepClock()
    detections, samples, previews, jpegs, statuses = [], [], [], [], []
    det_event = threading.Event()

    def on_det(payload):
        detections.append(payload)
        det_event.set()

    pipe = MotionPipeline(
        {"motion_threshold": 12.0}, assets_dir=tmp_path / "assets",
        on_video_frame=lambda jpeg, ts: jpegs.append(jpeg),
        on_preview=lambda ts, rgb: previews.append((ts, rgb)),
        on_motion_sample=lambda ts, score, thr: samples.append((ts, score, thr)),
        on_detection=on_det, on_status=statuses.append,
        source=source, estimator=SeqEstimator([5, 20, 20, 20, 8, 5, 0, 0]),
        clock=clock, fps=50, pace=False,
    )
    pipe.start()
    pipe.set_detection_enabled(True)
    source.allow.set()
    assert det_event.wait(3.0), "连续三帧超阈值未触发体动"
    assert _wait_until(lambda: source.idx >= len(frames) and len(samples) >= len(frames), 3.0)
    time.sleep(0.1)
    pipe.stop()
    assert len(detections) == 1, f"只应在第 4 帧确认一次: {detections}"
    det = detections[0]
    assert det["type"] == "turn" and det["source"] == "video"
    assert det["start_ts"] == pytest.approx(1000.0 + 1 * 0.14, abs=1e-6)
    assert det["end_ts"] == pytest.approx(1000.0 + 3 * 0.14, abs=1e-6)
    assert 0.55 <= det["confidence"] <= 0.99
    # 曲线样本与录制帧、预览
    assert len(samples) >= 4 and samples[1][1] == 20.0 and samples[0][2] == 12.0
    assert len(jpegs) >= 4 and jpegs[0][:2] == b"\xff\xd8"
    assert previews and previews[0][1].ndim == 3 and previews[0][1].shape[2] == 3
    assert statuses and statuses[0]["video_source"] == "fake_camera"


def test_motion_pipeline_no_event_when_two_frames_only(tmp_path):
    frames = _frames(6)
    source = GateFrameSource(frames)
    detections = []
    pipe = MotionPipeline(
        {"motion_threshold": 12.0}, assets_dir=tmp_path / "assets",
        on_detection=detections.append, source=source,
        estimator=SeqEstimator([30, 30, 5, 30, 30, 5]),
        clock=StepClock(), fps=50, pace=False,
    )
    pipe.start()
    pipe.set_detection_enabled(True)
    source.allow.set()
    assert _wait_until(lambda: source.idx >= len(frames), 3.0)
    time.sleep(0.2)
    pipe.stop()
    # 序列 30,30,5,30,30,5：从没有连续 3 帧超阈值
    assert detections == []


def test_motion_pipeline_falls_back_when_estimator_fails(tmp_path):
    frames = _frames(5)
    source = GateFrameSource(frames)
    statuses = []
    jpegs = []
    pipe = MotionPipeline(
        {"motion_threshold": 12.0}, assets_dir=tmp_path / "assets",
        on_video_frame=lambda jpeg, ts: jpegs.append(jpeg), on_status=statuses.append,
        source=source, estimator=SeqEstimator([0], fail=True), clock=StepClock(), fps=50, pace=False,
    )
    pipe.start()
    pipe.set_detection_enabled(True)
    source.allow.set()
    assert _wait_until(lambda: pipe.model_source == "frame_diff" and not pipe.video_error, 3.0)
    assert _wait_until(lambda: source.idx >= len(frames), 3.0)
    time.sleep(0.15)
    pipe.stop()
    info = pipe.status_info()
    assert info["motion_model"] == "frame_diff" and "pose boom" in info["motion_model_reason"]
    assert any(s.get("motion_model") == "frame_diff" for s in statuses)
    assert jpegs, "备用模式下录制帧仍应输出"


def test_motion_pipeline_camera_open_failure_reports_status(tmp_path):
    source = GateFrameSource([], fail_open=True)
    statuses = []
    pipe = MotionPipeline(
        {"motion_threshold": 12.0}, assets_dir=tmp_path / "assets",
        on_status=statuses.append, source=source, estimator=SeqEstimator([0]),
        clock=StepClock(), fps=20, pace=False,
    )
    pipe.start()
    assert _wait_until(lambda: bool(pipe.video_error), 2.0)
    pipe.stop()
    assert pipe.video_error and "摄像头" in pipe.video_error
    assert any("video_error" in s and s["video_error"] for s in statuses)


def test_motion_sample_during_calibration_does_not_emit(tmp_path):
    frames = _frames(6)
    source = GateFrameSource(frames)
    detections, samples = [], []
    pipe = MotionPipeline(
        {"motion_threshold": 12.0}, assets_dir=tmp_path / "assets",
        on_detection=detections.append,
        on_motion_sample=lambda ts, s, thr: samples.append(s),
        source=source, estimator=SeqEstimator([50, 50, 50, 50, 50, 50]),
        clock=StepClock(), fps=50, pace=False,
    )
    pipe.start()
    source.allow.set()
    assert _wait_until(lambda: source.idx >= len(frames), 3.0)
    time.sleep(0.15)
    pipe.stop()
    assert detections == []
    assert samples and max(samples) == 50.0
