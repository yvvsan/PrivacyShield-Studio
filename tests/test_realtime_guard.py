"""实时摄像头与虚拟摄像头隐私守护（Phase 2）自动化测试。"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["PSS_MOCK_ENGINE"] = "1"
_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="pss_realtime_test_"))
os.environ["PSS_STORAGE_DIR"] = str(_TEST_STORAGE)
os.environ.pop("PSS_DB_PATH", None)

from realtime.stream_guard import RealtimeStreamGuard, get_stream_guard  # noqa: E402
from shared.contracts import API_ROUTES, ShieldMode  # noqa: E402


def _create_demo_video(path: Path, frames: int = 24, fps: float = 15.0) -> None:
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened(), "测试视频写入器初始化失败"
    ys, xs = np.mgrid[0:height, 0:width]
    checker = (((xs // 8) + (ys // 8)) % 2).astype(np.uint8)
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = (checker * 190 + 25).astype(np.uint8)
        frame[..., 1] = ((1 - checker) * 170 + 35).astype(np.uint8)
        frame[..., 2] = ((checker ^ 1) * 150 + 45).astype(np.uint8)
        cv2.rectangle(frame, (50 + i * 2, 50), (160 + i * 2, 180), (240, 120, 40), -1)
        writer.write(frame)
    writer.release()


@pytest.fixture(scope="module")
def demo_video_path() -> Path:
    p = _TEST_STORAGE / "realtime_demo.mp4"
    _create_demo_video(p, frames=24, fps=15.0)
    return p


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="module")
def whitelist_profile(client) -> dict:
    ok, buf = cv2.imencode(".jpg", np.full((64, 64, 3), 128, dtype=np.uint8))
    assert ok
    resp = client.post(
        API_ROUTES["create_whitelist"],
        data={"name": "实时测试主角"},
        files=[("files", ("ref.jpg", buf.tobytes(), "image/jpeg"))],
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_bounded_queue_drops_oldest_keeps_latest():
    guard = RealtimeStreamGuard()
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)

    for idx in range(6):
        guard._enqueue_frame(idx, dummy, time.perf_counter())

    assert guard._frame_queue.qsize() == 2
    status = guard.get_status()
    assert status["frames_dropped"] == 4

    kept = [guard._frame_queue.get_nowait()[0] for _ in range(2)]
    assert kept == [4, 5]


def test_stream_guard_lifecycle_hot_switch_and_no_zombies(demo_video_path):
    guard = RealtimeStreamGuard()
    before_threads = {t.name for t in threading.enumerate()}

    st = guard.start(
        source="demo_video",
        source_path=str(demo_video_path),
        mode=ShieldMode.PROPOSED_FREQ_SCRAMBLE,
        target_fps=25.0,
        draw_debug=True,
        enable_virtual_cam=True,
    )
    assert st["running"] is True
    assert st["engine_mode"] == "mock"

    # 等待产出若干帧并验证指标与 JPEG 帧头
    deadline = time.time() + 5.0
    while time.time() < deadline:
        cur = guard.get_status()
        if cur["frames_processed"] >= 4 and guard.get_latest_jpeg() is not None:
            break
        time.sleep(0.05)

    cur = guard.get_status()
    assert cur["frames_processed"] >= 4, cur
    assert cur["latency_ms"] >= 0.0
    assert cur["fps"] > 0.0
    jpeg = guard.get_latest_jpeg()
    assert jpeg is not None and jpeg.startswith(b"\xff\xd8")

    # 运行中热切换模式与白名单不断流
    frames_before = cur["frames_processed"]
    guard.update_mode(ShieldMode.BASELINE_ALL_MASK)
    guard.update_whitelist("wl_hot", [str(demo_video_path)])  # 仅验证路径不崩且状态更新
    time.sleep(0.25)
    after_switch = guard.get_status()
    assert after_switch["running"] is True
    assert after_switch["mode"] == ShieldMode.BASELINE_ALL_MASK.value
    assert after_switch["whitelist_profile_id"] == "wl_hot"
    assert after_switch["frames_processed"] > frames_before

    # 停止后不应有僵尸线程残留
    stopped = guard.stop()
    assert stopped["running"] is False
    time.sleep(0.1)
    after_threads = {t.name for t in threading.enumerate()}
    leaked = [name for name in after_threads - before_threads if name.startswith("pss-realtime-")]
    assert not leaked, f"检测到未回收的实时守护线程: {leaked}"


def test_realtime_api_end_to_end(client, demo_video_path, whitelist_profile):
    # 上传演示视频
    with open(demo_video_path, "rb") as f:
        up = client.post(
            API_ROUTES["upload_video"],
            files={"file": ("realtime_demo.mp4", f, "video/mp4")},
        )
    assert up.status_code == 200, up.text
    video_id = up.json()["video_id"]

    # 未启动时 feed 应干净结束不挂死
    empty_feed = client.get(API_ROUTES["realtime_feed"])
    assert empty_feed.status_code == 200
    assert empty_feed.headers["content-type"].startswith("multipart/x-mixed-replace")

    # 1. start
    start_resp = client.post(
        API_ROUTES["realtime_start"],
        json={
            "source": "demo_video",
            "video_id": video_id,
            "mode": "proposed_freq_scramble",
            "whitelist_profile_id": whitelist_profile["profile_id"],
            "target_fps": 25,
            "draw_debug": True,
            "enable_virtual_cam": False,
        },
    )
    assert start_resp.status_code == 200, start_resp.text
    assert start_resp.json()["running"] is True

    try:
        # 2. status 等待有效产出帧
        deadline = time.time() + 5.0
        cur_status = None
        while time.time() < deadline:
            r = client.get(API_ROUTES["realtime_status"])
            assert r.status_code == 200
            cur_status = r.json()
            if cur_status["frames_processed"] >= 2:
                break
            time.sleep(0.05)
        assert cur_status is not None and cur_status["frames_processed"] >= 2, cur_status

        # 3. config 热切换
        cfg_resp = client.post(
            API_ROUTES["realtime_config"],
            json={
                "mode": "proposed_adaptive_blur",
                "whitelist_profile_id": None,
                "draw_debug": False,
            },
        )
        assert cfg_resp.status_code == 200, cfg_resp.text
        cfg_data = cfg_resp.json()
        assert cfg_data["mode"] == "proposed_adaptive_blur"
        assert cfg_data["whitelist_profile_id"] is None

        # 4. feed 流验证包含 JPEG 帧头 0xFFD8
        guard = get_stream_guard()
        async_chunks = bytearray()
        with client.stream("GET", API_ROUTES["realtime_feed"]) as stream:
            assert stream.status_code == 200
            assert "multipart/x-mixed-replace" in stream.headers["content-type"]
            for chunk in stream.iter_bytes():
                async_chunks.extend(chunk)
                if b"\xff\xd8" in async_chunks and b"\xff\xd9" in async_chunks:
                    guard.stop()
                    break
        assert b"\xff\xd8" in async_chunks
        assert b"--frame" in async_chunks
    finally:
        # 5. stop
        stop_resp = client.post(API_ROUTES["realtime_stop"])
        assert stop_resp.status_code == 200
        assert stop_resp.json()["running"] is False


def test_realtime_tracker_zero_lookahead_and_whitelist_hot_clear():
    """验证实时配置将 lookahead_window 归零，且清空白名单彻底复位外观记忆与已放行轨迹。"""
    from backend.engine_adapter import core_available, ensure_core_on_path

    if not core_available():
        pytest.skip("未检测到毕设核心仓库")
    ensure_core_on_path()
    from src.schemas import IdentityState
    from src.tracker.dual_cue_tracker import DualCuePrivacyTracker, TrackRecord

    tracker = DualCuePrivacyTracker({"privacy_first": {"lookahead_window": 6}})
    assert tracker.lookahead_window == 6
    RealtimeStreamGuard._configure_realtime_tracker(tracker)
    assert tracker.lookahead_window == 0
    assert tracker.enable_backward_backfill is False
    assert tracker.enable_gap_interpolation is False

    # 模拟已存在白名单与已放行主角轨迹
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tracker.register_whitelist_embeddings([emb])
    tracker.whitelist_body_proto = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    tracker.tracks[1] = TrackRecord(
        track_id=1, state=IdentityState.AUTHORIZED, auth_hits=5, auth_takeover_streak=3
    )

    # 热清空白名单后，外观记忆必须清空且旧轨迹立刻恢复 PROTECTED
    tracker.register_whitelist_embeddings([])
    assert tracker.whitelist_face_embs == []
    assert tracker.whitelist_body_proto is None
    assert tracker.tracks[1].state == IdentityState.PROTECTED
    assert tracker.tracks[1].auth_hits == 0
    assert tracker.tracks[1].auth_takeover_streak == 0
