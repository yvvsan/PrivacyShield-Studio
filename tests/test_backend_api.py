import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# 在导入后端应用前完成环境隔离：启用模拟引擎并将存储定向至临时目录
os.environ["PSS_MOCK_ENGINE"] = "1"
_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="pss_backend_test_"))
os.environ["PSS_STORAGE_DIR"] = str(_TEST_STORAGE)
os.environ.pop("PSS_DB_PATH", None)

from shared.contracts import API_ROUTES, JobStatus, RiskLevel  # noqa: E402


def _create_test_video(path: Path, frames: int = 20, fps: float = 10.0) -> None:
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened(), "测试视频写入器初始化失败"
    ys, xs = np.mgrid[0:height, 0:width]
    # 8 像素棋盘格高频纹理：H.264 编码误差较小，但高斯模糊后会显著变平
    checker = (((xs // 8) + (ys // 8)) % 2).astype(np.uint8)
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = (checker * 200 + 20).astype(np.uint8)
        frame[..., 1] = ((1 - checker) * 180 + 30).astype(np.uint8)
        frame[..., 2] = ((checker ^ 1) * 160 + 40).astype(np.uint8)
        cv2.rectangle(frame, (40 + i * 3, 60), (140 + i * 3, 190), (230, 140, 30), 3)
        cv2.circle(frame, (220, 120), 35, (40, 220, 220), -1)
        writer.write(frame)
    writer.release()


def _read_frame(video_path: Path, frame_idx: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"无法打开视频: {video_path}"
    frame = None
    for _ in range(frame_idx + 1):
        ok, f = cap.read()
        if not ok:
            break
        frame = f
    cap.release()
    assert frame is not None, f"无法读取第 {frame_idx} 帧"
    return frame


def _region_diff(img_a: np.ndarray, img_b: np.ndarray, box) -> float:
    h, w = img_a.shape[:2]
    x1, y1, x2, y2 = box
    px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
    a = img_a[py1:py2, px1:px2].astype(np.float64)
    b = img_b[py1:py2, px1:px2].astype(np.float64)
    return float(np.mean(np.abs(a - b)))


@pytest.fixture(scope="module")
def generated_video() -> Path:
    video_path = _TEST_STORAGE / "generated_20frames.mp4"
    _create_test_video(video_path, frames=20, fps=10.0)
    return video_path


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def uploaded_video(client, generated_video) -> dict:
    with open(generated_video, "rb") as f:
        resp = client.post(
            API_ROUTES["upload_video"],
            files={"file": ("generated_20frames.mp4", f, "video/mp4")},
        )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture(scope="module")
def whitelist_profile(client) -> dict:
    ok, buf = cv2.imencode(".jpg", np.full((64, 64, 3), 120, dtype=np.uint8))
    assert ok
    img_bytes = buf.tobytes()
    resp = client.post(
        API_ROUTES["create_whitelist"],
        data={"name": "测试主角白名单"},
        files=[
            ("files", ("face_1.jpg", img_bytes, "image/jpeg")),
            ("files", ("face_2.jpg", img_bytes, "image/jpeg")),
        ],
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        resp = client.get(API_ROUTES["get_job"].replace("{job_id}", job_id))
        assert resp.status_code == 200, resp.text
        last = resp.json()
        if last["status"] in (
            JobStatus.COMPLETED.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELLED.value,
        ):
            return last
        time.sleep(0.05)
    raise AssertionError(f"任务在 {timeout}s 内未完成，最后状态: {last}")


def test_health(client):
    resp = client.get(API_ROUTES["health"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["engine_mode"] in ("mock", "real")
    assert body["engine_mode"] == "mock"
    assert "cuda_available" in body
    assert "core_repo_detected" in body


def test_upload_video_and_list(client, uploaded_video, generated_video):
    assert uploaded_video["width"] == 320
    assert uploaded_video["height"] == 240
    assert uploaded_video["total_frames"] == 20
    assert uploaded_video["fps"] == pytest.approx(10.0, abs=0.5)
    assert uploaded_video["duration_sec"] == pytest.approx(2.0, abs=0.3)
    saved_path = Path(uploaded_video["file_path"])
    assert saved_path.is_file()

    resp = client.get(API_ROUTES["list_videos"])
    assert resp.status_code == 200
    ids = [v["video_id"] for v in resp.json()]
    assert uploaded_video["video_id"] in ids


def test_create_and_list_whitelist(client, whitelist_profile):
    assert whitelist_profile["name"] == "测试主角白名单"
    assert len(whitelist_profile["image_paths"]) == 2
    for p in whitelist_profile["image_paths"]:
        assert Path(p).is_file()

    resp = client.get(API_ROUTES["list_whitelists"])
    assert resp.status_code == 200
    ids = [w["profile_id"] for w in resp.json()]
    assert whitelist_profile["profile_id"] in ids


def test_job_with_auto_audit_and_websocket_progress(
    client, uploaded_video, whitelist_profile
):
    payload = {
        "video_id": uploaded_video["video_id"],
        "mode": "proposed_freq_scramble",
        "whitelist_profile_id": whitelist_profile["profile_id"],
        "draw_debug": True,
        "auto_audit": True,
        "audit_crf": 28,
    }
    resp = client.post(API_ROUTES["create_job"], json=payload)
    assert resp.status_code == 200, resp.text
    job = resp.json()
    job_id = job["job_id"]
    assert job["status"] == JobStatus.QUEUED.value

    # WebSocket 实时进度流
    events = []
    with client.websocket_connect(
        API_ROUTES["ws_job_progress"].replace("{job_id}", job_id)
    ) as ws:
        for _ in range(200):
            msg = ws.receive_json()
            events.append(msg)
            if msg.get("status") in (
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
            ):
                break
    assert len(events) >= 1
    assert all(e.get("job_id") == job_id for e in events)
    assert all(0.0 <= float(e.get("progress", 0.0)) <= 100.0 for e in events)
    assert events[-1]["status"] == JobStatus.COMPLETED.value, events[-1]

    final_job = _wait_job(client, job_id)
    assert final_job["status"] == JobStatus.COMPLETED.value, final_job
    assert final_job["error"] is None
    assert final_job["total_frames"] == 20
    assert final_job["output_video_url"].startswith("/media/outputs/")
    out_path = Path(final_job["output_video_path"])
    assert out_path.is_file()
    assert final_job["fps"] > 0
    assert final_job["avg_sigma"] > 0
    assert final_job["audit_id"]

    # 输出视频可通过静态媒体路径访问
    media_resp = client.get(final_job["output_video_url"])
    assert media_resp.status_code == 200
    assert len(media_resp.content) > 0

    # 自动触发的红蓝体检报告
    audit_resp = client.get(
        API_ROUTES["get_audit"].replace("{audit_id}", final_job["audit_id"])
    )
    assert audit_resp.status_code == 200, audit_resp.text
    report = audit_resp.json()
    assert report["job_id"] == job_id
    assert report["reencode_crf"] == 28
    assert report["sampled_frames"] >= 1
    assert report["mean_psnr_db"] > 0
    assert -1.0 <= report["mean_ssim"] <= 1.0
    assert 0.0 <= report["reid_attack_rate"] <= 1.0
    assert 0.0 <= report["reencode_reid_attack_rate"] <= 1.0
    assert report["reencode_psnr_db"] > 0
    assert report["risk_level"] in {r.value for r in RiskLevel}
    assert report["risk_level"] == RiskLevel.PASS.value
    assert "红蓝隐私安全体检报告" in report["summary_markdown"]
    assert report["leak_frame_count"] == len(report["risk_frames"])


def test_explicit_audit_endpoint(client, uploaded_video):
    # 先提交一个不自动体检的任务，再显式调用 POST /api/audits
    resp = client.post(
        API_ROUTES["create_job"],
        json={
            "video_id": uploaded_video["video_id"],
            "mode": "proposed_adaptive_blur",
            "auto_audit": False,
        },
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    final_job = _wait_job(client, job_id)
    assert final_job["status"] == JobStatus.COMPLETED.value
    assert final_job["audit_id"] is None

    audit_resp = client.post(
        API_ROUTES["run_audit"],
        json={"job_id": job_id, "simulate_reencode_crf": 30, "sample_stride": 10},
    )
    assert audit_resp.status_code == 200, audit_resp.text
    report = audit_resp.json()
    assert report["reencode_crf"] == 30
    assert report["sampled_frames"] >= 1
    assert "红蓝隐私安全体检报告" in report["summary_markdown"]

    get_resp = client.get(
        API_ROUTES["get_audit"].replace("{audit_id}", report["audit_id"])
    )
    assert get_resp.status_code == 200
    assert get_resp.json()["audit_id"] == report["audit_id"]


def test_manual_overrides_effective(client, uploaded_video):
    video_id = uploaded_video["video_id"]
    original_path = Path(uploaded_video["file_path"])

    baseline_resp = client.post(
        API_ROUTES["create_job"],
        json={
            "video_id": video_id,
            "mode": "proposed_freq_scramble",
            "auto_audit": False,
        },
    )
    assert baseline_resp.status_code == 200, baseline_resp.text
    baseline_job = _wait_job(client, baseline_resp.json()["job_id"])
    assert baseline_job["status"] == JobStatus.COMPLETED.value

    override_resp = client.post(
        API_ROUTES["create_job"],
        json={
            "video_id": video_id,
            "mode": "proposed_freq_scramble",
            "auto_audit": False,
            "manual_overrides": [
                {
                    "start_frame": 0,
                    "end_frame": 19,
                    "bbox": [0.02, 0.02, 0.28, 0.28],
                    "action": "force_mask",
                    "note": "角落补码",
                },
                {
                    "start_frame": 0,
                    "end_frame": 19,
                    "bbox": [0.35, 0.35, 0.65, 0.65],
                    "action": "force_unmask",
                    "note": "中心解除遮挡",
                },
            ],
        },
    )
    assert override_resp.status_code == 200, override_resp.text
    override_job = _wait_job(client, override_resp.json()["job_id"])
    assert override_job["status"] == JobStatus.COMPLETED.value
    assert override_job["tracker_stats"]["force_mask"] == 1
    assert override_job["tracker_stats"]["force_unmask"] == 1

    frame_idx = 5
    orig = _read_frame(original_path, frame_idx)
    base = _read_frame(Path(baseline_job["output_video_path"]), frame_idx)
    over = _read_frame(Path(override_job["output_video_path"]), frame_idx)

    center_box = (0.35, 0.35, 0.65, 0.65)
    corner_box = (0.05, 0.05, 0.25, 0.25)

    base_center = _region_diff(orig, base, center_box)
    base_corner = _region_diff(orig, base, corner_box)
    over_center = _region_diff(orig, over, center_box)
    over_corner = _region_diff(orig, over, corner_box)

    # 默认模拟引擎对中心区域做高斯模糊
    assert base_center > 12.0, f"默认中心模糊未生效: {base_center}"
    # 角落默认不处理（仅编码误差）
    assert base_corner < 8.0, f"默认角落不应被修改: {base_corner}"

    # force_unmask 应将中心区域回贴原帧，差异显著小于默认模糊
    assert over_center < 8.0, f"force_unmask 未恢复中心像素: {over_center}"
    assert over_center < base_center * 0.5, (over_center, base_center)

    # force_mask 应让原本未处理的角落出现明显模糊差异
    assert over_corner > 12.0, f"force_mask 未改变角落像素: {over_corner}"
    assert over_corner > base_corner + 8.0, (over_corner, base_corner)


def test_start_sec_end_sec_trims_output(client, uploaded_video):
    resp = client.post(
        API_ROUTES["create_job"],
        json={
            "video_id": uploaded_video["video_id"],
            "mode": "baseline_all_mask",
            "start_sec": 0.0,
            "end_sec": 0.5,
            "auto_audit": False,
        },
    )
    assert resp.status_code == 200, resp.text
    job = _wait_job(client, resp.json()["job_id"])
    assert job["status"] == JobStatus.COMPLETED.value, job
    assert job["total_frames"] == 5, job
    cap = cv2.VideoCapture(job["output_video_path"])
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    assert count == 5


def test_recover_stale_jobs_marks_interrupted_jobs_failed(client, uploaded_video):
    from backend.store import get_store
    from backend.worker import get_job_manager
    from shared.contracts import ShieldJobRequest, ShieldJobResult, ShieldMode

    stale_job = ShieldJobResult(
        job_id="stale001",
        video_id=uploaded_video["video_id"],
        mode=ShieldMode.PROPOSED_FREQ_SCRAMBLE,
        status=JobStatus.RUNNING,
    )
    get_store().save_job(
        stale_job,
        ShieldJobRequest(video_id=uploaded_video["video_id"]),
    )

    recovered = get_job_manager().recover_stale_jobs()
    assert recovered >= 1
    updated = get_store().get_job("stale001")
    assert updated is not None
    assert updated.status == JobStatus.FAILED
    assert updated.error and "中断" in updated.error


def test_audit_start_sec_alignment():
    """验证 start_sec > 0 裁剪区间下，红蓝体检与原片对应偏移帧精准对齐。"""
    from backend.auditor import _sample_frame_pairs

    orig_path = _TEST_STORAGE / "align_orig.mp4"
    trim_path = _TEST_STORAGE / "align_trim.mp4"
    fps = 10.0
    w, h = 160, 120

    # 原片 20 帧：前 10 帧（0~1s）纯黑，后 10 帧（1~2s）纯亮灰（200）
    w_orig = cv2.VideoWriter(str(orig_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(20):
        val = 10 if i < 10 else 200
        w_orig.write(np.full((h, w, 3), val, dtype=np.uint8))
    w_orig.release()

    # 裁剪输出（start_sec=1.0）：10 帧纯亮灰（200）
    w_trim = cv2.VideoWriter(str(trim_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(10):
        w_trim.write(np.full((h, w, 3), 200, dtype=np.uint8))
    w_trim.release()

    pairs = _sample_frame_pairs(orig_path, trim_path, stride=5, start_sec=1.0)
    assert len(pairs) >= 2
    # 第一对采样帧应来自原片第 10 帧，像素均值应贴近 200 而非第 0 帧的 10
    first_idx, frame_o, frame_s, _ = pairs[0]
    assert first_idx == 10
    assert float(np.mean(frame_o)) > 180.0
    assert abs(float(np.mean(frame_o)) - float(np.mean(frame_s))) < 15.0


def test_audit_real_reid_excludes_whitelist_and_catches_small_bystander():
    """验证多人脸重识别体检：白名单大脸豁免不误报，角落小脸路人漏遮立刻检出。"""
    from backend.auditor import _real_reid_similarity

    class FakeFace:
        def __init__(self, bbox, emb):
            self.bbox = bbox
            self.normed_embedding = np.asarray(emb, dtype=np.float64)

    emb_host = np.array([1.0, 0.0, 0.0, 0.0])
    emb_bystander = np.array([0.0, 1.0, 0.0, 0.0])

    # 场景 1：画面仅有大脸白名单主角（未打码），应返回 0.0 不误报
    class HostOnlyApp:
        def get(self, frame):
            return [FakeFace([10, 10, 200, 200], emb_host)]

    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    sim_host_only = _real_reid_similarity(
        HostOnlyApp(), dummy, dummy, whitelist_embs=[emb_host], whitelist_thresh=0.42
    )
    assert sim_host_only == 0.0

    # 场景 2：大脸主角豁免 + 小脸路人漏遮，应精准报出路人高相似度（约 1.0）
    class HostAndBystanderApp:
        def get(self, frame):
            return [
                FakeFace([10, 10, 200, 200], emb_host),
                FakeFace([220, 20, 250, 50], emb_bystander),
            ]

    sim_leak = _real_reid_similarity(
        HostAndBystanderApp(), dummy, dummy, whitelist_embs=[emb_host], whitelist_thresh=0.42
    )
    assert sim_leak > 0.95

    # 场景 3：大脸主角保留、小脸路人已被成功打码消失，应返回 0.0 安全通过
    class BystanderMaskedApp:
        def __init__(self):
            self.calls = 0

        def get(self, frame):
            self.calls += 1
            if self.calls == 1:
                return [
                    FakeFace([10, 10, 200, 200], emb_host),
                    FakeFace([220, 20, 250, 50], emb_bystander),
                ]
            return [FakeFace([10, 10, 200, 200], emb_host)]

    sim_safe = _real_reid_similarity(
        BystanderMaskedApp(), dummy, dummy, whitelist_embs=[emb_host], whitelist_thresh=0.42
    )
    assert sim_safe < 0.1


def test_transcode_preserves_audio_track(client):
    """验证脱敏导出后完整保留原视频音轨。"""
    import subprocess
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    av_src = _TEST_STORAGE / "with_audio.mp4"
    # 生成 1 秒 10fps 视频 + 440Hz 正弦波 AAC 音轨
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(av_src),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not av_src.is_file():
        pytest.skip("ffmpeg lavfi 合成测试音视频不可用")

    with open(av_src, "rb") as f:
        up = client.post(
            API_ROUTES["upload_video"],
            files={"file": ("with_audio.mp4", f, "video/mp4")},
        )
    assert up.status_code == 200, up.text
    vid = up.json()["video_id"]

    job_resp = client.post(
        API_ROUTES["create_job"],
        json={"video_id": vid, "mode": "proposed_freq_scramble", "auto_audit": False},
    )
    assert job_resp.status_code == 200, job_resp.text
    done = _wait_job(client, job_resp.json()["job_id"])
    assert done["status"] == JobStatus.COMPLETED.value, done

    probe = subprocess.run(
        [ffmpeg_exe, "-i", done["output_video_path"]],
        capture_output=True,
        text=True,
    )
    assert "Audio:" in probe.stderr, f"导出视频丢失原音轨:\n{probe.stderr}"
