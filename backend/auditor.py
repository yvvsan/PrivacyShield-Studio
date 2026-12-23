"""红蓝隐私安全体检引擎。

对原始视频与脱敏视频按 ``sample_stride`` 抽帧，计算 PSNR / SSIM 画质指标，
评估重识别攻击成功率，并模拟社交平台 H.264 二次压缩（CRF）复测残余泄露风险，
最终输出带风险帧对照截图的中文结构化体检报告。
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from shared.contracts import AuditRiskFrame, PrivacyAuditReport, RiskLevel
from backend.engine_adapter import (
    MOCK_CENTER_RATIO,
    get_metric_functions,
    should_use_mock,
)
from backend.paths import audits_dir

_REID_MODEL = None
_REID_MODEL_FAILED = False


def _inject_cuda_dlls() -> None:
    try:
        import torch  # type: ignore

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            lib_str = str(torch_lib)
            path_entries = os.environ.get("PATH", "").split(os.pathsep)
            if lib_str not in path_entries:
                os.environ["PATH"] = lib_str + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(lib_str)
    except Exception:
        pass


def _load_face_analysis() -> Optional[object]:
    """惰性加载 insightface 的 buffalo_l 重识别模型（仅真实模式尝试）。"""
    global _REID_MODEL, _REID_MODEL_FAILED
    if _REID_MODEL is not None:
        return _REID_MODEL
    if _REID_MODEL_FAILED:
        return None
    try:
        _inject_cuda_dlls()
        from insightface.app import FaceAnalysis  # type: ignore

        use_cuda = _cuda_ok()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda
            else ["CPUExecutionProvider"]
        )
        app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        app.prepare(ctx_id=0 if use_cuda else -1, det_size=(640, 640))
        _REID_MODEL = app
        return app
    except Exception:
        _REID_MODEL_FAILED = True
        return None


def _cuda_ok() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _mock_reid_similarity(orig: np.ndarray, shielded: np.ndarray) -> float:
    """模拟模式下的确定性重识别相似度估计（基于中心区域像素扰动强度）。"""
    h, w = orig.shape[:2]
    x1 = int(round(w * MOCK_CENTER_RATIO[0]))
    y1 = int(round(h * MOCK_CENTER_RATIO[1]))
    x2 = int(round(w * MOCK_CENTER_RATIO[2]))
    y2 = int(round(h * MOCK_CENTER_RATIO[3]))
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, w, h
    if orig.shape != shielded.shape:
        shielded = cv2.resize(shielded, (w, h))
    a = orig[y1:y2, x1:x2].astype(np.float64)
    b = shielded[y1:y2, x1:x2].astype(np.float64)
    diff = float(np.mean(np.abs(a - b)))
    if diff >= 6.0:
        return 0.02
    sim = 0.55 - diff * 0.07
    return float(min(max(sim, 0.0), 0.6))


def _normalize_face_embedding(face: object) -> Optional[np.ndarray]:
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = getattr(face, "embedding", None)
    if emb is None:
        return None
    arr = np.asarray(emb, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return arr / norm


def _extract_all_embeddings(app: object, frame: np.ndarray) -> List[np.ndarray]:
    """从帧中提取全部人脸的归一化特征向量列表。"""
    try:
        faces = app.get(frame)  # type: ignore[attr-defined]
    except Exception:
        return []
    if not faces:
        return []
    embs: List[np.ndarray] = []
    for face in faces:
        vec = _normalize_face_embedding(face)
        if vec is not None:
            embs.append(vec)
    return embs


def _extract_embedding(app: object, frame: np.ndarray) -> Optional[np.ndarray]:
    """从帧中提取最大人脸特征向量（向后兼容接口）。"""
    try:
        faces = app.get(frame)  # type: ignore[attr-defined]
    except Exception:
        return None
    if not faces:
        return None
    best = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
    return _normalize_face_embedding(best)


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    """兼容 Windows 中文文件名读取图像，避免 cv2.imread 静默失败。"""
    if not path.is_file():
        return None
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _extract_whitelist_embeddings(
    app: Optional[object], whitelist_images: Optional[Sequence[str | Path]]
) -> List[np.ndarray]:
    """从白名单参考照提取主角归一化人脸特征（兼容中文路径与裁剪大头照留白重检）。"""
    if app is None or not whitelist_images:
        return []
    embs: List[np.ndarray] = []
    for raw_path in whitelist_images:
        p = Path(str(raw_path))
        img = _imread_unicode(p)
        if img is None:
            continue
        vec = _extract_embedding(app, img)
        if vec is None:
            h, w = img.shape[:2]
            pad_h, pad_w = max(48, int(h * 0.6)), max(48, int(w * 0.6))
            padded = cv2.copyMakeBorder(
                img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=(128, 128, 128)
            )
            vec = _extract_embedding(app, padded)
        if vec is not None:
            embs.append(vec)
    return embs


def _is_whitelist_embedding(
    emb: np.ndarray, whitelist_embs: Sequence[np.ndarray], thresh: float
) -> bool:
    if not whitelist_embs:
        return False
    return any(float(np.dot(emb, ref)) >= thresh for ref in whitelist_embs)


def _real_reid_similarity(
    app: Optional[object],
    orig: np.ndarray,
    shielded: np.ndarray,
    whitelist_embs: Optional[Sequence[np.ndarray]] = None,
    whitelist_thresh: float = 0.42,
) -> float:
    """
    真实模式下使用 ArcFace 评估多人脸残余重识别风险：
      1) 提取原帧全部人脸，剔除属于合法白名单主角的人脸，避免主角豁免被误判为隐私泄露；
      2) 对原帧中每个需保护路人人脸，计算其与脱敏帧全部人脸的最大余弦相似度，取最大值作为该帧泄露风险。
    """
    if app is None:
        return _mock_reid_similarity(orig, shielded)
    orig_embs = _extract_all_embeddings(app, orig)
    if not orig_embs:
        return 0.0

    wl = list(whitelist_embs or [])
    target_embs = [
        e for e in orig_embs if not _is_whitelist_embedding(e, wl, whitelist_thresh)
    ]
    if not target_embs:
        # 该帧仅包含合法白名单主角，无路人隐私泄露目标
        return 0.0

    shielded_embs = [
        e
        for e in _extract_all_embeddings(app, shielded)
        if not _is_whitelist_embedding(e, wl, whitelist_thresh)
    ]
    if not shielded_embs:
        # 屏蔽后除合法白名单主角外已无任何残余路人人脸，视为防御成功
        return 0.0

    max_sim = 0.0
    for e1 in target_embs:
        for e2 in shielded_embs:
            sim = float(np.dot(e1, e2))
            if sim > max_sim:
                max_sim = sim
    return float(min(max(max_sim, 0.0), 1.0))


def _sample_frame_pairs(
    original_path: Path,
    shielded_path: Path,
    stride: int,
    start_sec: float = 0.0,
) -> List[Tuple[int, np.ndarray, np.ndarray, float]]:
    """同步抽帧返回 (orig_frame_idx, 原帧, 脱敏帧, fps)，支持 start_sec 时间区间精准对齐。"""
    cap_o = cv2.VideoCapture(str(original_path))
    cap_s = cv2.VideoCapture(str(shielded_path))
    if not cap_o.isOpened():
        cap_o.release()
        cap_s.release()
        raise FileNotFoundError(f"无法打开原始视频: {original_path}")
    if not cap_s.isOpened():
        cap_o.release()
        cap_s.release()
        raise FileNotFoundError(f"无法打开脱敏视频: {shielded_path}")

    fps_o = float(cap_o.get(cv2.CAP_PROP_FPS) or 0.0)
    fps_s = float(cap_s.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps_s or fps_o or 25.0
    if fps <= 0:
        fps = 25.0
    align_fps = fps_o if fps_o > 0 else fps
    start_frame = int(round(max(0.0, float(start_sec or 0.0)) * align_fps))

    pairs: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
    rel_idx = 0
    try:
        skipped = 0
        while skipped < start_frame:
            ok_skip, _ = cap_o.read()
            if not ok_skip:
                break
            skipped += 1
        while True:
            ok_o, frame_o = cap_o.read()
            ok_s, frame_s = cap_s.read()
            if not ok_o or not ok_s:
                break
            if rel_idx % stride == 0:
                if frame_o.shape != frame_s.shape:
                    frame_s = cv2.resize(frame_s, (frame_o.shape[1], frame_o.shape[0]))
                pairs.append((start_frame + rel_idx, frame_o, frame_s, fps))
            rel_idx += 1
    finally:
        cap_o.release()
        cap_s.release()
    return pairs


def _reencode_h264(
    shielded_path: Path, dst: Path, crf: int
) -> Optional[Path]:
    """使用 imageio_ffmpeg 模拟社交平台 H.264 二次压缩。"""
    try:
        import imageio_ffmpeg  # type: ignore

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(shielded_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-crf",
                str(int(crf)),
                str(dst),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return dst if dst.is_file() else None
    except Exception:
        return None


def _save_risk_snapshot(
    audit_id: str,
    frame_idx: int,
    orig: np.ndarray,
    shielded: np.ndarray,
    reencoded: Optional[np.ndarray] = None,
) -> str:
    """保存风险帧对照截图并返回媒体访问 URL。"""
    out_dir = audits_dir() / audit_id
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = [orig, shielded]
    if reencoded is not None:
        if reencoded.shape != orig.shape:
            reencoded = cv2.resize(reencoded, (orig.shape[1], orig.shape[0]))
        panels.append(reencoded)
    # OpenCV 内置 Hershey 字体不支持中文，使用英文短标避免截图左上角出现问号乱码
    labels = ["Original", "Shielded", "Re-encoded"][: len(panels)]
    annotated = []
    for img, label in zip(panels, labels):
        canvas = img.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            label,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        annotated.append(canvas)
    montage = cv2.hconcat(annotated)
    filename = f"risk_frame_{frame_idx:06d}.jpg"
    cv2.imwrite(str(out_dir / filename), montage, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return f"/media/audits/{audit_id}/{filename}"


def _risk_level_from_rate(max_rate: float) -> RiskLevel:
    """依据重识别成功率映射风险等级。"""
    if max_rate <= 0.05:
        return RiskLevel.PASS
    if max_rate <= 0.15:
        return RiskLevel.WARN
    return RiskLevel.HIGH_RISK


def _build_summary_markdown(report: PrivacyAuditReport) -> str:
    """生成结构化中文体检报告摘要。"""
    level_cn = {
        RiskLevel.PASS: "通过（低风险）",
        RiskLevel.WARN: "警告（中风险）",
        RiskLevel.HIGH_RISK: "高风险（存在隐私泄露风险）",
    }[report.risk_level]
    lines = [
        "## 红蓝隐私安全体检报告",
        "",
        f"- 审计编号：`{report.audit_id}`",
        f"- 关联任务：`{report.job_id or '无'}`",
        f"- 风险等级：**{level_cn}**（`{report.risk_level.value}`）",
        f"- 抽帧数量：{report.sampled_frames} 帧",
        f"- 二次压缩模拟：H.264 CRF {report.reencode_crf}",
        "",
        "### 画质保真度",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 平均 PSNR (dB) | {report.mean_psnr_db:.2f} |",
        f"| 平均 SSIM | {report.mean_ssim:.4f} |",
        f"| 二次压缩后 PSNR (dB) | {report.reencode_psnr_db:.2f} |",
        "",
        "### 重识别攻防结果",
        "",
        "| 场景 | 重识别攻击成功率 | 判定 |",
        "| --- | --- | --- |",
        f"| 直接攻击 | {report.reid_attack_rate:.4f} | {'通过' if report.reid_attack_rate <= 0.05 else ('警告' if report.reid_attack_rate <= 0.15 else '高风险')} |",
        f"| CRF {report.reencode_crf} 二次压缩后 | {report.reencode_reid_attack_rate:.4f} | {'通过' if report.reencode_reid_attack_rate <= 0.05 else ('警告' if report.reencode_reid_attack_rate <= 0.15 else '高风险')} |",
        "",
        f"疑似泄露风险帧数量：**{report.leak_frame_count}**",
    ]
    if report.risk_frames:
        lines.extend(["", "### 风险帧清单", "", "| 帧号 | 时间戳(s) | 相似度 | 回溯原因 | 截图 |", "| --- | --- | --- | --- | --- |"])
        for rf in report.risk_frames[:30]:
            sim = "-" if rf.reid_similarity is None else f"{rf.reid_similarity:.3f}"
            snap = f"[查看]({rf.snapshot_url})" if rf.snapshot_url else "-"
            lines.append(
                f"| {rf.frame_idx} | {rf.timestamp_sec:.2f} | {sim} | {rf.reason} | {snap} |"
            )
    else:
        lines.extend(["", "未发现疑似泄露风险帧，脱敏结果在直接攻击与二次压缩攻击下均保持安全。"])
    lines.append("")
    return "\n".join(lines)


def run_audit(
    original_path: str | Path,
    shielded_path: str | Path,
    simulate_reencode_crf: int = 28,
    sample_stride: int = 10,
    reid_thresh: float = 0.35,
    job_id: Optional[str] = None,
    audit_id: Optional[str] = None,
    progress_cb: Optional[Callable[[str, float, str], None]] = None,
    start_sec: Optional[float] = None,
    whitelist_images: Optional[Sequence[str | Path]] = None,
    whitelist_auth_thresh: float = 0.42,
) -> PrivacyAuditReport:
    """执行完整红蓝安全体检并返回结构化报告（支持裁剪区间对齐与白名单主角豁免排除）。"""
    orig_p = Path(original_path)
    shield_p = Path(shielded_path)
    if not orig_p.is_file():
        raise FileNotFoundError(f"原始视频不存在: {orig_p}")
    if not shield_p.is_file():
        raise FileNotFoundError(f"脱敏视频不存在: {shield_p}")

    aid = audit_id or uuid.uuid4().hex[:12]
    stride = max(int(sample_stride), 1)
    crf = int(simulate_reencode_crf)
    offset_sec = max(0.0, float(start_sec or 0.0))
    metric_psnr, metric_ssim = get_metric_functions()
    use_mock = should_use_mock()
    face_app = None if use_mock else _load_face_analysis()
    whitelist_embs = _extract_whitelist_embeddings(face_app, whitelist_images)

    if progress_cb:
        progress_cb("sampling", 5.0, "正在同步抽帧...")

    pairs = _sample_frame_pairs(orig_p, shield_p, stride, start_sec=offset_sec)
    if not pairs:
        raise RuntimeError("抽样失败：原始视频与脱敏视频没有可比对的有效帧")

    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    direct_sims: List[float] = []
    direct_hits: List[bool] = []

    for idx, frame_o, frame_s, _fps in pairs:
        psnr_vals.append(float(metric_psnr(frame_o, frame_s)))
        ssim_vals.append(float(metric_ssim(frame_o, frame_s)))
        if use_mock or face_app is None:
            sim = _mock_reid_similarity(frame_o, frame_s)
        else:
            sim = _real_reid_similarity(
                face_app,
                frame_o,
                frame_s,
                whitelist_embs=whitelist_embs,
                whitelist_thresh=whitelist_auth_thresh,
            )
        direct_sims.append(sim)
        direct_hits.append(sim >= float(reid_thresh))

    direct_rate = float(sum(1 for h in direct_hits if h) / len(pairs))

    if progress_cb:
        progress_cb("reencoding", 40.0, f"正在模拟 CRF {crf} H.264 二次压缩...")

    audit_work_dir = audits_dir() / aid
    audit_work_dir.mkdir(parents=True, exist_ok=True)
    reencoded_path = audit_work_dir / f"reencoded_crf{crf}.mp4"
    reencoded_ok = _reencode_h264(shield_p, reencoded_path, crf) is not None
    reencoded_source = reencoded_path if reencoded_ok else shield_p

    if progress_cb:
        progress_cb("reencode_eval", 60.0, "正在复测二次压缩后的画质与重识别率...")

    re_pairs = _sample_frame_pairs(orig_p, reencoded_source, stride, start_sec=offset_sec)
    if len(re_pairs) != len(pairs):
        re_pairs = pairs if not reencoded_ok else re_pairs
    re_psnr_vals: List[float] = []
    re_sims: List[float] = []
    re_hits: List[bool] = []
    reencoded_frames: Dict[int, np.ndarray] = {}
    for idx, frame_o, frame_re, _fps in re_pairs:
        re_psnr_vals.append(float(metric_psnr(frame_o, frame_re)))
        if use_mock or face_app is None:
            sim = _mock_reid_similarity(frame_o, frame_re)
        else:
            sim = _real_reid_similarity(
                face_app,
                frame_o,
                frame_re,
                whitelist_embs=whitelist_embs,
                whitelist_thresh=whitelist_auth_thresh,
            )
        re_sims.append(sim)
        re_hits.append(sim >= float(reid_thresh))
        reencoded_frames[idx] = frame_re
    reencode_rate = float(sum(1 for h in re_hits if h) / len(re_pairs)) if re_pairs else 0.0

    # 汇总风险帧并保存对照截图
    risk_frames: List[AuditRiskFrame] = []
    for pos, (frame_idx, frame_o, frame_s, fps) in enumerate(pairs):
        d_sim = direct_sims[pos] if pos < len(direct_sims) else 0.0
        r_sim = re_sims[pos] if pos < len(re_sims) else 0.0
        d_hit = pos < len(direct_hits) and direct_hits[pos]
        r_hit = pos < len(re_hits) and re_hits[pos]
        if not d_hit and not r_hit:
            continue
        reasons: List[str] = []
        if d_hit:
            reasons.append(f"直接重识别相似度 {d_sim:.3f} 超过阈值 {reid_thresh:.2f}")
        if r_hit:
            reasons.append(
                f"CRF {crf} 二次压缩后重识别相似度 {r_sim:.3f} 超过阈值 {reid_thresh:.2f}"
            )
        snapshot_url = _save_risk_snapshot(
            aid,
            frame_idx,
            frame_o,
            frame_s,
            reencoded_frames.get(frame_idx) if reencoded_ok else None,
        )
        risk_frames.append(
            AuditRiskFrame(
                frame_idx=frame_idx,
                timestamp_sec=float(frame_idx / fps) if fps > 0 else 0.0,
                reason="；".join(reasons),
                reid_similarity=float(max(d_sim, r_sim)),
                snapshot_url=snapshot_url,
            )
        )

    # 清理二次压缩临时视频，仅保留风险截图
    try:
        if reencoded_path.exists():
            reencoded_path.unlink()
    except Exception:
        pass

    max_rate = max(direct_rate, reencode_rate)
    risk_level = _risk_level_from_rate(max_rate)
    mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else 0.0
    mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else 0.0
    re_psnr = float(np.mean(re_psnr_vals)) if re_psnr_vals else 0.0

    report = PrivacyAuditReport(
        audit_id=aid,
        job_id=job_id,
        risk_level=risk_level,
        sampled_frames=len(pairs),
        mean_psnr_db=mean_psnr,
        mean_ssim=mean_ssim,
        reid_attack_rate=direct_rate,
        reencode_crf=crf,
        reencode_reid_attack_rate=reencode_rate,
        reencode_psnr_db=re_psnr,
        leak_frame_count=len(risk_frames),
        risk_frames=risk_frames,
        summary_markdown="",
    )
    report.summary_markdown = _build_summary_markdown(report)

    if progress_cb:
        progress_cb("done", 100.0, "红蓝安全体检完成")
    return report
