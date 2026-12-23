"""毕设核心算法引擎的安全桥接层。

本模块通过环境变量 ``VPS_CORE_ROOT`` 将 ``../video-privacy-shield`` 注入
``sys.path``，以只读方式调用其 ``VideoPrivacyPipeline``；同时提供
``PSS_MOCK_ENGINE=1`` 下的纯 OpenCV 轻量模拟模式，保证无 GPU / CI 环境
也能在数秒内完成端到端联调。
"""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from shared.contracts import ManualMaskOverride, ShieldMode

REPO_ROOT = Path(__file__).resolve().parent.parent

# 全局 GPU 推理与重识别体检互斥锁，防止手动体检与后台任务并发争抢 12GB 显存
GPU_INFERENCE_LOCK = threading.Lock()

ProgressCallback = Callable[[int, int, float, str, str], None]

# 模拟引擎中心模糊区域比例与高斯核强度
MOCK_CENTER_RATIO = (0.30, 0.30, 0.70, 0.70)
MOCK_BLUR_SIGMA = 25.0
MOCK_BLUR_SIGMA_OVERRIDE = 28.0


def _env_flag(name: str) -> bool:
    """读取布尔型环境变量。"""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_core_root() -> Path:
    """解析毕设核心算法仓路径（相对仓库根目录解析相对路径）。"""
    raw = os.environ.get("VPS_CORE_ROOT") or "../video-privacy-shield"
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p.resolve()


def resolve_config_path(core_root: Optional[Path] = None) -> Path:
    """解析毕设引擎配置文件路径。"""
    core_root = core_root or resolve_core_root()
    raw = os.environ.get("VPS_CONFIG_PATH")
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            return p.resolve()
    return (core_root / "configs" / "default.yaml").resolve()


def core_available() -> bool:
    """判断毕设核心目录是否包含可导入的 pipeline 源码。"""
    root = resolve_core_root()
    return (root / "src" / "pipeline.py").is_file() and (root / "src" / "eval" / "metrics.py").is_file()


def cuda_available() -> bool:
    """检测当前运行环境 CUDA 是否可用。"""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _load_yaml_config(path: Path) -> Dict[str, Any]:
    """安全读取 YAML 配置，失败时返回空字典。"""
    try:
        import yaml  # type: ignore

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def core_weights_available(core_root: Optional[Path] = None) -> bool:
    """检测毕设配置中声明的模型权重是否已就绪。"""
    core_root = core_root or resolve_core_root()
    cfg_path = resolve_config_path(core_root)
    if not cfg_path.is_file():
        return False
    cfg = _load_yaml_config(cfg_path)
    weights: List[str] = []
    det = cfg.get("detector") if isinstance(cfg, dict) else None
    if isinstance(det, dict):
        for key in ("person_model", "face_model"):
            val = det.get(key)
            if isinstance(val, str) and val:
                weights.append(val)
    if not weights:
        return True
    for rel in weights:
        p = Path(rel)
        if not p.is_absolute():
            p = core_root / p
        if not p.exists():
            return False
    return True


def should_use_mock() -> bool:
    """根据环境变量、核心仓库与权重状态判断是否启用模拟模式。"""
    flag = os.environ.get("PSS_MOCK_ENGINE", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if not core_available():
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return not (cuda_available() and core_weights_available())


def engine_mode_name() -> str:
    """返回当前引擎模式名称：real / mock。"""
    return "mock" if should_use_mock() else "real"


def ensure_core_on_path() -> Path:
    """将毕设核心仓根目录加入 sys.path（只读挂载）。"""
    root = resolve_core_root()
    if core_available() and str(root) not in sys.path:
        sys.path.append(str(root))
    return root


def import_core_pipeline() -> Tuple[Any, Any]:
    """动态导入毕设 ``VideoPrivacyPipeline`` 与 ``load_config``。"""
    ensure_core_on_path()
    if not core_available():
        raise FileNotFoundError(
            f"未检测到毕设核心算法仓，请检查 VPS_CORE_ROOT 配置（当前解析为 {resolve_core_root()}）"
        )
    pipeline_mod = importlib.import_module("src.pipeline")
    return pipeline_mod.VideoPrivacyPipeline, pipeline_mod.load_config


def import_core_metrics() -> Optional[Dict[str, Callable[..., float]]]:
    """尝试导入毕设评测指标函数，失败时返回 None 由本地实现兜底。"""
    if not core_available():
        return None
    try:
        ensure_core_on_path()
        metrics_mod = importlib.import_module("src.eval.metrics")
        return {
            "compute_psnr": metrics_mod.compute_psnr,
            "compute_ssim": metrics_mod.compute_ssim,
        }
    except Exception:
        return None


def local_compute_psnr(img_ref: np.ndarray, img_proc: np.ndarray) -> float:
    """使用 NumPy 计算 PSNR（dB）。"""
    mse = float(np.mean((img_ref.astype(np.float64) - img_proc.astype(np.float64)) ** 2))
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0**2) / mse))


def local_compute_ssim(img_ref: np.ndarray, img_proc: np.ndarray) -> float:
    """使用 OpenCV / NumPy 计算单尺度灰度 SSIM。"""
    g1 = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def get_metric_functions() -> Tuple[Callable[..., float], Callable[..., float]]:
    """优先复用毕设指标实现，缺失时回退本地真实计算。"""
    core = import_core_metrics()
    if core:
        return core["compute_psnr"], core["compute_ssim"]
    return local_compute_psnr, local_compute_ssim


@dataclass
class EngineResult:
    """脱敏引擎运行结果。"""

    output_path: str
    total_frames: int = 0
    elapsed_sec: float = 0.0
    fps: float = 0.0
    avg_sigma: float = 0.0
    tracker_stats: Dict[str, int] = field(default_factory=dict)
    mode: str = ShieldMode.PROPOSED_FREQ_SCRAMBLE.value
    mock: bool = True


def _noop_progress(processed: int, total: int, fps: float, stage: str, message: str) -> None:
    return None


def normalize_bbox_pixels(
    bbox: Sequence[float], width: int, height: int
) -> Optional[Tuple[int, int, int, int]]:
    """将归一化坐标 [x1, y1, x2, y2] 转换为像素坐标并做边界裁剪。"""
    if width <= 0 or height <= 0 or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except Exception:
        return None
    x1 = min(max(x1, 0.0), 1.0)
    y1 = min(max(y1, 0.0), 1.0)
    x2 = min(max(x2, 0.0), 1.0)
    y2 = min(max(y2, 0.0), 1.0)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    px1 = int(round(x1 * width))
    py1 = int(round(y1 * height))
    px2 = int(round(x2 * width))
    py2 = int(round(y2 * height))
    px1 = min(max(px1, 0), width - 1)
    py1 = min(max(py1, 0), height - 1)
    px2 = min(max(px2, px1 + 1), width)
    py2 = min(max(py2, py1 + 1), height)
    if px2 - px1 < 2 or py2 - py1 < 2:
        return None
    return px1, py1, px2, py2


def _apply_manual_overrides(
    rendered: np.ndarray,
    original: np.ndarray,
    frame_idx: int,
    overrides: Sequence[ManualMaskOverride],
    width: int,
    height: int,
) -> np.ndarray:
    """按帧区间与归一化框执行人工补码或原帧回贴。"""
    out = rendered
    for ov in overrides:
        start = int(ov.start_frame)
        end = int(ov.end_frame)
        if end < start:
            start, end = end, start
        if frame_idx < start or frame_idx > end:
            continue
        px = normalize_bbox_pixels(ov.bbox, width, height)
        if px is None:
            continue
        x1, y1, x2, y2 = px
        if ov.action == "force_unmask":
            # 解除遮挡：回贴原帧像素
            if out is original:
                out = original.copy()
            out[y1:y2, x1:x2] = original[y1:y2, x1:x2]
        else:
            # 人工补码：对指定区域执行强高斯模糊
            if out is original:
                out = original.copy()
            region = out[y1:y2, x1:x2]
            k = int(max(x2 - x1, y2 - y1)) | 1
            k = max(3, min(k, 99))
            blurred = cv2.GaussianBlur(region, (k, k), MOCK_BLUR_SIGMA_OVERRIDE)
            out[y1:y2, x1:x2] = blurred
    return out


def _draw_debug_boxes(
    frame: np.ndarray,
    center_box: Tuple[int, int, int, int],
    overrides: Sequence[ManualMaskOverride],
    frame_idx: int,
    width: int,
    height: int,
) -> np.ndarray:
    """在模拟模式下绘制调试框。"""
    out = frame.copy()
    cx1, cy1, cx2, cy2 = center_box
    cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 255, 255), 1)
    for ov in overrides:
        if int(ov.start_frame) <= frame_idx <= int(ov.end_frame):
            px = normalize_bbox_pixels(ov.bbox, width, height)
            if px is None:
                continue
            color = (0, 0, 255) if ov.action == "force_mask" else (0, 255, 0)
            cv2.rectangle(out, (px[0], px[1]), (px[2], px[3]), color, 1)
    return out


def _transcode_h264(
    src: Path,
    crf: int = 22,
    preset: str = "ultrafast",
    audio_source: Optional[Path] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> bool:
    """调用 imageio_ffmpeg 一次性完成 H.264 封装，并按时间区间无损/AAC 保留原视频音轨。"""
    try:
        import imageio_ffmpeg  # type: ignore

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_h264 = src.with_name(src.stem + "_h264.mp4")

        if audio_source is not None and audio_source.is_file():
            audio_input_args: List[str] = []
            if start_sec is not None and start_sec > 0:
                audio_input_args.extend(["-ss", f"{float(start_sec):.3f}"])
            if end_sec is not None:
                dur = float(end_sec) - float(start_sec or 0.0)
                if dur > 0:
                    audio_input_args.extend(["-t", f"{dur:.3f}"])
            audio_input_args.extend(["-i", str(audio_source)])

            # 优先尝试直接拷贝原音轨（零重编码耗时），若封装不兼容再自动回退 AAC
            for audio_codec_args in (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "128k"]):
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(src),
                    *audio_input_args,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-preset",
                    preset,
                    "-crf",
                    str(crf),
                    *audio_codec_args,
                    "-shortest",
                    str(tmp_h264),
                ]
                res = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if res.returncode == 0 and tmp_h264.is_file() and tmp_h264.stat().st_size > 0:
                    tmp_h264.replace(src)
                    return True
                try:
                    tmp_h264.unlink(missing_ok=True)
                except Exception:
                    pass

        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-preset",
                preset,
                "-crf",
                str(crf),
                str(tmp_h264),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_h264.replace(src)
        return True
    except Exception:
        return False


def _trim_input_video(
    input_video: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
    fps: float,
    width: int,
    height: int,
) -> Tuple[Path, Optional[tempfile.TemporaryDirectory]]:
    """按时间区间截取输入视频到临时文件（真实引擎路径使用）。"""
    if start_sec is None and end_sec is None:
        return input_video, None
    td = tempfile.TemporaryDirectory(prefix="pss_trim_")
    out_path = Path(td.name) / "trimmed.mp4"
    cap = cv2.VideoCapture(str(input_video))
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25.0, (width, height)
    )
    start_frame = int(round((start_sec or 0.0) * fps)) if fps > 0 else 0
    end_frame = int(round(end_sec * fps)) if (end_sec is not None and fps > 0) else None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx < start_frame:
                idx += 1
                continue
            if end_frame is not None and idx >= end_frame:
                break
            writer.write(frame)
            idx += 1
    finally:
        cap.release()
        writer.release()
    return out_path, td


class EngineAdapter:
    """毕设引擎与模拟引擎的统一调用适配器。"""

    def __init__(self) -> None:
        self.whitelist_images: List[str] = []
        self.whitelist_count: int = 0
        self._cached_pipeline: Optional[Any] = None
        self._cached_pipeline_key: Optional[Tuple[str, str]] = None

    def _get_or_create_real_pipeline(
        self,
        PipelineCls: Any,
        cfg: Dict[str, Any],
        core_root: Path,
        cfg_path: Path,
        mode: ShieldMode,
    ) -> Any:
        """复用已加载的真实引擎模型权重，避免每次离线任务重复冷加载耗时。"""
        cache_key = (str(core_root), str(cfg_path))
        pipeline = self._cached_pipeline if self._cached_pipeline_key == cache_key else None
        if pipeline is None:
            pipeline = PipelineCls(cfg, mode=mode.value, use_deep_reid=True)
            self._cached_pipeline = pipeline
            self._cached_pipeline_key = cache_key
        else:
            if getattr(pipeline, "mode", None) != mode.value:
                pipeline.mode = mode.value
                pipeline.tracker = pipeline._build_tracker_for_mode(mode.value)
            pipeline.tracker.reset()
        return pipeline

    @property
    def mock_mode(self) -> bool:
        return should_use_mock()

    def register_whitelist_images(self, image_paths: Optional[Sequence[str]]) -> int:
        """注册白名单参考图片，返回有效图片数量。"""
        valid: List[str] = []
        for p in image_paths or []:
            path = Path(str(p))
            if path.is_file():
                valid.append(str(path))
        self.whitelist_images = valid
        self.whitelist_count = len(valid)
        return self.whitelist_count

    def process_video(
        self,
        input_video: str | Path,
        output_video: str | Path,
        mode: ShieldMode | str = ShieldMode.PROPOSED_FREQ_SCRAMBLE,
        whitelist_images: Optional[Sequence[str]] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        draw_debug: bool = False,
        manual_overrides: Optional[Sequence[ManualMaskOverride]] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> EngineResult:
        """执行视频脱敏，自动选择真实引擎或模拟降级引擎。"""
        mode_enum = mode if isinstance(mode, ShieldMode) else ShieldMode(str(mode))
        overrides = list(manual_overrides or [])
        cb = progress_cb or _noop_progress

        if whitelist_images is not None:
            self.register_whitelist_images(whitelist_images)
            active_wl = list(self.whitelist_images)
        else:
            active_wl = list(self.whitelist_images)

        in_path = Path(input_video)
        out_path = Path(output_video)
        if not in_path.is_file():
            raise FileNotFoundError(f"输入视频不存在: {in_path}")

        if self.mock_mode:
            return self._process_mock(
                in_path, out_path, mode_enum, start_sec, end_sec, draw_debug, overrides, cb
            )
        try:
            return self._process_real(
                in_path,
                out_path,
                mode_enum,
                start_sec,
                end_sec,
                draw_debug,
                overrides,
                cb,
                whitelist_images=active_wl,
            )
        except Exception as exc:
            raise RuntimeError(f"真实引擎处理失败: {exc}") from exc

    # ---------------- 模拟降级引擎 ---------------- #

    def _process_mock(
        self,
        in_path: Path,
        out_path: Path,
        mode: ShieldMode,
        start_sec: Optional[float],
        end_sec: Optional[float],
        draw_debug: bool,
        overrides: Sequence[ManualMaskOverride],
        progress_cb: ProgressCallback,
    ) -> EngineResult:
        """纯 OpenCV 模拟引擎：中心区域高斯模糊 + 人工覆写 + 逐帧进度。"""
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开输入视频: {in_path}")

        fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps_in <= 0:
            fps_in = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        start_frame = int(round((start_sec or 0.0) * fps_in))
        end_exclusive: Optional[int] = None
        if end_sec is not None:
            end_exclusive = int(round(end_sec * fps_in))
            if end_exclusive <= start_frame:
                end_exclusive = start_frame + 1

        if frame_count > 0:
            total = max(frame_count - start_frame, 0)
            if end_exclusive is not None:
                total = max(min(end_exclusive, frame_count) - start_frame, 0)
        else:
            total = 0 if end_exclusive is None else max(end_exclusive - start_frame, 0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

        cx1 = int(round(width * MOCK_CENTER_RATIO[0]))
        cy1 = int(round(height * MOCK_CENTER_RATIO[1]))
        cx2 = int(round(width * MOCK_CENTER_RATIO[2]))
        cy2 = int(round(height * MOCK_CENTER_RATIO[3]))
        center_box = (cx1, cy1, cx2, cy2)

        progress_cb(0, total, 0.0, "loading", "模拟引擎加载视频中...")
        processed = 0
        frame_idx = 0
        sigmas: List[float] = []
        t0 = time.perf_counter()

        try:
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                frame_idx = start_frame
            while True:
                if end_exclusive is not None and frame_idx >= end_exclusive:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx < start_frame:
                    frame_idx += 1
                    continue

                original = frame
                rendered = original.copy()
                # 基础中心区域高斯模糊
                region = rendered[cy1:cy2, cx1:cx2]
                if region.size > 0:
                    rendered[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(
                        region, (0, 0), MOCK_BLUR_SIGMA
                    )
                sigmas.append(MOCK_BLUR_SIGMA)

                # 时间轴人工补码 / 解除遮挡覆盖
                rendered = _apply_manual_overrides(
                    rendered, original, frame_idx, overrides, width, height
                )
                if rendered is original:
                    rendered = original.copy()

                if draw_debug:
                    rendered = _draw_debug_boxes(
                        rendered, center_box, overrides, frame_idx, width, height
                    )

                writer.write(rendered)
                processed += 1
                frame_idx += 1

                elapsed = max(time.perf_counter() - t0, 1e-6)
                cur_fps = processed / elapsed
                eff_total = total if total > 0 else processed
                progress_cb(
                    processed,
                    eff_total,
                    cur_fps,
                    "shielding",
                    f"正在处理第 {processed}/{eff_total} 帧（{mode.value}）",
                )
        finally:
            cap.release()
            writer.release()

        if processed <= 0:
            try:
                out_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise ValueError("指定时间区间内没有可处理的视频帧")

        progress_cb(processed, processed, 0.0, "transcoding", "正在封装 H.264 输出视频...")
        _transcode_h264(
            out_path,
            crf=22,
            preset="ultrafast",
            audio_source=in_path,
            start_sec=start_sec,
            end_sec=end_sec,
        )

        elapsed = max(time.perf_counter() - t0, 1e-6)
        avg_sigma = float(np.mean(sigmas)) if sigmas else 0.0
        stats: Dict[str, int] = {
            "mock_frames": int(processed),
            "manual_overrides": int(len(overrides)),
            "force_mask": int(sum(1 for o in overrides if o.action == "force_mask")),
            "force_unmask": int(sum(1 for o in overrides if o.action == "force_unmask")),
        }
        progress_cb(processed, processed, processed / elapsed, "done", "模拟引擎处理完成")
        return EngineResult(
            output_path=str(out_path),
            total_frames=processed,
            elapsed_sec=elapsed,
            fps=processed / elapsed,
            avg_sigma=avg_sigma,
            tracker_stats=stats,
            mode=mode.value,
            mock=True,
        )

    # ---------------- 真实毕设引擎 ---------------- #

    def _process_real(
        self,
        in_path: Path,
        out_path: Path,
        mode: ShieldMode,
        start_sec: Optional[float],
        end_sec: Optional[float],
        draw_debug: bool,
        overrides: Sequence[ManualMaskOverride],
        progress_cb: ProgressCallback,
        whitelist_images: Optional[Sequence[str]] = None,
    ) -> EngineResult:
        """调用毕设 VideoPrivacyPipeline 完成真实推理，并后处理人工覆写。"""
        PipelineCls, load_config = import_core_pipeline()
        core_root = resolve_core_root()
        cfg_path = resolve_config_path(core_root)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"未找到毕设引擎配置文件: {cfg_path}")

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开输入视频: {in_path}")
        fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        progress_cb(0, 0, 0.0, "loading", "正在加载毕设真实推理引擎...")
        cfg = load_config(str(cfg_path))
        # 将毕设配置中的相对权重路径解析到 core_root 下，避免从 Studio 目录启动时找不到模型权重
        det_cfg = cfg.get("detector") if isinstance(cfg, dict) else None
        if isinstance(det_cfg, dict):
            for key in ("person_model", "face_model"):
                val = det_cfg.get(key)
                if isinstance(val, str) and val and not Path(val).is_absolute():
                    resolved_weight = (core_root / val).resolve()
                    if resolved_weight.exists():
                        det_cfg[key] = str(resolved_weight)

        trimmed_path, trim_td = _trim_input_video(
            in_path, start_sec, end_sec, fps_in, width, height
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_output = out_path.with_name(out_path.stem + "_raw.mp4")
        tmp_override = out_path.with_name(out_path.stem + "_override.mp4")

        try:
            wl_list = list(whitelist_images) if whitelist_images is not None else list(self.whitelist_images)
            with GPU_INFERENCE_LOCK:
                pipeline = self._get_or_create_real_pipeline(
                    PipelineCls, cfg, core_root, cfg_path, mode
                )
                pipeline.register_whitelist_images(
                    wl_list if mode != ShieldMode.BASELINE_ALL_MASK else []
                )
                progress_cb(0, 0, 0.0, "shielding", "毕设真实引擎推理中...")
                pv_kwargs: Dict[str, Any] = {"draw_debug": draw_debug}
                try:
                    if "transcode_h264" in inspect.signature(pipeline.process_video).parameters:
                        # 交由 Studio 最终一次性封装 H.264 并合流原音轨，消除双重有损压缩
                        pv_kwargs["transcode_h264"] = False
                except Exception:
                    pass
                report = pipeline.process_video(str(trimmed_path), str(raw_output), **pv_kwargs)
            total_frames = int(getattr(report, "total_frames", 0) or 0)
            progress_cb(
                total_frames,
                total_frames,
                float(getattr(report, "fps", 0.0) or 0.0),
                "shielding",
                "真实引擎推理完成，开始后处理人工覆写...",
            )

            if overrides:
                start_offset = (
                    int(round((start_sec or 0.0) * fps_in)) if start_sec else 0
                )
                self._apply_overrides_to_video(
                    Path(raw_output),
                    in_path,
                    tmp_override,
                    overrides,
                    fps_in,
                    start_offset=start_offset,
                )
                try:
                    raw_output.unlink(missing_ok=True)
                except Exception:
                    pass
                tmp_override.replace(out_path)
            else:
                raw_output.replace(out_path)

            progress_cb(
                total_frames, total_frames, 0.0, "transcoding", "正在封装 H.264 输出视频并保留音轨..."
            )
            _transcode_h264(
                out_path,
                crf=22,
                preset="fast",
                audio_source=in_path,
                start_sec=start_sec,
                end_sec=end_sec,
            )
            progress_cb(
                total_frames, total_frames, 0.0, "done", "毕设真实引擎处理完成"
            )
            return EngineResult(
                output_path=str(out_path),
                total_frames=total_frames,
                elapsed_sec=float(getattr(report, "elapsed_sec", 0.0) or 0.0),
                fps=float(getattr(report, "fps", 0.0) or 0.0),
                avg_sigma=float(getattr(report, "avg_sigma", 0.0) or 0.0),
                tracker_stats={
                    str(k): int(v)
                    for k, v in dict(getattr(report, "tracker_stats", {}) or {}).items()
                },
                mode=mode.value,
                mock=False,
            )
        finally:
            for tmp_p in (raw_output, tmp_override):
                try:
                    if tmp_p.exists():
                        tmp_p.unlink(missing_ok=True)
                except Exception:
                    pass
            if trim_td is not None:
                trim_td.cleanup()

    @staticmethod
    def _apply_overrides_to_video(
        src: Path,
        original_src: Path,
        dst: Path,
        overrides: Sequence[ManualMaskOverride],
        fps: float,
        start_offset: int = 0,
    ) -> None:
        """对真实引擎输出视频逐帧执行人工补码 / 原帧回贴。"""
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开真实引擎输出视频: {src}")
        cap_orig = cv2.VideoCapture(str(original_src))
        if not cap_orig.isOpened():
            cap.release()
            raise FileNotFoundError(f"无法打开原始视频: {original_src}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_v = float(cap.get(cv2.CAP_PROP_FPS) or fps or 25.0)
        writer = cv2.VideoWriter(
            str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (width, height)
        )
        # 跳过截取区间之前的原始帧，使原帧回贴与输出帧一一对齐
        skipped = 0
        while skipped < max(start_offset, 0):
            ok, _ = cap_orig.read()
            if not ok:
                break
            skipped += 1
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                original = frame
                if cap_orig is not None:
                    ok_o, orig_frame = cap_orig.read()
                    if ok_o and orig_frame is not None:
                        if orig_frame.shape != frame.shape:
                            orig_frame = cv2.resize(orig_frame, (width, height))
                        original = orig_frame
                rendered = frame
                global_idx = start_offset + idx
                for ov in overrides:
                    start = int(ov.start_frame)
                    end = int(ov.end_frame)
                    if end < start:
                        start, end = end, start
                    if global_idx < start or global_idx > end:
                        continue
                    px = normalize_bbox_pixels(ov.bbox, width, height)
                    if px is None:
                        continue
                    x1, y1, x2, y2 = px
                    if rendered is frame:
                        rendered = frame.copy()
                    if ov.action == "force_unmask":
                        rendered[y1:y2, x1:x2] = original[y1:y2, x1:x2]
                    else:
                        region = rendered[y1:y2, x1:x2]
                        k = max(3, min(int(max(x2 - x1, y2 - y1)) | 1, 99))
                        rendered[y1:y2, x1:x2] = cv2.GaussianBlur(
                            region, (k, k), MOCK_BLUR_SIGMA_OVERRIDE
                        )
                writer.write(rendered)
                idx += 1
        finally:
            cap.release()
            cap_orig.release()
            writer.release()


_default_adapter: Optional[EngineAdapter] = None


def get_engine_adapter() -> EngineAdapter:
    """获取全局引擎适配器单例。"""
    global _default_adapter
    if _default_adapter is None:
        _default_adapter = EngineAdapter()
    return _default_adapter


def engine_health_info() -> Dict[str, Any]:
    """返回健康检查所需的引擎状态信息。"""
    root = resolve_core_root()
    mock = should_use_mock()
    return {
        "engine_mode": "mock" if mock else "real",
        "mock_engine": mock,
        "cuda_available": cuda_available(),
        "core_repo_detected": core_available(),
        "core_repo_path": str(root),
        "core_weights_available": core_weights_available(root) if core_available() else False,
    }
