"""低延迟多线程实时摄像头与虚拟摄像头隐私守护管线（Phase 2）。

架构：
    采集线程（Bounded Queue, maxsize=2 丢旧保新）
      -> 推理与脱敏线程（mock 纯 OpenCV / real 复用 VideoPrivacyPipeline）
      -> 线程安全最新 JPEG 帧缓存 + 可选 pyvirtualcam 虚拟摄像头输出
"""

from __future__ import annotations

import inspect
import logging
import queue
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.engine_adapter import (
    GPU_INFERENCE_LOCK,
    engine_mode_name,
    import_core_pipeline,
    resolve_config_path,
    resolve_core_root,
    should_use_mock,
)
from shared.contracts import ShieldMode

logger = logging.getLogger(__name__)

_QUEUE_MAXSIZE = 2
_DEMO_FALLBACK_SIZE = (640, 360)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_camera_index(source: str) -> Optional[int]:
    """判断输入源是否为纯数字摄像头索引。"""
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    return None


def _mock_apply_shield(
    frame: np.ndarray,
    mode: ShieldMode,
    frame_idx: int,
    has_whitelist: bool,
    draw_debug: bool,
) -> Tuple[np.ndarray, int]:
    """纯 OpenCV 轻量模拟脱敏，按不同 ShieldMode 输出可区分的视觉效果。"""
    h, w = frame.shape[:2]
    out = frame.copy()

    # 模拟一个随时间轻微移动的中心人物区域
    shift = int(round(np.sin(frame_idx * 0.12) * max(8, w * 0.04)))
    cx1 = max(0, min(w - 20, int(w * 0.30) + shift))
    cy1 = max(0, int(h * 0.22))
    cx2 = max(cx1 + 16, min(w, int(w * 0.70) + shift))
    cy2 = max(cy1 + 16, min(h, int(h * 0.85)))

    masked_targets = 0
    if mode == ShieldMode.BASELINE_ALL_MASK:
        out = cv2.GaussianBlur(out, (0, 0), 28.0)
        masked_targets = 1
    elif mode == ShieldMode.BASELINE_FRAME_FIXED:
        roi = out[cy1:cy2, cx1:cx2]
        if roi.size > 0:
            out[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(roi, (0, 0), 24.0)
            masked_targets = 1
    elif mode == ShieldMode.PROPOSED_ADAPTIVE_BLUR:
        roi = out[cy1:cy2, cx1:cx2]
        if roi.size > 0:
            sigma = 16.0 if has_whitelist else 22.0
            out[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(roi, (0, 0), sigma)
            masked_targets = 1
    else:
        # PROPOSED_FREQ_SCRAMBLE：马赛克降采样 + 轻量高频扰动
        roi = out[cy1:cy2, cx1:cx2]
        if roi.size > 0:
            rh, rw = roi.shape[:2]
            block_w = max(4, rw // 14)
            block_h = max(4, rh // 14)
            small = cv2.resize(roi, (block_w, block_h), interpolation=cv2.INTER_LINEAR)
            mosaic = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
            rng = np.random.default_rng(frame_idx % 997)
            noise = rng.integers(-18, 19, size=mosaic.shape, dtype=np.int16)
            out[cy1:cy2, cx1:cx2] = np.clip(mosaic.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            masked_targets = 1

    if draw_debug:
        color = (0, 200, 255) if mode == ShieldMode.PROPOSED_FREQ_SCRAMBLE else (0, 255, 160)
        if mode != ShieldMode.BASELINE_ALL_MASK:
            cv2.rectangle(out, (cx1, cy1), (cx2, cy2), color, 2)
        label = f"MOCK {mode.value}"
        if has_whitelist:
            label += " [WL]"
        cv2.putText(out, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    return out, masked_targets


class RealtimeStreamGuard:
    """线程安全的低延迟实时隐私守护控制器。"""

    def __init__(self) -> None:
        self._lifecycle_lock = threading.RLock()
        self._config_lock = threading.Lock()
        self._frame_cond = threading.Condition()

        self._stop_event = threading.Event()
        self._frame_queue: queue.Queue[Tuple[int, np.ndarray, float]] = queue.Queue(
            maxsize=_QUEUE_MAXSIZE
        )

        self._capture_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None

        self._running = False
        self._source = ""
        self._source_label = ""
        self._capture_target: Any = None
        self._is_file_source = False
        self._target_fps = 30.0
        self._jpeg_quality = 80
        self._enable_virtual_cam = False

        self._mode = ShieldMode.PROPOSED_FREQ_SCRAMBLE
        self._whitelist_profile_id: Optional[str] = None
        self._whitelist_images: List[str] = []
        self._draw_debug = False
        self._config_version = 0

        self._engine_mode = engine_mode_name()
        self._fps = 0.0
        self._latency_ms = 0.0
        self._frames_processed = 0
        self._frames_dropped = 0
        self._masked_targets = 0
        self._virtual_cam_active = False
        self._virtual_cam_error: Optional[str] = None
        self._last_error: Optional[str] = None
        self._started_at: Optional[str] = None

        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq = 0
        self._timestamps: Deque[float] = deque(maxlen=60)

    def _enqueue_frame(self, frame_idx: int, frame: np.ndarray, captured_at: float) -> bool:
        """有界队列入队：队列满时丢弃最旧帧并保留最新帧。"""
        item = (frame_idx, frame, captured_at)
        dropped = False
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                dropped = True
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(item)
            except queue.Full:
                dropped = True
        if dropped:
            with self._config_lock:
                self._frames_dropped += 1
        return not dropped

    def _clear_queue(self) -> None:
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def start(
        self,
        source: str = "demo_video",
        source_path: Optional[str] = None,
        source_label: Optional[str] = None,
        mode: ShieldMode | str = ShieldMode.PROPOSED_FREQ_SCRAMBLE,
        whitelist_profile_id: Optional[str] = None,
        whitelist_images: Optional[Sequence[str]] = None,
        enable_virtual_cam: bool = False,
        target_fps: float = 30.0,
        draw_debug: bool = False,
        jpeg_quality: int = 80,
    ) -> dict:
        """启动采集与推理守护线程；若已在运行则先干净停止旧实例。"""
        with self._lifecycle_lock:
            if self._running:
                self.stop()

            mode_enum = mode if isinstance(mode, ShieldMode) else ShieldMode(str(mode))
            cam_idx = _parse_camera_index(source)

            if cam_idx is not None:
                capture_target: Any = cam_idx
                is_file = False
                label = source_label or f"本机摄像头 #{cam_idx}"
            elif source == "demo_video" or source_path:
                if not source_path:
                    raise FileNotFoundError("未找到可用于 demo_video 的视频文件，请先上传视频或指定本地路径")
                p = Path(source_path)
                if not p.is_file():
                    raise FileNotFoundError(f"视频文件不存在: {p}")
                capture_target = str(p)
                is_file = True
                label = source_label or f"演示视频 · {p.name}"
            else:
                raw = str(source).strip()
                if raw.lower().startswith(("rtsp://", "rtmp://", "http://", "https://")):
                    capture_target = raw
                    is_file = False
                    label = source_label or f"网络流 · {raw}"
                else:
                    p = Path(raw)
                    if not p.is_file():
                        raise FileNotFoundError(f"视频源不存在: {raw}")
                    capture_target = str(p)
                    is_file = True
                    label = source_label or f"本地视频 · {p.name}"

            self._stop_event.clear()
            self._clear_queue()
            self._timestamps.clear()

            with self._config_lock:
                self._source = str(source)
                self._source_label = label
                self._capture_target = capture_target
                self._is_file_source = is_file
                self._target_fps = max(1.0, min(120.0, float(target_fps)))
                self._jpeg_quality = max(30, min(95, int(jpeg_quality)))
                self._enable_virtual_cam = bool(enable_virtual_cam)
                self._mode = mode_enum
                self._whitelist_profile_id = whitelist_profile_id
                self._whitelist_images = [
                    str(p) for p in (whitelist_images or []) if Path(str(p)).is_file()
                ]
                self._draw_debug = bool(draw_debug)
                self._config_version += 1

                self._engine_mode = engine_mode_name()
                self._fps = 0.0
                self._latency_ms = 0.0
                self._frames_processed = 0
                self._frames_dropped = 0
                self._masked_targets = 0
                self._virtual_cam_active = False
                self._virtual_cam_error = None
                self._last_error = None
                self._started_at = _utc_iso()

            with self._frame_cond:
                self._latest_jpeg = None
                self._frame_seq = 0

            self._running = True
            self._capture_thread = threading.Thread(
                target=self._capture_loop, name="pss-realtime-capture", daemon=True
            )
            self._inference_thread = threading.Thread(
                target=self._inference_loop, name="pss-realtime-inference", daemon=True
            )
            self._capture_thread.start()
            self._inference_thread.start()

            return self.get_status()

    def stop(self) -> dict:
        """干净停止采集与推理线程并释放所有资源。"""
        with self._lifecycle_lock:
            self._stop_event.set()
            with self._frame_cond:
                self._frame_cond.notify_all()

            cap_t = self._capture_thread
            inf_t = self._inference_thread
            self._capture_thread = None
            self._inference_thread = None

            current = threading.current_thread()
            if cap_t is not None and cap_t is not current and cap_t.is_alive():
                cap_t.join(timeout=3.0)
            if inf_t is not None and inf_t is not current and inf_t.is_alive():
                inf_t.join(timeout=3.0)

            self._clear_queue()
            self._running = False
            self._virtual_cam_active = False
            self._fps = 0.0
            with self._frame_cond:
                self._frame_cond.notify_all()

            return self.get_status()

    def update_mode(self, mode: ShieldMode | str) -> None:
        """运行中热切换脱敏模式。"""
        mode_enum = mode if isinstance(mode, ShieldMode) else ShieldMode(str(mode))
        with self._config_lock:
            self._mode = mode_enum
            self._config_version += 1

    def update_whitelist(
        self,
        profile_id: Optional[str],
        image_paths: Optional[Sequence[str]] = None,
    ) -> None:
        """运行中热重载白名单特征。"""
        valid = [str(p) for p in (image_paths or []) if Path(str(p)).is_file()]
        with self._config_lock:
            self._whitelist_profile_id = profile_id
            self._whitelist_images = valid
            self._config_version += 1

    def update_draw_debug(self, draw_debug: bool) -> None:
        """运行中热切换调试框叠加。"""
        with self._config_lock:
            self._draw_debug = bool(draw_debug)
            self._config_version += 1

    def get_status(self) -> dict:
        """获取当前状态与性能指标快照。"""
        with self._config_lock:
            return {
                "running": self._running,
                "source": self._source,
                "source_label": self._source_label,
                "mode": self._mode.value,
                "whitelist_profile_id": self._whitelist_profile_id,
                "engine_mode": self._engine_mode,
                "fps": round(self._fps, 2),
                "latency_ms": round(self._latency_ms, 2),
                "frames_processed": self._frames_processed,
                "frames_dropped": self._frames_dropped,
                "masked_targets": self._masked_targets,
                "virtual_cam_active": self._virtual_cam_active,
                "virtual_cam_error": self._virtual_cam_error,
                "last_error": self._last_error,
                "started_at": self._started_at,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, Optional[bytes]]:
        """阻塞等待比 last_seq 更新的 JPEG 帧，停止时立即唤醒返回。"""
        with self._frame_cond:
            if self._frame_seq <= last_seq and self._running and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        frame_idx = 0
        try:
            cap = cv2.VideoCapture(self._capture_target)
            if not cap.isOpened():
                with self._config_lock:
                    self._last_error = f"无法打开视频源: {self._source_label or self._capture_target}"
                self._stop_event.set()
                return

            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            pace_fps = self._target_fps
            if self._is_file_source and 1.0 <= native_fps < pace_fps:
                pace_fps = native_fps
            frame_interval = 1.0 / max(1.0, pace_fps)

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self._is_file_source:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            with self._config_lock:
                                self._last_error = f"无法循环读取视频文件: {self._source_label}"
                            break
                    else:
                        with self._config_lock:
                            self._last_error = "摄像头或视频流读取中断"
                        break

                self._enqueue_frame(frame_idx, frame, time.perf_counter())
                frame_idx += 1

                elapsed = time.perf_counter() - t0
                sleep_sec = frame_interval - elapsed
                if sleep_sec > 0.001:
                    self._stop_event.wait(sleep_sec)
        except Exception as exc:
            logger.exception("实时采集线程异常")
            with self._config_lock:
                self._last_error = f"采集异常: {exc}"
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._frame_cond:
                self._frame_cond.notify_all()

    @staticmethod
    def _configure_realtime_tracker(tracker: Any) -> None:
        """实时模式下关闭多帧前瞻缓冲实现 0 帧直出，同时保留双线索接管、速度自适应膨胀与迟滞维持。"""
        if hasattr(tracker, "lookahead_window"):
            tracker.lookahead_window = 0
        if hasattr(tracker, "enable_backward_backfill"):
            tracker.enable_backward_backfill = False
        if hasattr(tracker, "enable_gap_interpolation"):
            tracker.enable_gap_interpolation = False

    def _init_real_pipeline(self, mode: ShieldMode, whitelist_images: List[str]) -> Optional[Any]:
        """在 real 模式下复用毕设 VideoPrivacyPipeline（零前瞻低延迟配置）。"""
        PipelineCls, load_config = import_core_pipeline()
        core_root = resolve_core_root()
        cfg_path = resolve_config_path(core_root)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"未找到毕设引擎配置文件: {cfg_path}")
        cfg = load_config(str(cfg_path))
        det_cfg = cfg.get("detector") if isinstance(cfg, dict) else None
        if isinstance(det_cfg, dict):
            for key in ("person_model", "face_model"):
                val = det_cfg.get(key)
                if isinstance(val, str) and val and not Path(val).is_absolute():
                    resolved_weight = (core_root / val).resolve()
                    if resolved_weight.exists():
                        det_cfg[key] = str(resolved_weight)
        pipeline = PipelineCls(cfg, mode=mode.value, use_deep_reid=True)
        self._configure_realtime_tracker(pipeline.tracker)
        pipeline.register_whitelist_images(
            whitelist_images if mode != ShieldMode.BASELINE_ALL_MASK else []
        )
        return pipeline

    def _maybe_open_virtual_cam(self, width: int, height: int, fps: float) -> Optional[Any]:
        """按需打开 pyvirtualcam 虚拟摄像头；不可用时优雅降级记录错误。"""
        if not self._enable_virtual_cam:
            return None
        try:
            import pyvirtualcam  # type: ignore

            vcam = pyvirtualcam.Camera(width=width, height=height, fps=max(1.0, fps))
            with self._config_lock:
                self._virtual_cam_active = True
                self._virtual_cam_error = None
            return vcam
        except ImportError:
            with self._config_lock:
                self._virtual_cam_active = False
                self._virtual_cam_error = "未安装 pyvirtualcam，已自动降级为仅网页 MJPEG 预览"
            return None
        except Exception as exc:
            with self._config_lock:
                self._virtual_cam_active = False
                self._virtual_cam_error = f"虚拟摄像头不可用，已降级为网页预览: {exc}"
            return None

    def _inference_loop(self) -> None:
        pipeline: Optional[Any] = None
        vcam: Optional[Any] = None
        vcam_attempted = False
        last_cfg_ver = -1
        applied_mode = self._mode
        applied_whitelist: List[str] = []
        mock_mode = should_use_mock()
        detect_supports_need_id = False
        frame_capture_times: Dict[int, float] = {}

        try:
            while not self._stop_event.is_set():
                try:
                    frame_idx, frame, captured_at = self._frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                with self._config_lock:
                    cfg_ver = self._config_version
                    cur_mode = self._mode
                    cur_wl = list(self._whitelist_images)
                    cur_debug = self._draw_debug
                    jpeg_quality = self._jpeg_quality
                    target_fps = self._target_fps

                out_captured_at = captured_at
                if mock_mode:
                    rendered, masked = _mock_apply_shield(
                        frame, cur_mode, frame_idx, bool(cur_wl), cur_debug
                    )
                    last_cfg_ver = cfg_ver
                else:
                    if pipeline is None:
                        pipeline = self._init_real_pipeline(cur_mode, cur_wl)
                        try:
                            sig = inspect.signature(pipeline.detector.detect_frame)
                            detect_supports_need_id = "need_identity" in sig.parameters
                        except Exception:
                            detect_supports_need_id = False
                        applied_mode = cur_mode
                        applied_whitelist = list(cur_wl)
                        last_cfg_ver = cfg_ver
                    elif cfg_ver != last_cfg_ver:
                        if cur_mode != applied_mode:
                            pipeline.mode = cur_mode.value
                            pipeline.tracker = pipeline._build_tracker_for_mode(cur_mode.value)
                            self._configure_realtime_tracker(pipeline.tracker)
                            pipeline.tracker.reset()
                            pipeline.register_whitelist_images(
                                cur_wl if cur_mode != ShieldMode.BASELINE_ALL_MASK else []
                            )
                            frame_capture_times.clear()
                            applied_mode = cur_mode
                            applied_whitelist = list(cur_wl)
                        elif cur_wl != applied_whitelist:
                            pipeline.register_whitelist_images(
                                cur_wl if cur_mode != ShieldMode.BASELINE_ALL_MASK else []
                            )
                            applied_whitelist = list(cur_wl)
                        last_cfg_ver = cfg_ver

                    frame_capture_times[frame_idx] = captured_at
                    if len(frame_capture_times) > 64:
                        oldest_key = next(iter(frame_capture_times))
                        frame_capture_times.pop(oldest_key, None)

                    shield_mode = pipeline._shield_mode_for_pipeline()
                    has_active_wl = bool(cur_wl) and cur_mode != ShieldMode.BASELINE_ALL_MASK
                    extract_app = has_active_wl and cur_mode not in (
                        ShieldMode.BASELINE_FRAME_FIXED,
                        ShieldMode.BASELINE_ALL_MASK,
                    )
                    with GPU_INFERENCE_LOCK:
                        if detect_supports_need_id:
                            dets = pipeline.detector.detect_frame(
                                frame,
                                extract_appearance=extract_app,
                                need_identity=has_active_wl,
                            )
                        else:
                            dets = pipeline.detector.detect_frame(
                                frame, extract_appearance=extract_app
                            )
                    ready_packets = pipeline.tracker.push_frame(frame_idx, frame, dets)
                    if not ready_packets:
                        continue
                    pkt = ready_packets[-1]
                    out_captured_at = frame_capture_times.pop(pkt.frame_idx, captured_at)
                    tasks = list(pkt.mask_tasks.values())
                    rendered, out_tasks = pipeline.shield.render_frame(
                        pkt.frame_bgr, tasks, override_mode=shield_mode, draw_debug=cur_debug
                    )
                    masked = sum(1 for t in out_tasks if getattr(t, "should_mask", False))

                # 虚拟摄像头可选输出
                if self._enable_virtual_cam and not vcam_attempted:
                    vcam_attempted = True
                    h, w = rendered.shape[:2]
                    vcam = self._maybe_open_virtual_cam(w, h, target_fps)
                if vcam is not None:
                    try:
                        rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
                        vcam.send(rgb)
                    except Exception as exc:
                        with self._config_lock:
                            self._virtual_cam_active = False
                            self._virtual_cam_error = f"虚拟摄像头推流失败，已降级为网页预览: {exc}"
                        try:
                            vcam.close()
                        except Exception:
                            pass
                        vcam = None

                ok, buf = cv2.imencode(
                    ".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                )
                if not ok:
                    continue

                now = time.perf_counter()
                latency_ms = max(0.0, (now - out_captured_at) * 1000.0)
                self._timestamps.append(now)
                if len(self._timestamps) >= 2:
                    span = max(self._timestamps[-1] - self._timestamps[0], 1e-6)
                    cur_fps = (len(self._timestamps) - 1) / span
                else:
                    cur_fps = 0.0

                with self._config_lock:
                    self._frames_processed += 1
                    self._masked_targets = masked
                    if self._latency_ms <= 0.0:
                        self._latency_ms = latency_ms
                    else:
                        self._latency_ms = self._latency_ms * 0.75 + latency_ms * 0.25
                    self._fps = cur_fps

                with self._frame_cond:
                    self._latest_jpeg = buf.tobytes()
                    self._frame_seq += 1
                    self._frame_cond.notify_all()
        except Exception as exc:
            logger.exception("实时推理线程异常")
            with self._config_lock:
                self._last_error = f"推理异常: {exc}"
        finally:
            if vcam is not None:
                try:
                    vcam.close()
                except Exception:
                    pass
            with self._config_lock:
                self._virtual_cam_active = False
                self._running = False
            with self._frame_cond:
                self._frame_cond.notify_all()


_guard_instance: Optional[RealtimeStreamGuard] = None


def get_stream_guard() -> RealtimeStreamGuard:
    """获取全局实时守护单例。"""
    global _guard_instance
    if _guard_instance is None:
        _guard_instance = RealtimeStreamGuard()
    return _guard_instance
