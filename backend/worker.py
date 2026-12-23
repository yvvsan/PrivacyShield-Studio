"""异步推理任务队列与 WebSocket 进度广播。

使用单一 asyncio 消费者串行调度脱敏任务，避免 GPU 显存并发 OOM；
任务进度通过 ``JobProgressEvent`` 实时推送给订阅中的 WebSocket 连接。
"""

from __future__ import annotations

import asyncio
import functools
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from shared.contracts import (
    JobProgressEvent,
    JobStatus,
    ShieldJobRequest,
    ShieldJobResult,
    ShieldMode,
    VideoAsset,
    WhitelistProfile,
)

from backend.auditor import run_audit
from backend.engine_adapter import GPU_INFERENCE_LOCK, get_engine_adapter
from backend.paths import outputs_dir
from backend.store import get_store


class JobManager:
    """串行任务调度器与进度事件总线。"""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._last_events: Dict[str, JobProgressEvent] = {}

    # ---------------- 生命周期 ---------------- #

    def ensure_started(self) -> None:
        """确保后台串行消费者已启动（适配不同事件循环）。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._task is not None and self._loop is not loop:
            if not self._task.done():
                self._task.cancel()
            self._task = None
            self._queue = asyncio.Queue()
        self._loop = loop
        if self._task is None or self._task.done():
            self._task = loop.create_task(self._worker_loop())

    def recover_stale_jobs(self) -> int:
        """服务重启时回收残留的 queued/running 僵尸任务，并清理中间临时视频。"""
        store = get_store()
        recovered = 0
        now = datetime.utcnow()
        for job in store.list_jobs():
            if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                job.status = JobStatus.FAILED
                job.error = "服务重启导致任务中断，请重新提交"
                job.finished_at = now
                store.update_job(job)
                recovered += 1
        out_root = outputs_dir()
        for pattern in ("*_raw.mp4", "*_override.mp4", "*_h264.mp4"):
            for tmp_file in out_root.glob(pattern):
                try:
                    tmp_file.unlink(missing_ok=True)
                except Exception:
                    pass
        return recovered

    async def startup(self) -> None:
        """应用启动时调用。"""
        self.recover_stale_jobs()
        self.ensure_started()

    async def shutdown(self) -> None:
        """应用关闭时停止消费者并释放订阅者。"""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self._subscribers.clear()

    # ---------------- 提交任务 ---------------- #

    def enqueue_job(self, job: ShieldJobResult, request: ShieldJobRequest) -> None:
        """持久化任务并加入串行队列。"""
        store = get_store()
        store.save_job(job, request)
        self.ensure_started()
        self._queue.put_nowait(job.job_id)
        initial = JobProgressEvent(
            job_id=job.job_id,
            status=JobStatus.QUEUED,
            stage="queued",
            progress=0.0,
            processed_frames=0,
            total_frames=0,
            current_fps=0.0,
            message="任务已进入推理队列，等待串行调度",
        )
        self._publish(job.job_id, initial)

    # ---------------- 订阅与广播 ---------------- #

    async def subscribe(self, job_id: str) -> asyncio.Queue:
        """订阅指定任务的进度事件。"""
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        """取消订阅。"""
        subs = self._subscribers.get(job_id)
        if not subs:
            return
        subs.discard(q)
        if not subs:
            self._subscribers.pop(job_id, None)

    def get_last_event(self, job_id: str) -> Optional[JobProgressEvent]:
        """获取某任务最近一次进度事件。"""
        return self._last_events.get(job_id)

    def _publish(self, job_id: str, event: JobProgressEvent) -> None:
        """在事件循环线程内广播事件。"""
        self._last_events[job_id] = event
        for q in list(self._subscribers.get(job_id, set())):
            try:
                q.put_nowait(event)
            except Exception:
                pass

    def _publish_threadsafe(
        self, loop: asyncio.AbstractEventLoop, job_id: str, event: JobProgressEvent
    ) -> None:
        """从推理线程安全地投递事件到事件循环。"""
        try:
            loop.call_soon_threadsafe(self._publish, job_id, event)
        except Exception:
            pass

    # ---------------- 串行消费者 ---------------- #

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._process_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                # 单任务异常不应拖垮整个队列
                pass
            finally:
                self._queue.task_done()

    @staticmethod
    def _progress_for_stage(stage: str, processed: int, total: int) -> float:
        """将阶段与帧进度映射为 0-100 百分比。"""
        if stage == "queued":
            return 0.0
        if stage == "loading":
            return 2.0
        if stage == "shielding":
            if total > 0:
                ratio = min(max(processed / total, 0.0), 1.0)
            else:
                ratio = 0.0
            return round(3.0 + 82.0 * ratio, 2)
        if stage == "transcoding":
            return 88.0
        if stage == "auditing":
            return 93.0
        if stage == "done":
            # 引擎自身“处理完成”仍为后续封装与体检预留进度
            return 86.0
        if stage == "error":
            return 100.0
        return 50.0

    async def _process_job(self, job_id: str) -> None:
        store = get_store()
        job = store.get_job(job_id)
        request = store.get_job_request(job_id)
        if job is None or request is None:
            return

        video: Optional[VideoAsset] = store.get_video(request.video_id)
        loop = asyncio.get_running_loop()
        state = {"progress": 0.0, "total": 0}

        def make_event(
            status: JobStatus,
            stage: str,
            progress: float,
            processed: int = 0,
            total: int = 0,
            fps: float = 0.0,
            message: str = "",
        ) -> JobProgressEvent:
            state["progress"] = float(progress)
            if total > 0:
                state["total"] = int(total)
            return JobProgressEvent(
                job_id=job_id,
                status=status,
                stage=stage,
                progress=float(min(max(progress, 0.0), 100.0)),
                processed_frames=int(processed),
                total_frames=int(total),
                current_fps=float(fps or 0.0),
                message=message,
            )

        def emit(event: JobProgressEvent) -> None:
            self._publish_threadsafe(loop, job_id, event)

        try:
            if video is None:
                raise FileNotFoundError(f"未找到视频记录: {request.video_id}")
            input_path = Path(video.file_path)
            if not input_path.is_file():
                raise FileNotFoundError(f"视频文件不存在: {input_path}")

            job.status = JobStatus.RUNNING
            job.video_id = request.video_id
            store.update_job(job)
            emit(
                make_event(
                    JobStatus.RUNNING,
                    "loading",
                    2.0,
                    message=f"开始处理视频 {video.filename}（模式：{request.mode.value}）",
                )
            )

            whitelist_images: List[str] = []
            if request.whitelist_profile_id:
                profile: Optional[WhitelistProfile] = store.get_whitelist(
                    request.whitelist_profile_id
                )
                if profile is not None:
                    whitelist_images = list(profile.image_paths)

            adapter = get_engine_adapter()
            out_path = outputs_dir() / f"{job_id}.mp4"

            def progress_cb(
                processed: int, total: int, fps: float, stage: str, message: str
            ) -> None:
                progress = self._progress_for_stage(stage, processed, total)
                stage_norm = stage if stage else "shielding"
                status = JobStatus.RUNNING
                if stage == "done":
                    status = JobStatus.RUNNING
                event = make_event(
                    status,
                    stage_norm,
                    progress,
                    processed=processed,
                    total=total,
                    fps=fps,
                    message=message,
                )
                emit(event)

            process_call = functools.partial(
                adapter.process_video,
                input_video=input_path,
                output_video=out_path,
                mode=request.mode,
                whitelist_images=whitelist_images,
                start_sec=request.start_sec,
                end_sec=request.end_sec,
                draw_debug=request.draw_debug,
                manual_overrides=request.manual_overrides,
                progress_cb=progress_cb,
            )
            result = await asyncio.to_thread(process_call)

            job.mode = request.mode
            job.output_video_path = result.output_path
            job.output_video_url = f"/media/outputs/{Path(result.output_path).name}"
            job.total_frames = int(result.total_frames)
            job.elapsed_sec = float(result.elapsed_sec)
            job.fps = float(result.fps)
            job.avg_sigma = float(result.avg_sigma)
            job.tracker_stats = dict(result.tracker_stats)
            store.update_job(job)

            emit(
                make_event(
                    JobStatus.RUNNING,
                    "transcoding",
                    88.0,
                    processed=result.total_frames,
                    total=result.total_frames,
                    fps=result.fps,
                    message="脱敏视频已输出，准备后续流程",
                )
            )

            if request.auto_audit:
                emit(
                    make_event(
                        JobStatus.RUNNING,
                        "auditing",
                        93.0,
                        processed=result.total_frames,
                        total=result.total_frames,
                        message="自动触发红蓝隐私安全体检...",
                    )
                )
                audit_wl = (
                    whitelist_images
                    if request.mode != ShieldMode.BASELINE_ALL_MASK
                    else []
                )

                def _locked_audit():
                    with GPU_INFERENCE_LOCK:
                        return run_audit(
                            original_path=input_path,
                            shielded_path=result.output_path,
                            simulate_reencode_crf=request.audit_crf,
                            sample_stride=10,
                            reid_thresh=0.35,
                            job_id=job_id,
                            start_sec=request.start_sec,
                            whitelist_images=audit_wl,
                        )

                report = await asyncio.to_thread(_locked_audit)
                store.save_audit(report)
                job.audit_id = report.audit_id
                store.update_job(job)

            job.status = JobStatus.COMPLETED
            job.finished_at = datetime.utcnow()
            store.update_job(job)
            emit(
                make_event(
                    JobStatus.COMPLETED,
                    "done",
                    100.0,
                    processed=job.total_frames,
                    total=job.total_frames,
                    fps=job.fps,
                    message="脱敏任务完成"
                    + (f"，体检报告：{job.audit_id}" if job.audit_id else ""),
                )
            )
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            job.status = JobStatus.FAILED
            job.error = err_msg
            job.finished_at = datetime.utcnow()
            try:
                store.update_job(job)
            except Exception:
                pass
            emit(
                make_event(
                    JobStatus.FAILED,
                    "error",
                    float(state.get("progress", 0.0)),
                    processed=0,
                    total=int(state.get("total", 0)),
                    message=f"任务失败: {err_msg}",
                )
            )


_default_manager: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    """获取全局任务管理器单例。"""
    global _default_manager
    if _default_manager is None:
        _default_manager = JobManager()
    return _default_manager
