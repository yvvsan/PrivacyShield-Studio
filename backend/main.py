"""PrivacyShield Studio FastAPI 后端入口。

严格依据 ``shared.contracts.API_ROUTES`` 暴露全部路由，提供视频/白名单管理、
异步脱敏任务提交与 WebSocket 进度推送、红蓝安全体检接口、静态媒体挂载、
前端托管与 Agent 路由动态挂载。
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from shared.contracts import (
    API_ROUTES,
    JobProgressEvent,
    JobStatus,
    PrivacyAuditReport,
    PrivacyAuditRequest,
    ShieldJobRequest,
    ShieldJobResult,
    ShieldMode,
    VideoAsset,
    WhitelistProfile,
)

from backend.auditor import run_audit
from backend.engine_adapter import GPU_INFERENCE_LOCK, engine_health_info
from backend.paths import (
    REPO_ROOT,
    audits_dir,
    ensure_storage_layout,
    outputs_dir,
    uploads_dir,
    whitelists_dir,
)
from backend.store import get_store
from backend.worker import get_job_manager

TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


def _safe_filename(name: Optional[str], fallback: str) -> str:
    """提取上传文件名，去除目录部分。"""
    raw = (name or "").replace("\\", "/").split("/")[-1].strip()
    return raw or fallback


def _read_video_metadata(file_path: Path) -> tuple[int, int, float, int, float]:
    """使用 OpenCV 读取视频宽、高、fps、总帧数与时长。"""
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError("无法解析上传的视频文件，请确认格式受 OpenCV 支持")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            # 部分容器无法直接返回帧数，逐帧统计兜底
            counted = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            total_frames = counted
        if fps <= 0:
            fps = 25.0
        duration = float(total_frames / fps) if fps > 0 else 0.0
        return width, height, fps, total_frames, duration
    finally:
        cap.release()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """应用生命周期：初始化存储目录并启停后台串行推理队列。"""
    ensure_storage_layout()
    manager = get_job_manager()
    await manager.startup()
    try:
        yield
    finally:
        try:
            rt_mod = importlib.import_module("realtime.stream_guard")
            rt_mod.get_stream_guard().stop()
        except Exception:
            pass
        await manager.shutdown()


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用。"""
    ensure_storage_layout()
    app = FastAPI(
        title="PrivacyShield Studio Backend",
        description="自然语言驱动的视频隐私脱敏工作台后端服务",
        version="1.0.0",
        lifespan=_lifespan,
    )

    # 开发期 CORS 放行
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------------- 健康检查 ---------------- #

    @app.get(API_ROUTES["health"])
    async def health() -> dict:
        info = engine_health_info()
        return {
            "status": "ok",
            "service": "PrivacyShield Studio",
            **info,
            "core_dir_detected": info["core_repo_detected"],
        }

    # ---------------- 视频上传与列表 ---------------- #

    @app.post(API_ROUTES["upload_video"], response_model=VideoAsset)
    async def upload_video(
        file: Optional[UploadFile] = File(default=None),
        video: Optional[UploadFile] = File(default=None),
    ) -> VideoAsset:
        upload = file or video
        if upload is None:
            raise HTTPException(status_code=400, detail="请通过表单字段 file 上传视频文件")
        filename = _safe_filename(upload.filename, "video.mp4")
        video_id = uuid.uuid4().hex[:12]
        dest = uploads_dir() / f"{video_id}_{filename}"
        total_bytes = 0
        chunk_size = 1024 * 1024
        try:
            with open(dest, "wb") as f_out:
                while True:
                    chunk = await upload.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    f_out.write(chunk)
        except Exception:
            try:
                dest.unlink(missing_ok=True)
            except Exception:
                pass
            raise
        if total_bytes <= 0:
            try:
                dest.unlink(missing_ok=True)
            except Exception:
                pass
            raise HTTPException(status_code=400, detail="上传的视频内容为空")
        try:
            width, height, fps, total_frames, duration = _read_video_metadata(dest)
        except Exception as exc:
            try:
                dest.unlink(missing_ok=True)
            except Exception:
                pass
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        asset = VideoAsset(
            video_id=video_id,
            filename=filename,
            file_path=str(dest),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration,
        )
        get_store().save_video(asset)
        return asset

    @app.get(API_ROUTES["list_videos"], response_model=List[VideoAsset])
    async def list_videos() -> List[VideoAsset]:
        return get_store().list_videos()

    # ---------------- 白名单 ---------------- #

    @app.post(API_ROUTES["create_whitelist"], response_model=WhitelistProfile)
    async def create_whitelist(
        name: str = Form(default=""),
        files: List[UploadFile] = File(default=[]),
        images: List[UploadFile] = File(default=[]),
    ) -> WhitelistProfile:
        profile_name = (name or "").strip()
        if not profile_name:
            raise HTTPException(status_code=400, detail="白名单名称不能为空")
        uploads = list(files or []) + list(images or [])
        profile_id = uuid.uuid4().hex[:12]
        target_dir = whitelists_dir() / profile_id
        target_dir.mkdir(parents=True, exist_ok=True)
        image_paths: List[str] = []
        allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for idx, upload in enumerate(uploads):
            if upload is None:
                continue
            content = await upload.read()
            if not content:
                continue
            safe = _safe_filename(upload.filename, f"image_{idx}.jpg")
            ext = Path(safe).suffix.lower()
            if ext not in allowed_ext:
                ext = ".jpg"
            dest = target_dir / f"{idx:03d}_{safe}"
            if dest.suffix.lower() != ext:
                dest = dest.with_suffix(ext)
            dest.write_bytes(content)
            image_paths.append(str(dest))
        profile = WhitelistProfile(
            profile_id=profile_id, name=profile_name, image_paths=image_paths
        )
        get_store().save_whitelist(profile)
        return profile

    @app.get(API_ROUTES["list_whitelists"], response_model=List[WhitelistProfile])
    async def list_whitelists() -> List[WhitelistProfile]:
        return get_store().list_whitelists()

    # ---------------- 脱敏任务 ---------------- #

    @app.post(API_ROUTES["create_job"], response_model=ShieldJobResult)
    async def create_job(request: ShieldJobRequest) -> ShieldJobResult:
        store = get_store()
        video = store.get_video(request.video_id)
        if video is None:
            raise HTTPException(status_code=404, detail=f"视频不存在: {request.video_id}")
        if request.whitelist_profile_id:
            if store.get_whitelist(request.whitelist_profile_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"白名单不存在: {request.whitelist_profile_id}",
                )
        job_id = uuid.uuid4().hex[:12]
        job = ShieldJobResult(
            job_id=job_id,
            video_id=request.video_id,
            mode=request.mode,
            status=JobStatus.QUEUED,
        )
        get_job_manager().enqueue_job(job, request)
        return job

    @app.get(API_ROUTES["list_jobs"], response_model=List[ShieldJobResult])
    async def list_jobs() -> List[ShieldJobResult]:
        return get_store().list_jobs()

    @app.get(API_ROUTES["get_job"], response_model=ShieldJobResult)
    async def get_job(job_id: str) -> ShieldJobResult:
        job = get_store().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
        return job

    @app.websocket(API_ROUTES["ws_job_progress"])
    async def ws_job_progress(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        store = get_store()
        manager = get_job_manager()
        job = store.get_job(job_id)
        if job is None:
            try:
                await websocket.send_json({"detail": f"任务不存在: {job_id}"})
                await websocket.close(code=1008)
            except Exception:
                pass
            return

        q = await manager.subscribe(job_id)
        try:
            last = manager.get_last_event(job_id)
            if last is None:
                if job.status in TERMINAL_STATUSES:
                    last = JobProgressEvent(
                        job_id=job_id,
                        status=job.status,
                        stage="done" if job.status == JobStatus.COMPLETED else "error",
                        progress=100.0 if job.status == JobStatus.COMPLETED else 0.0,
                        processed_frames=job.total_frames,
                        total_frames=job.total_frames,
                        current_fps=job.fps,
                        message="任务已结束",
                    )
                else:
                    last = JobProgressEvent(
                        job_id=job_id,
                        status=job.status,
                        stage="queued" if job.status == JobStatus.QUEUED else "loading",
                        progress=0.0,
                        processed_frames=0,
                        total_frames=0,
                        current_fps=0.0,
                        message="已连接任务进度流",
                    )
            await websocket.send_json(last.model_dump(mode="json"))
            if last.status in TERMINAL_STATUSES:
                await websocket.close()
                return
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=60.0)
                except asyncio.TimeoutError:
                    # 心跳保活，避免长时间无帧事件导致连接被误判断开
                    await websocket.send_json(
                        JobProgressEvent(
                            job_id=job_id,
                            status=JobStatus.RUNNING,
                            stage="shielding",
                            progress=last.progress,
                            processed_frames=last.processed_frames,
                            total_frames=last.total_frames,
                            current_fps=last.current_fps,
                            message="任务仍在处理中...",
                        ).model_dump(mode="json")
                    )
                    continue
                last = event
                await websocket.send_json(event.model_dump(mode="json"))
                if event.status in TERMINAL_STATUSES:
                    break
            await websocket.close()
        except WebSocketDisconnect:
            pass
        except Exception:
            try:
                await websocket.close()
            except Exception:
                pass
        finally:
            manager.unsubscribe(job_id, q)

    # ---------------- 红蓝安全体检 ---------------- #

    @app.post(API_ROUTES["run_audit"], response_model=PrivacyAuditReport)
    async def create_audit(request: PrivacyAuditRequest) -> PrivacyAuditReport:
        store = get_store()
        original_path: Optional[str] = request.original_video_path
        shielded_path: Optional[str] = request.shielded_video_path
        job_id = request.job_id

        start_sec: Optional[float] = None
        whitelist_images: List[str] = []

        if job_id:
            job = store.get_job(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
            if not original_path:
                video = store.get_video(job.video_id)
                if video is not None:
                    original_path = video.file_path
            if not shielded_path:
                shielded_path = job.output_video_path
            job_req = store.get_job_request(job_id)
            if job_req is not None:
                start_sec = job_req.start_sec
                if (
                    job_req.whitelist_profile_id
                    and job_req.mode != ShieldMode.BASELINE_ALL_MASK
                ):
                    profile = store.get_whitelist(job_req.whitelist_profile_id)
                    if profile is not None:
                        whitelist_images = list(profile.image_paths)

        if not original_path or not shielded_path:
            raise HTTPException(
                status_code=400,
                detail="请提供 job_id，或同时提供 original_video_path 与 shielded_video_path",
            )
        if not Path(original_path).is_file():
            raise HTTPException(status_code=400, detail=f"原始视频不存在: {original_path}")
        if not Path(shielded_path).is_file():
            raise HTTPException(status_code=400, detail=f"脱敏视频不存在: {shielded_path}")

        audit_id = uuid.uuid4().hex[:12]

        def _locked_manual_audit() -> PrivacyAuditReport:
            with GPU_INFERENCE_LOCK:
                return run_audit(
                    original_path=original_path,
                    shielded_path=shielded_path,
                    simulate_reencode_crf=request.simulate_reencode_crf,
                    sample_stride=request.sample_stride,
                    reid_thresh=request.reid_thresh,
                    job_id=job_id,
                    audit_id=audit_id,
                    start_sec=start_sec,
                    whitelist_images=whitelist_images,
                )

        report = await asyncio.to_thread(_locked_manual_audit)
        store.save_audit(report)
        if job_id:
            job = store.get_job(job_id)
            if job is not None and not job.audit_id:
                job.audit_id = report.audit_id
                store.update_job(job)
        return report

    @app.get(API_ROUTES["get_audit"], response_model=PrivacyAuditReport)
    async def get_audit(audit_id: str) -> PrivacyAuditReport:
        report = get_store().get_audit(audit_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"审计报告不存在: {audit_id}")
        return report

    # ---------------- Agent 路由动态挂载 ---------------- #

    try:
        agent_router_module = importlib.import_module("agent.router")
        agent_router = getattr(agent_router_module, "router", None)
        if agent_router is None:
            raise AttributeError("agent.router 未导出 router")
        app.include_router(agent_router)
    except Exception:
        @app.post(API_ROUTES["agent_run"])
        async def agent_run_placeholder() -> JSONResponse:
            return JSONResponse(
                status_code=501,
                content={"detail": "自然语言 Agent 模块尚未就绪或未安装，请等待 agent 分支合入"},
            )

    # ---------------- 实时摄像头守护路由动态挂载（Phase 2） ---------------- #

    try:
        realtime_router_module = importlib.import_module("realtime.router")
        realtime_router = getattr(realtime_router_module, "router", None)
        if realtime_router is None:
            raise AttributeError("realtime.router 未导出 router")
        app.include_router(realtime_router)
    except Exception:
        pass

    # ---------------- 静态媒体挂载 ---------------- #

    app.mount("/media/uploads", StaticFiles(directory=str(uploads_dir())), name="media-uploads")
    app.mount("/media/outputs", StaticFiles(directory=str(outputs_dir())), name="media-outputs")
    app.mount("/media/audits", StaticFiles(directory=str(audits_dir())), name="media-audits")
    app.mount(
        "/media/whitelists",
        StaticFiles(directory=str(whitelists_dir())),
        name="media-whitelists",
    )

    # ---------------- 前端托管 ---------------- #

    frontend_dir = REPO_ROOT / "frontend"
    if (frontend_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
    else:
        @app.get("/")
        async def root_placeholder() -> dict:
            return {
                "service": "PrivacyShield Studio Backend",
                "message": "后端服务已启动；前端静态资源尚未就绪，请访问 /docs 查看接口文档。",
                "routes": API_ROUTES,
            }

    return app


app = create_app()
