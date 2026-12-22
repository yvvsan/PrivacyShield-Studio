"""实时摄像头与虚拟摄像头隐私守护 API 路由（Phase 2）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.paths import uploads_dir
from backend.store import get_store
from realtime.schemas import (
    RealtimeConfigRequest,
    RealtimeStartRequest,
    RealtimeStatusResponse,
)
from realtime.stream_guard import get_stream_guard
from shared.contracts import API_ROUTES

router = APIRouter(tags=["realtime"])


def _resolve_video_source(req: RealtimeStartRequest) -> Tuple[Optional[str], Optional[str]]:
    """根据请求解析演示视频/已上传视频的实际路径与展示名称。"""
    store = get_store()
    if req.video_id:
        asset = store.get_video(req.video_id)
        if asset is None:
            raise HTTPException(status_code=404, detail=f"视频不存在: {req.video_id}")
        p = Path(asset.file_path)
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"视频文件不存在: {asset.file_path}")
        return str(p), f"演示视频 · {asset.filename}"

    if req.source == "demo_video":
        videos = store.list_videos()
        for asset in videos:
            p = Path(asset.file_path)
            if p.is_file():
                return str(p), f"演示视频 · {asset.filename}"
        # 兜底扫描 uploads 目录
        up_dir = uploads_dir()
        if up_dir.is_dir():
            for ext in ("*.mp4", "*.mov", "*.mkv", "*.avi"):
                matches = sorted(up_dir.glob(ext), key=lambda x: x.stat().st_mtime, reverse=True)
                if matches:
                    return str(matches[0]), f"演示视频 · {matches[0].name}"
        raise HTTPException(
            status_code=400,
            detail="未找到可用的演示视频，请先上传视频或指定 video_id / 本地路径",
        )

    return None, None


def _resolve_whitelist(profile_id: Optional[str]) -> List[str]:
    if not profile_id:
        return []
    profile = get_store().get_whitelist(profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"白名单不存在: {profile_id}")
    return list(profile.image_paths or [])


@router.post(API_ROUTES["realtime_start"], response_model=RealtimeStatusResponse)
async def realtime_start(req: RealtimeStartRequest) -> RealtimeStatusResponse:
    """启动实时摄像头/演示视频隐私守护流。"""
    source_path, source_label = _resolve_video_source(req)
    whitelist_images = _resolve_whitelist(req.whitelist_profile_id)
    guard = get_stream_guard()
    try:
        status = guard.start(
            source=req.source,
            source_path=source_path,
            source_label=source_label,
            mode=req.mode,
            whitelist_profile_id=req.whitelist_profile_id,
            whitelist_images=whitelist_images,
            enable_virtual_cam=req.enable_virtual_cam,
            target_fps=req.target_fps,
            draw_debug=req.draw_debug,
            jpeg_quality=req.jpeg_quality,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"启动实时守护失败: {exc}") from exc
    return RealtimeStatusResponse(**status)


@router.post(API_ROUTES["realtime_stop"], response_model=RealtimeStatusResponse)
async def realtime_stop() -> RealtimeStatusResponse:
    """停止实时守护流并回收所有后台线程与设备资源。"""
    status = get_stream_guard().stop()
    return RealtimeStatusResponse(**status)


@router.post(API_ROUTES["realtime_config"], response_model=RealtimeStatusResponse)
async def realtime_config(req: RealtimeConfigRequest) -> RealtimeStatusResponse:
    """运行中热切换脱敏模式、白名单或调试框。"""
    guard = get_stream_guard()
    fields = req.model_fields_set

    if "mode" in fields and req.mode is not None:
        guard.update_mode(req.mode)

    if "whitelist_profile_id" in fields:
        if not req.whitelist_profile_id:
            guard.update_whitelist(None, [])
        else:
            wl_images = _resolve_whitelist(req.whitelist_profile_id)
            guard.update_whitelist(req.whitelist_profile_id, wl_images)

    if "draw_debug" in fields and req.draw_debug is not None:
        guard.update_draw_debug(req.draw_debug)

    return RealtimeStatusResponse(**guard.get_status())


@router.get(API_ROUTES["realtime_status"], response_model=RealtimeStatusResponse)
async def realtime_status() -> RealtimeStatusResponse:
    """获取当前实时守护状态与性能指标。"""
    return RealtimeStatusResponse(**get_stream_guard().get_status())


async def _mjpeg_generator() -> AsyncIterator[bytes]:
    guard = get_stream_guard()
    last_seq = 0
    if not guard.get_status().get("running"):
        return

    while True:
        status = guard.get_status()
        if not status.get("running"):
            break
        seq, jpeg = await asyncio.to_thread(guard.wait_for_next_jpeg, last_seq, 0.5)
        if not guard.get_status().get("running"):
            break
        if jpeg is not None and seq > last_seq:
            last_seq = seq
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            )
            yield header + jpeg + b"\r\n"
        else:
            await asyncio.sleep(0.01)


@router.get(API_ROUTES["realtime_feed"])
async def realtime_feed() -> StreamingResponse:
    """MJPEG 实时脱敏画面预览流；未启动或停止时干净结束。"""
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
