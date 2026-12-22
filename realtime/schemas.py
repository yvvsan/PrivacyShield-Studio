"""实时摄像头与虚拟摄像头隐私守护（Phase 2）数据模型。"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from shared.contracts import ShieldMode


class RealtimeStartRequest(BaseModel):
    """启动实时守护流请求。"""

    source: str = Field(
        default="demo_video",
        description="输入源：demo_video / 摄像头索引(如 '0') / 本地视频路径 / RTSP 地址",
    )
    video_id: Optional[str] = Field(
        default=None,
        description="已上传视频 ID（可配合 demo_video 使用或直接指定视频）",
    )
    mode: ShieldMode = Field(default=ShieldMode.PROPOSED_FREQ_SCRAMBLE)
    whitelist_profile_id: Optional[str] = Field(default=None)
    enable_virtual_cam: bool = Field(default=False)
    target_fps: float = Field(default=30.0, ge=1.0, le=120.0)
    draw_debug: bool = Field(default=False)
    jpeg_quality: int = Field(default=80, ge=30, le=95)


class RealtimeConfigRequest(BaseModel):
    """运行中热更新脱敏模式、白名单与调试框请求。"""

    mode: Optional[ShieldMode] = Field(default=None)
    whitelist_profile_id: Optional[str] = Field(
        default=None,
        description="传入新白名单 ID 可热重载；显式传 null 或空字符串表示清空",
    )
    draw_debug: Optional[bool] = Field(default=None)


class RealtimeStatusResponse(BaseModel):
    """实时守护状态与性能指标快照。"""

    running: bool = False
    source: str = ""
    source_label: str = ""
    mode: ShieldMode = ShieldMode.PROPOSED_FREQ_SCRAMBLE
    whitelist_profile_id: Optional[str] = None
    engine_mode: str = "mock"
    fps: float = 0.0
    latency_ms: float = 0.0
    frames_processed: int = 0
    frames_dropped: int = 0
    masked_targets: int = 0
    virtual_cam_active: bool = False
    virtual_cam_error: Optional[str] = None
    last_error: Optional[str] = None
    started_at: Optional[str] = None
