"""
PrivacyShield Studio 共享数据契约（Contracts）。

本文件为多 Agent 并行开发（backend / agent / frontend / realtime）的唯一真相来源。
除非协调者统一同步，各并行 worktree 不得私自破坏性修改既有字段名与枚举值。
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class ShieldMode(str, Enum):
    """与 video-privacy-shield VideoPrivacyPipeline 严格对齐的四种算法模式。"""

    PROPOSED_ADAPTIVE_BLUR = "proposed_adaptive_blur"
    PROPOSED_FREQ_SCRAMBLE = "proposed_freq_scramble"
    BASELINE_FRAME_FIXED = "baseline_frame_fixed"
    BASELINE_ALL_MASK = "baseline_all_mask"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RiskLevel(str, Enum):
    PASS = "pass"
    WARN = "warn"
    HIGH_RISK = "high_risk"


# ---------------- 白名单与媒体资源 ----------------


class WhitelistProfile(BaseModel):
    profile_id: str
    name: str
    image_paths: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class VideoAsset(BaseModel):
    video_id: str
    filename: str
    file_path: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    duration_sec: float = 0.0
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------- 时间轴人工微调覆盖项 ----------------


class ManualMaskOverride(BaseModel):
    """前端时间轴人工补码或解除遮挡的帧区间覆盖规则。"""

    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    bbox: Tuple[float, float, float, float] = Field(
        description="归一化坐标 [x1, y1, x2, y2]，范围 [0, 1]"
    )
    action: str = Field(default="force_mask", pattern="^(force_mask|force_unmask)$")
    note: str = ""


# ---------------- 脱敏任务请求与响应 ----------------


class ShieldJobRequest(BaseModel):
    video_id: str
    mode: ShieldMode = ShieldMode.PROPOSED_FREQ_SCRAMBLE
    whitelist_profile_id: Optional[str] = None
    start_sec: Optional[float] = Field(default=None, ge=0.0)
    end_sec: Optional[float] = Field(default=None, ge=0.0)
    draw_debug: bool = False
    auto_audit: bool = True
    audit_crf: int = Field(default=28, ge=18, le=40, description="红蓝体检模拟社交平台二次压缩 CRF")
    manual_overrides: List[ManualMaskOverride] = Field(default_factory=list)


class JobProgressEvent(BaseModel):
    """通过 WebSocket /ws/jobs/{job_id} 推送的实时进度帧。"""

    job_id: str
    status: JobStatus
    stage: str = Field(description="queued / loading / shielding / transcoding / auditing / done / error")
    progress: float = Field(ge=0.0, le=100.0)
    processed_frames: int = 0
    total_frames: int = 0
    current_fps: float = 0.0
    message: str = ""


class ShieldJobResult(BaseModel):
    job_id: str
    video_id: str
    mode: ShieldMode
    status: JobStatus
    output_video_url: Optional[str] = None
    output_video_path: Optional[str] = None
    total_frames: int = 0
    elapsed_sec: float = 0.0
    fps: float = 0.0
    avg_sigma: float = 0.0
    tracker_stats: Dict[str, int] = Field(default_factory=dict)
    audit_id: Optional[str] = None
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None


# ---------------- 红蓝安全体检与审计报告 ----------------


class AuditRiskFrame(BaseModel):
    frame_idx: int
    timestamp_sec: float
    reason: str
    reid_similarity: Optional[float] = None
    snapshot_url: Optional[str] = None


class PrivacyAuditRequest(BaseModel):
    job_id: Optional[str] = None
    original_video_path: Optional[str] = None
    shielded_video_path: Optional[str] = None
    simulate_reencode_crf: int = Field(default=28, ge=18, le=40)
    sample_stride: int = Field(default=10, ge=1, le=120)
    reid_thresh: float = Field(default=0.35, ge=0.1, le=0.9)


class PrivacyAuditReport(BaseModel):
    audit_id: str
    job_id: Optional[str] = None
    risk_level: RiskLevel
    sampled_frames: int
    mean_psnr_db: float
    mean_ssim: float
    reid_attack_rate: float = Field(description="直接攻击重识别成功率，越低越安全（目标 <= 0.05）")
    reencode_crf: int
    reencode_reid_attack_rate: float = Field(description="模拟二次 H.264 压缩后残余重识别率")
    reencode_psnr_db: float
    leak_frame_count: int = 0
    risk_frames: List[AuditRiskFrame] = Field(default_factory=list)
    summary_markdown: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------- 自然语言 Agent 编排接口 ----------------


class AgentChatRequest(BaseModel):
    instruction: str = Field(min_length=1, description="用户自然语言脱敏与审计指令")
    video_id: Optional[str] = None
    whitelist_profile_id: Optional[str] = None
    execute: bool = Field(default=True, description="False 时仅返回结构化计划供人工确认")


class AgentActionStep(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: str = "planned"  # planned / executed / failed
    result_summary: Optional[str] = None


class AgentChatResponse(BaseModel):
    plan_summary: str
    steps: List[AgentActionStep] = Field(default_factory=list)
    job_id: Optional[str] = None
    audit_id: Optional[str] = None
    reply_markdown: str = ""


# ---------------- REST API 路由表常量（三端统一引用） ----------------


API_ROUTES = {
    "health": "/api/health",
    "upload_video": "/api/videos/upload",
    "list_videos": "/api/videos",
    "create_whitelist": "/api/whitelists",
    "list_whitelists": "/api/whitelists",
    "create_job": "/api/jobs",
    "list_jobs": "/api/jobs",
    "get_job": "/api/jobs/{job_id}",
    "ws_job_progress": "/ws/jobs/{job_id}",
    "run_audit": "/api/audits",
    "get_audit": "/api/audits/{audit_id}",
    "agent_run": "/api/agent/run",
    "realtime_start": "/api/realtime/start",
    "realtime_stop": "/api/realtime/stop",
    "realtime_config": "/api/realtime/config",
    "realtime_status": "/api/realtime/status",
    "realtime_feed": "/api/realtime/feed",
}
