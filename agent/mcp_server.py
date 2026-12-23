"""
PrivacyShield Studio 标准 MCP Server（stdio）。

兼容 mcp 2.x 的 MCPServer 与 mcp 1.x 的 FastMCP，暴露 4 个工具：
- list_media_and_whitelists
- plan_privacy_workflow
- run_video_privacy_shield
- run_privacy_redteam_audit
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional

from shared.contracts import AgentChatRequest, ShieldMode
from agent.executor import (
    RISK_LEVEL_LABELS,
    create_backend_client,
    fetch_media_and_whitelists,
    run_audit_for_job,
    run_agent,
)
from agent.planner import (
    PlanIntent,
    PlanOutput,
    build_plan_summary,
    build_steps,
    clamp_crf,
    normalize_mode,
    plan_instruction,
)

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerBase
except ImportError:  # pragma: no cover - 兼容 mcp 1.x
    try:
        from mcp.server.fastmcp import FastMCP as _MCPServerBase
    except ImportError:  # pragma: no cover - 兼容更早期导出路径
        from mcp.server import FastMCP as _MCPServerBase


server = _MCPServerBase("privacy-shield-studio")


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


@server.tool()
async def list_media_and_whitelists() -> str:
    """查看当前工作台已上传的视频与白名单列表。"""

    try:
        async with create_backend_client() as client:
            videos, whitelists = await fetch_media_and_whitelists(client)
    except Exception as exc:
        return _json({"ok": False, "error": f"查询失败：{exc}"})
    return _json(
        {
            "ok": True,
            "video_count": len(videos),
            "whitelist_count": len(whitelists),
            "videos": videos,
            "whitelists": whitelists,
        }
    )


@server.tool()
async def plan_privacy_workflow(
    instruction: str,
    video_id: Optional[str] = None,
    whitelist_profile_id: Optional[str] = None,
) -> str:
    """将自然语言指令解析为视频脱敏与红蓝体检的结构化执行计划（不实际执行）。"""

    request = AgentChatRequest(
        instruction=instruction,
        video_id=video_id,
        whitelist_profile_id=whitelist_profile_id,
        execute=False,
    )
    plan = await plan_instruction(request)
    return _json(
        {
            "ok": True,
            "plan_summary": plan.plan_summary,
            "execute": False,
            "steps": [step.model_dump(mode="json") for step in plan.steps],
        }
    )


@server.tool()
async def run_video_privacy_shield(
    video_id: str,
    mode: str = "proposed_freq_scramble",
    whitelist_profile_id: Optional[str] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    auto_audit: bool = True,
    audit_crf: int = 28,
    draw_debug: bool = False,
) -> str:
    """触发视频隐私脱敏任务；auto_audit=True 时完成后自动执行红蓝安全体检并返回结果。"""

    parsed_mode = normalize_mode(mode)
    if parsed_mode is None:
        valid = ", ".join(item.value for item in ShieldMode)
        return _json({"ok": False, "error": f"无效的脱敏模式：{mode}，可选值：{valid}"})

    if start_sec is not None and start_sec < 0:
        start_sec = 0.0
    if end_sec is not None and end_sec < 0:
        end_sec = None
    if start_sec is not None and end_sec is not None and end_sec < start_sec:
        start_sec, end_sec = end_sec, start_sec

    intent = PlanIntent(
        mode=parsed_mode,
        start_sec=start_sec,
        end_sec=end_sec,
        draw_debug=bool(draw_debug),
        auto_audit=bool(auto_audit),
        audit_crf=clamp_crf(audit_crf),
        use_whitelist=bool(whitelist_profile_id),
        plan_only=False,
    )
    summary = build_plan_summary(
        intent,
        video_id=video_id,
        whitelist_profile_id=whitelist_profile_id,
        execute=True,
    )
    steps = build_steps(
        intent,
        video_id=video_id,
        whitelist_profile_id=whitelist_profile_id,
    )
    plan = PlanOutput(plan_summary=summary, steps=steps, intent=intent, execute=True)
    request = AgentChatRequest(
        instruction=f"对视频 {video_id} 执行 {parsed_mode.value} 脱敏",
        video_id=video_id,
        whitelist_profile_id=whitelist_profile_id,
        execute=True,
    )
    try:
        response = await run_agent(request, plan=plan, use_llm=False)
    except Exception as exc:
        return _json({"ok": False, "error": f"执行失败：{exc}"})
    return _json(
        {
            "ok": response.job_id is not None,
            "job_id": response.job_id,
            "audit_id": response.audit_id,
            "plan_summary": response.plan_summary,
            "steps": [step.model_dump(mode="json") for step in response.steps],
            "reply_markdown": response.reply_markdown,
        }
    )


@server.tool()
async def run_privacy_redteam_audit(
    job_id: str,
    simulate_reencode_crf: int = 28,
) -> str:
    """对已完成的脱敏任务执行红蓝安全体检（模拟社交平台二次压缩），返回中文总结与风险等级。"""

    crf = clamp_crf(simulate_reencode_crf)
    try:
        async with create_backend_client() as client:
            report = await run_audit_for_job(client, job_id, crf)
    except Exception as exc:
        return _json({"ok": False, "error": f"红蓝体检失败：{exc}"})

    risk = str(report.get("risk_level") or "")
    risk_label = RISK_LEVEL_LABELS.get(risk, risk or "未知")
    summary_md = str(report.get("summary_markdown") or "").strip()
    lines = [
        "## 红蓝安全体检报告",
        f"- 任务 ID：`{job_id}`",
        f"- 审计 ID：`{report.get('audit_id')}`",
        f"- 风险等级：{risk_label}（`{risk}`）",
        f"- 模拟二次压缩 CRF：{report.get('reencode_crf', crf)}",
        f"- 抽样帧数：{report.get('sampled_frames')}",
        f"- 直接攻击重识别率：{report.get('reid_attack_rate')}",
        f"- 二次压缩后重识别率：{report.get('reencode_reid_attack_rate')}",
        f"- 平均 PSNR：{report.get('mean_psnr_db')} dB，平均 SSIM：{report.get('mean_ssim')}",
        f"- 疑似泄露帧数：{report.get('leak_frame_count')}",
    ]
    if summary_md:
        lines.extend(["", summary_md])
    return "\n".join(lines)


def main() -> None:
    """以 stdio 方式启动 MCP Server。"""

    server.run(transport="stdio")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # pragma: no cover
        sys.exit(0)
