"""
Agent 执行器：通过后端 REST API 执行脱敏与红蓝安全体检流程。

所有后端路径统一引用 shared.contracts.API_ROUTES；支持注入自定义
httpx.AsyncClient 或 transport，便于离线单元测试。
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from shared.contracts import (
    API_ROUTES,
    AgentActionStep,
    AgentChatRequest,
    AgentChatResponse,
    PrivacyAuditReport,
    PrivacyAuditRequest,
    ShieldJobRequest,
    ShieldJobResult,
    ShieldMode,
)
from agent.planner import (
    MODE_LABELS,
    PlanOutput,
    clamp_crf,
    format_seconds,
    normalize_mode,
    plan_instruction,
)

DEFAULT_BACKEND_URL = "http://127.0.0.1:8765"

RISK_LEVEL_LABELS: Dict[str, str] = {
    "pass": "通过（低风险）",
    "warn": "警告（中等泄露风险）",
    "high_risk": "高风险（存在明显泄露）",
}

STATUS_LABELS: Dict[str, str] = {
    "queued": "排队中",
    "running": "执行中",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}


class BackendRequestError(RuntimeError):
    """后端接口调用失败时抛出的中文错误。"""


@dataclass
class ExecutionContext:
    """执行过程中的共享上下文。"""

    video_id: Optional[str] = None
    whitelist_profile_id: Optional[str] = None
    videos: List[Dict[str, Any]] = field(default_factory=list)
    whitelists: List[Dict[str, Any]] = field(default_factory=list)
    job_id: Optional[str] = None
    job: Optional[Dict[str, Any]] = None
    audit_id: Optional[str] = None
    audit: Optional[Dict[str, Any]] = None
    errors: List[str] = field(default_factory=list)


def get_backend_url() -> str:
    """读取后端服务基地址。"""

    return os.getenv("PSS_BACKEND_URL", DEFAULT_BACKEND_URL).strip().rstrip("/")


def _get_poll_interval(override: Optional[float] = None) -> float:
    if override is not None:
        return max(0.0, float(override))
    raw = os.getenv("PSS_AGENT_POLL_INTERVAL", "0.25")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.25


def _get_max_polls(override: Optional[int] = None) -> int:
    if override is not None:
        return max(1, int(override))
    raw = os.getenv("PSS_AGENT_MAX_POLLS", "2400")
    try:
        return max(1, int(raw))
    except ValueError:
        return 2400


def create_backend_client(
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    timeout: float = 600.0,
) -> httpx.AsyncClient:
    """创建访问后端的异步 HTTP 客户端（禁用系统代理避免本地回环被劫持）。"""

    return httpx.AsyncClient(transport=transport, timeout=timeout, trust_env=False)


def _url(path: str) -> str:
    return f"{get_backend_url()}{path}"


def _as_list(payload: Any) -> List[Dict[str, Any]]:
    """兼容后端返回纯数组或 {items/data/...} 包装结构。"""

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("items", "data", "results", "videos", "whitelists"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if "video_id" in payload or "profile_id" in payload or "job_id" in payload:
            return [payload]
    return []


async def _request_json(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
) -> Any:
    try:
        response = await client.request(method, _url(path), json=json_body)
    except httpx.HTTPError as exc:
        raise BackendRequestError(f"无法连接后端服务（{method} {path}）：{exc}") from exc
    if response.status_code >= 400:
        detail = response.text[:300]
        raise BackendRequestError(
            f"后端接口返回错误（{method} {path}，HTTP {response.status_code}）：{detail}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise BackendRequestError(f"后端返回了非 JSON 响应（{method} {path}）") from exc


async def fetch_media_and_whitelists(
    client: httpx.AsyncClient,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """查询当前工作台的视频与白名单列表。"""

    videos_raw, whitelists_raw = await asyncio.gather(
        _request_json(client, "GET", API_ROUTES["list_videos"]),
        _request_json(client, "GET", API_ROUTES["list_whitelists"]),
    )
    return _as_list(videos_raw), _as_list(whitelists_raw)


async def submit_and_wait_job(
    client: httpx.AsyncClient,
    job_request: ShieldJobRequest,
    *,
    poll_interval: Optional[float] = None,
    max_polls: Optional[int] = None,
) -> Dict[str, Any]:
    """提交脱敏任务并轮询直至终态。"""

    interval = _get_poll_interval(poll_interval)
    limit = _get_max_polls(max_polls)
    body = job_request.model_dump(mode="json", exclude_none=True)
    job = await _request_json(client, "POST", API_ROUTES["create_job"], json_body=body)
    if not isinstance(job, dict):
        raise BackendRequestError("提交脱敏任务后后端未返回任务对象")
    job_id = job.get("job_id")
    if not job_id:
        raise BackendRequestError("提交脱敏任务后后端未返回 job_id")
    status = str(job.get("status") or "queued").lower()
    terminal = {"completed", "failed", "cancelled"}

    polls = 0
    while status not in terminal and polls < limit:
        if interval > 0:
            await asyncio.sleep(interval)
        path = API_ROUTES["get_job"].format(job_id=job_id)
        polled = await _request_json(client, "GET", path)
        if isinstance(polled, dict):
            job = polled
            status = str(job.get("status") or "").lower()
        polls += 1

    if status not in terminal:
        raise BackendRequestError(
            f"脱敏任务 {job_id} 轮询超时（已尝试 {limit} 次，当前状态：{status or '未知'}）"
        )
    return job


def _looks_like_report(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and bool(payload.get("audit_id"))
        and payload.get("risk_level") is not None
    )


async def _fetch_audit_report(
    client: httpx.AsyncClient,
    audit_id: str,
    *,
    poll_interval: Optional[float] = None,
    max_polls: Optional[int] = None,
) -> Dict[str, Any]:
    """按 audit_id 获取完整审计报告（必要时短暂轮询）。"""

    interval = _get_poll_interval(poll_interval)
    limit = _get_max_polls(max_polls)
    path = API_ROUTES["get_audit"].format(audit_id=audit_id)
    last_payload: Any = None
    for attempt in range(limit):
        payload = await _request_json(client, "GET", path)
        last_payload = payload
        if _looks_like_report(payload):
            return payload
        if isinstance(payload, dict):
            status = str(payload.get("status") or "").lower()
            if status in {"failed", "cancelled"}:
                raise BackendRequestError(f"审计任务 {audit_id} 执行失败：{payload.get('error') or status}")
        if attempt == limit - 1:
            break
        if interval > 0:
            await asyncio.sleep(interval)
    raise BackendRequestError(f"未能获取到完整审计报告（audit_id={audit_id}）")


async def run_audit_for_job(
    client: httpx.AsyncClient,
    job_id: str,
    simulate_reencode_crf: int = 28,
    *,
    original_video_path: Optional[str] = None,
    shielded_video_path: Optional[str] = None,
    poll_interval: Optional[float] = None,
    max_polls: Optional[int] = None,
) -> Dict[str, Any]:
    """对指定脱敏任务触发红蓝安全体检并获取报告。"""

    crf = clamp_crf(simulate_reencode_crf)
    audit_request = PrivacyAuditRequest(
        job_id=job_id,
        original_video_path=original_video_path,
        shielded_video_path=shielded_video_path,
        simulate_reencode_crf=crf,
    )
    body = audit_request.model_dump(mode="json", exclude_none=True)
    payload = await _request_json(client, "POST", API_ROUTES["run_audit"], json_body=body)
    if _looks_like_report(payload):
        return payload
    if isinstance(payload, dict) and payload.get("audit_id"):
        return await _fetch_audit_report(
            client,
            str(payload["audit_id"]),
            poll_interval=poll_interval,
            max_polls=max_polls,
        )
    raise BackendRequestError("触发红蓝体检后后端未返回 audit_id")


def _choose_video(videos: List[Dict[str, Any]], instruction: str) -> Optional[str]:
    for video in videos:
        video_id = video.get("video_id")
        filename = str(video.get("filename") or "")
        if video_id and (video_id in instruction or (filename and filename in instruction)):
            return str(video_id)
    for video in videos:
        if video.get("video_id"):
            return str(video["video_id"])
    return None


def _choose_whitelist(
    whitelists: List[Dict[str, Any]], instruction: str
) -> Optional[str]:
    for profile in whitelists:
        profile_id = profile.get("profile_id")
        name = str(profile.get("name") or "")
        if profile_id and (profile_id in instruction or (name and name in instruction)):
            return str(profile_id)
    for profile in whitelists:
        if profile.get("profile_id"):
            return str(profile["profile_id"])
    return None


def _resolve_whitelist(
    ctx: ExecutionContext, request: AgentChatRequest, instruction: str
) -> Optional[str]:
    if request.whitelist_profile_id:
        return request.whitelist_profile_id
    if ctx.whitelist_profile_id:
        return ctx.whitelist_profile_id
    if ctx.whitelists:
        return _choose_whitelist(ctx.whitelists, instruction)
    return None


def _coerce_optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return max(0.0, round(float(value), 3))
    except (TypeError, ValueError):
        return None


def _build_shield_request(
    args: Dict[str, Any],
    ctx: ExecutionContext,
    instruction: str,
    request: AgentChatRequest,
    defaults: Optional[PlanOutput] = None,
) -> ShieldJobRequest:
    intent = defaults.intent if defaults is not None else None
    video_id = args.get("video_id") or ctx.video_id or request.video_id
    if not video_id:
        raise BackendRequestError("缺少 video_id，且未能从后端视频列表中自动匹配到可用视频")
    mode = normalize_mode(args.get("mode"))
    if mode is None:
        mode = intent.mode if intent is not None else ShieldMode.PROPOSED_FREQ_SCRAMBLE
    use_whitelist = bool(args.get("use_whitelist")) or bool(
        intent.use_whitelist if intent is not None else False
    )
    whitelist_profile_id = args.get("whitelist_profile_id") or request.whitelist_profile_id
    if not whitelist_profile_id and ctx.whitelist_profile_id:
        whitelist_profile_id = ctx.whitelist_profile_id
    if not whitelist_profile_id and use_whitelist:
        whitelist_profile_id = _resolve_whitelist(ctx, request, instruction)

    start_sec = _coerce_optional_float(args.get("start_sec"))
    end_sec = _coerce_optional_float(args.get("end_sec"))
    if intent is not None:
        if start_sec is None:
            start_sec = intent.start_sec
        if end_sec is None:
            end_sec = intent.end_sec
    if start_sec is not None and end_sec is not None and end_sec < start_sec:
        start_sec, end_sec = end_sec, start_sec

    if "draw_debug" in args and args.get("draw_debug") is not None:
        draw_debug = bool(args.get("draw_debug"))
    else:
        draw_debug = bool(intent.draw_debug) if intent is not None else False

    if "auto_audit" in args and args.get("auto_audit") is not None:
        auto_audit = bool(args.get("auto_audit"))
    else:
        auto_audit = bool(intent.auto_audit) if intent is not None else False

    raw_crf = args.get("audit_crf")
    if raw_crf is None:
        raw_crf = intent.audit_crf if intent is not None else 28
    audit_crf = clamp_crf(raw_crf)

    return ShieldJobRequest(
        video_id=str(video_id),
        mode=mode,
        whitelist_profile_id=str(whitelist_profile_id) if whitelist_profile_id else None,
        start_sec=start_sec,
        end_sec=end_sec,
        draw_debug=draw_debug,
        auto_audit=auto_audit,
        audit_crf=audit_crf,
    )


def _render_plan_only(plan: PlanOutput, steps: List[AgentActionStep]) -> str:
    lines = [
        "## 执行计划（仅规划，尚未执行）",
        "",
        f"**计划摘要**：{plan.plan_summary}",
        "",
        "### 拟执行步骤",
    ]
    for index, step in enumerate(steps, start=1):
        args_text = json.dumps(step.arguments, ensure_ascii=False)
        lines.append(f"{index}. `{step.tool_name}`：`{args_text}`")
    lines.extend(
        [
            "",
            "> 当前为仅规划模式（execute=False 或指令要求仅计划不执行），未向后端发起任何修改类请求。"
            "确认计划后可设置 `execute=true` 执行。",
        ]
    )
    return "\n".join(lines)


def _render_execute_reply(
    plan: PlanOutput,
    steps: List[AgentActionStep],
    ctx: ExecutionContext,
) -> str:
    lines = [
        "## PrivacyShield Studio 执行结果",
        "",
        f"**计划摘要**：{plan.plan_summary}",
        "",
        "### 执行步骤",
        "| 序号 | 工具 | 状态 | 结果摘要 |",
        "| --- | --- | --- | --- |",
    ]
    for index, step in enumerate(steps, start=1):
        summary = (step.result_summary or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {index} | `{step.tool_name}` | {step.status} | {summary} |")

    if ctx.job:
        job = ctx.job
        status = str(job.get("status") or "").lower()
        mode = normalize_mode(job.get("mode"))
        mode_label = MODE_LABELS.get(mode, mode.value) if mode else "未知模式"
        lines.extend(
            [
                "",
                "### 脱敏任务",
                f"- 任务 ID：`{ctx.job_id or job.get('job_id')}`",
                f"- 视频 ID：`{job.get('video_id') or ctx.video_id or '未知'}`",
                f"- 脱敏模式：{mode_label}（`{job.get('mode') or (mode.value if mode else '')}`）",
                f"- 任务状态：{STATUS_LABELS.get(status, status or '未知')}（`{status or 'unknown'}`）",
            ]
        )
        output = job.get("output_video_url") or job.get("output_video_path")
        if output:
            lines.append(f"- 输出视频：{output}")
        if job.get("total_frames") is not None:
            lines.append(
                f"- 处理帧数：{job.get('total_frames')}，耗时：{job.get('elapsed_sec')}s，"
                f"平均帧率：{job.get('fps')} FPS"
            )
        if job.get("error"):
            lines.append(f"- 失败原因：{job.get('error')}")

    if ctx.audit:
        report = ctx.audit
        risk = str(report.get("risk_level") or "")
        risk_label = RISK_LEVEL_LABELS.get(risk, risk or "未知")
        lines.extend(
            [
                "",
                "### 红蓝安全体检报告",
                f"- 审计 ID：`{ctx.audit_id or report.get('audit_id')}`",
                f"- 风险等级：{risk_label}（`{risk}`）",
                f"- 模拟二次压缩 CRF：{report.get('reencode_crf')}",
                f"- 抽样帧数：{report.get('sampled_frames')}",
                f"- 直接攻击重识别率：{report.get('reid_attack_rate')}，"
                f"二次压缩后重识别率：{report.get('reencode_reid_attack_rate')}",
                f"- 平均 PSNR：{report.get('mean_psnr_db')} dB，平均 SSIM：{report.get('mean_ssim')}，"
                f"疑似泄露帧：{report.get('leak_frame_count')}",
            ]
        )
        summary_md = report.get("summary_markdown")
        if summary_md:
            lines.extend(["", "#### 体检总结", "", str(summary_md)])

    if ctx.errors:
        lines.extend(["", "### 异常提示", *[f"- {err}" for err in ctx.errors]])

    if not ctx.job and not ctx.audit:
        lines.extend(["", "> 未成功执行脱敏任务，请检查后端服务状态或视频、白名单配置。"])

    return "\n".join(lines)


async def execute_plan(
    plan: PlanOutput,
    request: AgentChatRequest,
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    client: Optional[httpx.AsyncClient] = None,
    poll_interval: Optional[float] = None,
    max_polls: Optional[int] = None,
) -> AgentChatResponse:
    """按计划顺序执行步骤并汇总中文回复。"""

    steps = [step.model_copy(deep=True) for step in plan.steps]
    ctx = ExecutionContext(
        video_id=request.video_id,
        whitelist_profile_id=request.whitelist_profile_id,
    )
    instruction = request.instruction

    own_client = client is None
    if client is None:
        client = create_backend_client(transport=transport)

    try:
        for index, step in enumerate(steps):
            if step.tool_name == "list_media_and_whitelists":
                try:
                    videos, whitelists = await fetch_media_and_whitelists(client)
                    ctx.videos = videos
                    ctx.whitelists = whitelists
                    if not ctx.video_id:
                        ctx.video_id = _choose_video(videos, instruction)
                    if not ctx.whitelist_profile_id and ctx.whitelists:
                        chosen = _choose_whitelist(ctx.whitelists, instruction)
                        if chosen and (
                            request.whitelist_profile_id
                            or plan.intent.use_whitelist
                            or any(
                                s.tool_name == "run_video_privacy_shield"
                                and s.arguments.get("use_whitelist")
                                for s in steps
                            )
                        ):
                            ctx.whitelist_profile_id = chosen
                    step.status = "executed"
                    step.result_summary = (
                        f"发现 {len(videos)} 个视频、{len(whitelists)} 个白名单档案；"
                        f"选中视频 {ctx.video_id or '未找到'}，"
                        f"白名单 {ctx.whitelist_profile_id or '未启用'}"
                    )
                    # 同步解析后的 video_id 与 whitelist_profile_id 到后续步骤
                    for later in steps[index + 1 :]:
                        if later.tool_name == "run_video_privacy_shield":
                            if later.arguments.get("video_id") is None and ctx.video_id:
                                later.arguments["video_id"] = ctx.video_id
                            if (
                                later.arguments.get("whitelist_profile_id") is None
                                and ctx.whitelist_profile_id
                            ):
                                later.arguments["whitelist_profile_id"] = ctx.whitelist_profile_id
                except Exception as exc:  # 列表查询失败不阻断已知 ID 的后续执行
                    step.status = "failed"
                    step.result_summary = f"查询视频与白名单失败：{exc}"
                    ctx.errors.append(step.result_summary)

            elif step.tool_name == "run_video_privacy_shield":
                try:
                    job_request = _build_shield_request(
                        step.arguments, ctx, instruction, request, plan
                    )
                    ctx.video_id = job_request.video_id
                    ctx.whitelist_profile_id = job_request.whitelist_profile_id
                    step.arguments = job_request.model_dump(mode="json", exclude_none=True)
                    job = await submit_and_wait_job(
                        client,
                        job_request,
                        poll_interval=poll_interval,
                        max_polls=max_polls,
                    )
                    ctx.job = job
                    ctx.job_id = str(job.get("job_id") or "")
                    status = str(job.get("status") or "").lower()
                    if status == "failed":
                        error_msg = str(job.get("error") or "未知错误")
                        step.status = "failed"
                        step.result_summary = f"脱敏任务 {ctx.job_id} 执行失败：{error_msg}"
                        ctx.errors.append(step.result_summary)
                        break
                    step.status = "executed"
                    output = job.get("output_video_url") or job.get("output_video_path") or "未提供"
                    step.result_summary = (
                        f"脱敏任务 {ctx.job_id} 完成，输出：{output}，"
                        f"处理帧数 {job.get('total_frames', 0)}"
                    )
                    # 若任务已自动产出审计结果，则同步给后续步骤
                    if job.get("audit_id"):
                        ctx.audit_id = str(job["audit_id"])
                        for later in steps[index + 1 :]:
                            if (
                                later.tool_name == "run_privacy_redteam_audit"
                                and later.arguments.get("job_id") is None
                            ):
                                later.arguments["job_id"] = ctx.job_id
                except Exception as exc:
                    step.status = "failed"
                    step.result_summary = f"脱敏任务执行失败：{exc}"
                    ctx.errors.append(step.result_summary)
                    break

            elif step.tool_name == "run_privacy_redteam_audit":
                try:
                    if not ctx.job_id:
                        raise BackendRequestError("缺少 job_id，无法发起红蓝安全体检")
                    step.arguments["job_id"] = ctx.job_id
                    crf = clamp_crf(step.arguments.get("simulate_reencode_crf", 28))
                    step.arguments["simulate_reencode_crf"] = crf
                    existing_audit_id = (
                        ctx.audit_id or (ctx.job or {}).get("audit_id")
                    )
                    if existing_audit_id:
                        report = await _fetch_audit_report(
                            client,
                            str(existing_audit_id),
                            poll_interval=poll_interval,
                            max_polls=max_polls,
                        )
                    else:
                        report = await run_audit_for_job(
                            client,
                            ctx.job_id,
                            crf,
                            original_video_path=(ctx.job or {}).get("original_video_path"),
                            shielded_video_path=(ctx.job or {}).get("output_video_path"),
                            poll_interval=poll_interval,
                            max_polls=max_polls,
                        )
                    ctx.audit = report
                    ctx.audit_id = str(report.get("audit_id") or existing_audit_id or "")
                    risk = str(report.get("risk_level") or "")
                    risk_label = RISK_LEVEL_LABELS.get(risk, risk or "未知")
                    step.status = "executed"
                    step.result_summary = (
                        f"体检报告 {ctx.audit_id}：风险等级 {risk_label}（CRF {crf}），"
                        f"重识别率 {report.get('reid_attack_rate')}，"
                        f"二次压缩后重识别率 {report.get('reencode_reid_attack_rate')}"
                    )
                except Exception as exc:
                    step.status = "failed"
                    step.result_summary = f"红蓝安全体检失败：{exc}"
                    ctx.errors.append(step.result_summary)
                    break

            else:
                step.status = "failed"
                step.result_summary = f"未知工具：{step.tool_name}"
                ctx.errors.append(step.result_summary)
                break
    finally:
        if own_client:
            await client.aclose()

    reply = _render_execute_reply(plan, steps, ctx)
    return AgentChatResponse(
        plan_summary=plan.plan_summary,
        steps=steps,
        job_id=ctx.job_id,
        audit_id=ctx.audit_id,
        reply_markdown=reply,
    )


async def run_agent(
    request: AgentChatRequest,
    *,
    plan: Optional[PlanOutput] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    client: Optional[httpx.AsyncClient] = None,
    llm_transport: Optional[httpx.AsyncBaseTransport] = None,
    llm_client: Optional[httpx.AsyncClient] = None,
    poll_interval: Optional[float] = None,
    max_polls: Optional[int] = None,
    use_llm: bool = True,
) -> AgentChatResponse:
    """Agent 总入口：规划指令，并在需要时执行后端编排流程。"""

    plan_output = plan or await plan_instruction(
        request,
        llm_transport=llm_transport,
        llm_client=llm_client,
        use_llm=use_llm,
    )
    if not plan_output.execute:
        steps = [step.model_copy(deep=True) for step in plan_output.steps]
        return AgentChatResponse(
            plan_summary=plan_output.plan_summary,
            steps=steps,
            job_id=None,
            audit_id=None,
            reply_markdown=_render_plan_only(plan_output, steps),
        )
    return await execute_plan(
        plan_output,
        request,
        transport=transport,
        client=client,
        poll_interval=poll_interval,
        max_polls=max_polls,
    )
