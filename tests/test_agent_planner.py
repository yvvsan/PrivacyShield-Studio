"""PrivacyShield Studio Agent 规划器、执行器、路由与 MCP Server 单元测试。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent import mcp_server
from agent.executor import run_agent
from agent.planner import (
    fallback_parse,
    plan_instruction,
)
from agent.router import router
from shared.contracts import (
    API_ROUTES,
    AgentChatRequest,
    AgentChatResponse,
    ShieldMode,
)


def _disable_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "offline-test")


def test_fallback_full_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    instruction = (
        "保留白名单里的我，把 0:05 到 0:20 出现的路人用抗压缩频域扰动打码，"
        "再按 CRF 30 做一次微信压缩红蓝体检"
    )
    request = AgentChatRequest(
        instruction=instruction,
        video_id="vid-001",
        whitelist_profile_id="wl-001",
        execute=True,
    )
    plan = asyncio.run(plan_instruction(request))

    assert plan.intent.source == "fallback"
    assert plan.intent.mode == ShieldMode.PROPOSED_FREQ_SCRAMBLE
    assert plan.intent.start_sec == 5.0
    assert plan.intent.end_sec == 20.0
    assert plan.intent.audit_crf == 30
    assert plan.intent.auto_audit is True
    assert plan.intent.draw_debug is False
    assert plan.intent.use_whitelist is True
    assert plan.execute is True

    assert [s.tool_name for s in plan.steps] == [
        "list_media_and_whitelists",
        "run_video_privacy_shield",
        "run_privacy_redteam_audit",
    ]
    shield_args = plan.steps[1].arguments
    assert shield_args["video_id"] == "vid-001"
    assert shield_args["whitelist_profile_id"] == "wl-001"
    assert shield_args["mode"] == "proposed_freq_scramble"
    assert shield_args["start_sec"] == 5.0
    assert shield_args["end_sec"] == 20.0
    assert shield_args["audit_crf"] == 30
    assert shield_args["auto_audit"] is True
    assert plan.steps[2].arguments["simulate_reencode_crf"] == 30
    assert "频域" in plan.plan_summary
    assert "CRF 30" in plan.plan_summary


@pytest.mark.parametrize(
    "instruction, expected_mode, expected_start, expected_end",
    [
        ("00:05-00:20 使用自适应模糊处理", ShieldMode.PROPOSED_ADAPTIVE_BLUR, 5.0, 20.0),
        ("5s-20s 固定帧基线", ShieldMode.BASELINE_FRAME_FIXED, 5.0, 20.0),
        ("5秒到20秒 全员打码", ShieldMode.BASELINE_ALL_MASK, 5.0, 20.0),
        ("0:05 到 0:20 频域扰动", ShieldMode.PROPOSED_FREQ_SCRAMBLE, 5.0, 20.0),
    ],
)
def test_fallback_time_and_modes(
    instruction: str,
    expected_mode: ShieldMode,
    expected_start: float,
    expected_end: float,
) -> None:
    intent = fallback_parse(instruction)
    assert intent.mode == expected_mode
    assert intent.start_sec == expected_start
    assert intent.end_sec == expected_end


def test_fallback_crf_clamp_debug_and_audit_triggers() -> None:
    high = fallback_parse("全员打码并开启调试框，CRF 99 做红蓝体检")
    assert high.mode == ShieldMode.BASELINE_ALL_MASK
    assert high.draw_debug is True
    assert high.auto_audit is True
    assert high.audit_crf == 40

    low = fallback_parse("固定帧，CRF=5，不要做体检")
    assert low.mode == ShieldMode.BASELINE_FRAME_FIXED
    assert low.audit_crf == 18
    assert low.auto_audit is False

    wechat = fallback_parse("用自适应模糊处理，再模拟微信压缩")
    assert wechat.auto_audit is True
    assert 18 <= wechat.audit_crf <= 40


def test_fallback_plan_only_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    request = AgentChatRequest(
        instruction="先别执行，帮我对比看看应该选自适应模糊还是频域扰动，列出步骤计划",
        execute=True,
    )
    plan = asyncio.run(plan_instruction(request))
    assert plan.intent.plan_only is True
    assert plan.execute is False
    assert plan.steps[0].tool_name == "list_media_and_whitelists"


def test_llm_client_parses_structured_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "mock-qwen")

    calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append({"url": str(request.url), "body": json.loads(request.content)})
        content = (
            "```json\n"
            + json.dumps(
                {
                    "mode": "baseline_all_mask",
                    "start_sec": 1,
                    "end_sec": 3,
                    "draw_debug": True,
                    "auto_audit": True,
                    "audit_crf": 33,
                    "use_whitelist": False,
                    "plan_only": False,
                    "plan_summary": "模型生成的计划摘要",
                },
                ensure_ascii=False,
            )
            + "\n```"
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )

    request = AgentChatRequest(instruction="随便说点什么", execute=True)
    plan = asyncio.run(
        plan_instruction(request, llm_transport=httpx.MockTransport(handler))
    )
    assert len(calls) == 1
    assert calls[0]["url"] == "http://llm.test/v1/chat/completions"
    assert calls[0]["body"]["model"] == "mock-qwen"
    assert plan.intent.source == "llm"
    assert plan.intent.mode == ShieldMode.BASELINE_ALL_MASK
    assert plan.intent.start_sec == 1.0
    assert plan.intent.end_sec == 3.0
    assert plan.intent.draw_debug is True
    assert plan.intent.audit_crf == 33
    assert plan.plan_summary == "模型生成的计划摘要"


def test_llm_invalid_response_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "不是 JSON"}}]})

    request = AgentChatRequest(instruction="0:05 到 0:20 用频域扰动打码", execute=True)
    plan = asyncio.run(
        plan_instruction(request, llm_transport=httpx.MockTransport(handler))
    )
    assert plan.intent.source == "fallback"
    assert plan.intent.mode == ShieldMode.PROPOSED_FREQ_SCRAMBLE
    assert plan.intent.start_sec == 5.0
    assert plan.intent.end_sec == 20.0


def test_execute_false_returns_plan_without_backend_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"execute=False 不应发起请求：{request.method} {request.url}")

    request = AgentChatRequest(
        instruction="全员打码并开启调试框，导出后自动做隐私体检",
        video_id="vid-001",
        execute=False,
    )
    response = asyncio.run(
        run_agent(request, transport=httpx.MockTransport(handler))
    )
    assert isinstance(response, AgentChatResponse)
    assert response.job_id is None
    assert response.audit_id is None
    assert response.steps
    assert all(step.status == "planned" for step in response.steps)
    assert [s.tool_name for s in response.steps] == [
        "list_media_and_whitelists",
        "run_video_privacy_shield",
        "run_privacy_redteam_audit",
    ]
    shield_args = response.steps[1].arguments
    assert shield_args["mode"] == "baseline_all_mask"
    assert shield_args["draw_debug"] is True
    assert shield_args["auto_audit"] is True
    assert "仅规划" in response.reply_markdown or "执行计划" in response.reply_markdown


def test_execute_true_full_workflow_with_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_llm(monkeypatch)
    monkeypatch.setenv("PSS_BACKEND_URL", "http://backend.test")

    state = {
        "job_polls": 0,
        "audit_polls": 0,
        "job_body": None,
        "audit_body": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == API_ROUTES["list_videos"]:
            return httpx.Response(
                200,
                json=[
                    {
                        "video_id": "vid-001",
                        "filename": "demo.mp4",
                        "file_path": "storage/uploads/demo.mp4",
                        "width": 1280,
                        "height": 720,
                        "fps": 30.0,
                        "total_frames": 300,
                        "duration_sec": 10.0,
                    }
                ],
            )
        if request.method == "GET" and path == API_ROUTES["list_whitelists"]:
            return httpx.Response(
                200,
                json=[{"profile_id": "wl-001", "name": "我自己", "image_paths": []}],
            )
        if request.method == "POST" and path == API_ROUTES["create_job"]:
            state["job_body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "job_id": "job-001",
                    "video_id": "vid-001",
                    "mode": state["job_body"]["mode"],
                    "status": "queued",
                },
            )
        if request.method == "GET" and path == "/api/jobs/job-001":
            state["job_polls"] += 1
            if state["job_polls"] < 2:
                return httpx.Response(
                    200,
                    json={"job_id": "job-001", "video_id": "vid-001", "status": "running"},
                )
            return httpx.Response(
                200,
                json={
                    "job_id": "job-001",
                    "video_id": "vid-001",
                    "mode": "proposed_freq_scramble",
                    "status": "completed",
                    "output_video_path": "storage/outputs/out.mp4",
                    "output_video_url": "/media/outputs/out.mp4",
                    "total_frames": 100,
                    "elapsed_sec": 1.5,
                    "fps": 66.7,
                    "avg_sigma": 12.5,
                    "audit_id": None,
                },
            )
        if request.method == "POST" and path == API_ROUTES["run_audit"]:
            state["audit_body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"audit_id": "audit-001", "status": "running"},
            )
        if request.method == "GET" and path == "/api/audits/audit-001":
            state["audit_polls"] += 1
            return httpx.Response(
                200,
                json={
                    "audit_id": "audit-001",
                    "job_id": "job-001",
                    "risk_level": "pass",
                    "sampled_frames": 10,
                    "mean_psnr_db": 30.5,
                    "mean_ssim": 0.92,
                    "reid_attack_rate": 0.01,
                    "reencode_crf": 30,
                    "reencode_reid_attack_rate": 0.02,
                    "reencode_psnr_db": 28.4,
                    "leak_frame_count": 0,
                    "risk_frames": [],
                    "summary_markdown": "本次红蓝体检通过，残余重识别率达标。",
                },
            )
        raise AssertionError(f"未预期的后端请求：{request.method} {path}")

    request = AgentChatRequest(
        instruction=(
            "保留白名单里的我，把 0:05 到 0:20 出现的路人用抗压缩频域扰动打码，"
            "再按 CRF 30 做一次微信压缩红蓝体检"
        ),
        execute=True,
    )
    response = asyncio.run(
        run_agent(
            request,
            transport=httpx.MockTransport(handler),
            poll_interval=0,
            max_polls=5,
        )
    )

    assert response.job_id == "job-001"
    assert response.audit_id == "audit-001"
    assert [s.status for s in response.steps] == ["executed", "executed", "executed"]

    job_body = state["job_body"]
    assert job_body["video_id"] == "vid-001"
    assert job_body["whitelist_profile_id"] == "wl-001"
    assert job_body["mode"] == "proposed_freq_scramble"
    assert job_body["start_sec"] == 5.0
    assert job_body["end_sec"] == 20.0
    assert job_body["draw_debug"] is False
    assert job_body["auto_audit"] is True
    assert job_body["audit_crf"] == 30

    assert state["job_polls"] >= 2
    assert state["audit_body"]["job_id"] == "job-001"
    assert state["audit_body"]["simulate_reencode_crf"] == 30
    assert state["audit_polls"] >= 1

    assert "job-001" in response.reply_markdown
    assert "audit-001" in response.reply_markdown
    assert "通过" in response.reply_markdown
    assert "CRF：30" in response.reply_markdown or "CRF 30" in response.reply_markdown


def test_router_endpoint_returns_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    response = client.post(
        API_ROUTES["agent_run"],
        json={
            "instruction": "全员打码并开启调试框，导出后自动做隐私体检",
            "video_id": "vid-001",
            "execute": False,
        },
    )
    assert response.status_code == 200
    payload = AgentChatResponse.model_validate(response.json())
    assert payload.job_id is None
    assert payload.plan_summary
    assert payload.steps
    assert payload.reply_markdown


def test_mcp_server_registers_four_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    tools = asyncio.run(mcp_server.server.list_tools())
    tool_map = {tool.name: tool for tool in tools}
    expected = {
        "list_media_and_whitelists",
        "plan_privacy_workflow",
        "run_video_privacy_shield",
        "run_privacy_redteam_audit",
    }
    assert set(tool_map.keys()) == expected

    plan_schema = tool_map["plan_privacy_workflow"].input_schema
    assert "instruction" in plan_schema.get("properties", {})

    shield_schema = tool_map["run_video_privacy_shield"].input_schema
    shield_props = shield_schema.get("properties", {})
    for field in (
        "video_id",
        "mode",
        "whitelist_profile_id",
        "start_sec",
        "end_sec",
        "auto_audit",
    ):
        assert field in shield_props

    audit_schema = tool_map["run_privacy_redteam_audit"].input_schema
    audit_props = audit_schema.get("properties", {})
    assert "job_id" in audit_props
    assert "simulate_reencode_crf" in audit_props


def test_fallback_safe_audit_does_not_trigger_all_mask_and_parses_compact_time_range() -> None:
    intent = fallback_parse(
        "把这段视频 0 到 3 秒用抗压缩频域扰动处理，并跑一次红蓝安全体检"
    )
    assert intent.mode == ShieldMode.PROPOSED_FREQ_SCRAMBLE
    assert intent.start_sec == 0.0
    assert intent.end_sec == 3.0
    assert intent.auto_audit is True

    prefix_intent = fallback_parse("对前 5 秒做自适应模糊，并跑安全体检")
    assert prefix_intent.mode == ShieldMode.PROPOSED_ADAPTIVE_BLUR
    assert prefix_intent.start_sec == 0.0
    assert prefix_intent.end_sec == 5.0
    assert prefix_intent.auto_audit is True


def test_fallback_negations_for_whitelist_and_all_mask() -> None:
    intent1 = fallback_parse("不要全员打码，用自适应模糊处理，且不用白名单")
    assert intent1.mode == ShieldMode.PROPOSED_ADAPTIVE_BLUR
    assert intent1.use_whitelist is False

    intent2 = fallback_parse("别启用白名单，别全员打码，直接抗压缩频域扰动")
    assert intent2.mode == ShieldMode.PROPOSED_FREQ_SCRAMBLE
    assert intent2.use_whitelist is False


def test_mcp_shield_tool_exposes_crf_and_debug_params(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_llm(monkeypatch)
    tools = asyncio.run(mcp_server.server.list_tools())
    tool_map = {tool.name: tool for tool in tools}
    props = tool_map["run_video_privacy_shield"].input_schema.get("properties", {})
    assert "audit_crf" in props
    assert "draw_debug" in props
