"""
FastAPI 路由：暴露自然语言编排入口 POST /api/agent/run。

backend/main.py 可直接 include_router(agent.router.router) 挂载。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
import httpx

from shared.contracts import API_ROUTES, AgentChatRequest, AgentChatResponse
from agent.executor import run_agent

router = APIRouter(tags=["agent"])


@router.post(API_ROUTES["agent_run"], response_model=AgentChatResponse)
async def agent_run(
    request: AgentChatRequest,
    http_request: Request,
) -> AgentChatResponse:
    """接收自然语言指令，直接通过进程内 ASGI 通道调度后端，不受服务监听端口变化影响。"""

    transport = httpx.ASGITransport(app=http_request.app)
    return await run_agent(request, transport=transport)
