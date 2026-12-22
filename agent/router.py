"""
FastAPI 路由：暴露自然语言编排入口 POST /api/agent/run。

backend/main.py 可直接 include_router(agent.router.router) 挂载。
"""

from __future__ import annotations

from fastapi import APIRouter

from shared.contracts import API_ROUTES, AgentChatRequest, AgentChatResponse
from agent.executor import run_agent

router = APIRouter(tags=["agent"])


@router.post(API_ROUTES["agent_run"], response_model=AgentChatResponse)
async def agent_run(request: AgentChatRequest) -> AgentChatResponse:
    """接收自然语言指令，返回结构化计划与（可选）执行结果。"""

    return await run_agent(request)
