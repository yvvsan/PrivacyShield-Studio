# Worker 2 Brief — `worker-agent`（自然语言任务编排 Agent + MCP Server）

## 角色与文件边界
你负责 **PrivacyShield Studio** 的自然语言意图规划 Agent 与标准 MCP Server，使系统既能在 Web 工作台内通过自然语言驱动脱敏和审计，也能直接挂载到 Antigravity / Claude Code / DSH 等 AI 客户端中作为工具使用。
- **允许创建/修改的路径**：`agent/**`、`tests/test_agent_*.py`
- **禁止修改的路径**：`shared/**`、`backend/**`、`frontend/**`、`realtime/**`
- 必须严格导入并使用 `shared.contracts` 中的 `AgentChatRequest`、`AgentChatResponse`、`AgentActionStep`、`ShieldJobRequest`、`PrivacyAuditRequest`、`ShieldMode` 与 `API_ROUTES`。

## 核心需求清单

1. **结构化工具规划与自然语言编排器 (`agent/planner.py`)**
   - 接入 OpenAI 兼容客户端（读取环境变量 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`，默认兼容本地 Qwen4 `http://127.0.0.1:8080/v1`）。
   - 支持将自然语言指令解析为结构化执行计划（`List[AgentActionStep]`），示例指令包括：
     - 「保留白名单里的我，把 0:05 到 0:20 出现的路人用抗压缩频域扰动打码，再按 CRF 30 做一次微信压缩红蓝体检」
     - 「先别执行，帮我对比看看应该选自适应模糊还是频域扰动，列出步骤计划」
     - 「全员打码并开启调试框，导出后自动做隐私体检」
   - **强鲁棒规则兜底（Fallback Parser）**：当本地/云端 LLM 服务未启动或超时时，自动平滑降级到基于正则与关键词的确定性中文意图解析器（能正确提取时间区间 `mm:ss` / `Xs-Ys`、算法模式、`CRF` 数值、是否 `auto_audit`、是否 `draw_debug`），保证离线测试和演示永不瘫痪。
   - **执行器 (`agent/executor.py`)**：当 `request.execute=True` 时，通过 `httpx.AsyncClient` 调用后端 REST API（默认 `http://127.0.0.1:8765`，可通过 `PSS_BACKEND_URL` 配置）依次执行查询白名单 → 提交脱敏任务 → 轮询状态或触发审计，汇总返回可读的中文 `reply_markdown`、`job_id` 与 `audit_id`。

2. **FastAPI 路由导出 (`agent/router.py`)**
   - 导出名为 `router` 的 `APIRouter`，实现 `POST /api/agent/run`，入参为 `AgentChatRequest`，返回 `AgentChatResponse`，供 `backend/main.py` 自动挂载。

3. **标准 MCP Server (`agent/mcp_server.py`)**
   - 基于官方 `mcp` Python SDK（`FastMCP`）暴露 4 个清晰工具：
     - `list_media_and_whitelists()`：查看当前工作台已上传视频与白名单列表；
     - `plan_privacy_workflow(instruction, video_id, whitelist_profile_id)`：自然语言解析为脱敏与审计计划；
     - `run_video_privacy_shield(video_id, mode, whitelist_profile_id, start_sec, end_sec, auto_audit)`：触发脱敏任务并返回结果；
     - `run_privacy_redteam_audit(job_id, simulate_reencode_crf)`：对已完成任务执行红蓝安全体检并返回中文总结与风险等级。
   - 提供 `agent/README.md` 说明如何在 Claude Desktop / Antigravity / DSH 中通过 stdio 接入本 MCP Server。

## 验收标准
编写并运行单元测试（使用 `httpx.MockTransport` 或 mock 后端响应，不依赖外部真实 LLM 服务）：
```powershell
pytest tests/test_agent_planner.py -v
```
测试须覆盖：LLM 离线时的中文自然语言规则兜底解析（时间段/模式/CRF/调试框）、`execute=False` 仅返回计划、`execute=True` 全流程工具编排调用、以及 MCP 工具注册清单校验。
