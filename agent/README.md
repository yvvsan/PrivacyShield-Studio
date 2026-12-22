# PrivacyShield Studio Agent 与 MCP Server

本目录实现 PrivacyShield Studio 的自然语言任务编排 Agent 与标准 MCP（Model Context Protocol）工具服务，包含：

- `planner.py`：接入 OpenAI 兼容大模型（读取 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`）将中文指令解析为结构化 `AgentActionStep` 列表与中文 `plan_summary`；当模型未配置、不可达、超时或返回非法 JSON 时，自动降级为确定性中文规则解析器。
- `executor.py`：通过 `httpx.AsyncClient` 调用后端 REST API（基地址读取 `PSS_BACKEND_URL`，默认 `http://127.0.0.1:8765`，路径全部来自 `shared.contracts.API_ROUTES`），按「查询视频与白名单 → 提交脱敏任务 → 轮询任务状态 → 按需红蓝体检并获取报告」顺序执行，并生成中文 `reply_markdown`。
- `router.py`：导出 FastAPI `router`，实现 `POST /api/agent/run`，供 `backend/main.py` 自动挂载。
- `mcp_server.py`：基于官方 `mcp` Python SDK 的标准 MCP Server（兼容 mcp 2.x 的 `MCPServer` 与 mcp 1.x 的 `FastMCP`），通过 stdio 暴露 4 个工具。

## 一、环境变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI 兼容服务地址，例如本地 Qwen llama.cpp / vLLM；设为空或 `off` 可强制禁用大模型直接走规则兜底 | `http://127.0.0.1:8080/v1` |
| `LLM_API_KEY` | 兼容接口的 API Key，本地服务可留空或填占位值 | `local-no-key-needed` |
| `LLM_MODEL` | 模型名称 | `qwen4` |
| `PSS_BACKEND_URL` | 后端服务基地址 | `http://127.0.0.1:8765` |
| `PSS_AGENT_POLL_INTERVAL` | 轮询任务/审计状态的间隔秒数 | `0.25` |
| `PSS_AGENT_MAX_POLLS` | 轮询最大次数 | `240` |

## 二、MCP 工具清单

| 工具名 | 参数 | 说明 |
| --- | --- | --- |
| `list_media_and_whitelists` | 无 | 查看当前工作台已上传视频与白名单档案 |
| `plan_privacy_workflow` | `instruction`, `video_id`, `whitelist_profile_id` | 将自然语言解析为脱敏与审计计划，仅规划不执行 |
| `run_video_privacy_shield` | `video_id`, `mode`, `whitelist_profile_id`, `start_sec`, `end_sec`, `auto_audit` | 触发脱敏任务，按需自动执行红蓝体检并返回结果 |
| `run_privacy_redteam_audit` | `job_id`, `simulate_reencode_crf` | 对已完成任务执行红蓝安全体检，返回中文总结与风险等级 |

## 三、本地启动自检

在项目根目录（确保 `shared` 与 `agent` 均可被 Python 导入），先启动后端服务，再验证 MCP 模块可正常加载：

```powershell
$env:PSS_BACKEND_URL = "http://127.0.0.1:8765"
python -c "import asyncio; from agent.mcp_server import server; print(asyncio.run(server.list_tools()))"
```

以 stdio 模式直接启动 MCP Server（由客户端拉起，一般无需手工执行）：

```powershell
python -m agent.mcp_server
```

## 四、接入 AI 客户端（stdio）

以下配置均通过 stdio 拉起本机 Python 进程运行 `agent.mcp_server`。请将 `command` 替换为实际安装了 `mcp` 依赖的 Python 解释器（例如 conda 环境 `privacy-shield` 中的 `python` 可执行文件），并将 `PYTHONPATH` 指向本项目根目录。

### 1. Claude Desktop

编辑 Claude Desktop 配置文件（Windows 位于 `%APPDATA%\Claude\claude_desktop_config.json`，macOS 位于 `~/Library/Application Support/Claude/claude_desktop_config.json`），加入：

```json
{
  "mcpServers": {
    "privacy-shield-studio": {
      "command": "python",
      "args": ["-m", "agent.mcp_server"],
      "env": {
        "PYTHONPATH": "/abs/path/to/PrivacyShield-Studio",
        "PSS_BACKEND_URL": "http://127.0.0.1:8765",
        "LLM_BASE_URL": "http://127.0.0.1:8080/v1",
        "LLM_API_KEY": "local-no-key-needed",
        "LLM_MODEL": "qwen4"
      }
    }
  }
}
```

保存后重启 Claude Desktop，在工具/连接器列表中确认出现 `privacy-shield-studio` 的 4 个工具。

### 2. Antigravity

在 Antigravity 的 MCP Server 配置（`mcp.json` / 设置中的 MCP Servers 项）中新增一个 stdio server：

```json
{
  "mcpServers": {
    "privacy-shield-studio": {
      "command": "python",
      "args": ["-m", "agent.mcp_server"],
      "env": {
        "PYTHONPATH": "/abs/path/to/PrivacyShield-Studio",
        "PSS_BACKEND_URL": "http://127.0.0.1:8765",
        "LLM_BASE_URL": "http://127.0.0.1:8080/v1",
        "LLM_API_KEY": "local-no-key-needed",
        "LLM_MODEL": "qwen4"
      }
    }
  }
}
```

若使用 conda 环境，可将 `command` 设置为该环境的 `python` 绝对路径，或改为 `conda` 并设置 `args` 为 `["run", "-n", "privacy-shield", "python", "-m", "agent.mcp_server"]`。

### 3. DSH

在 DSH 的 MCP 配置文件（或命令面板中的「添加 MCP Server」）中登记同样的 stdio 服务：

```json
{
  "mcpServers": {
    "privacy-shield-studio": {
      "transport": "stdio",
      "command": "python",
      "args": ["-m", "agent.mcp_server"],
      "env": {
        "PYTHONPATH": "/abs/path/to/PrivacyShield-Studio",
        "PSS_BACKEND_URL": "http://127.0.0.1:8765"
      }
    }
  }
}
```

配置完成后，可在 DSH / Claude Desktop / Antigravity 对话中直接使用自然语言触发，例如：

- 「列出当前工作台里的视频和白名单」
- 「保留白名单里的我，把 0:05 到 0:20 出现的路人用抗压缩频域扰动打码，再按 CRF 30 做一次微信压缩红蓝体检」
- 「先别执行，帮我对比看看应该选自适应模糊还是频域扰动，列出步骤计划」

## 五、离线运行与测试

大模型不可用时无需任何额外配置，规划器会自动切换为中文规则兜底解析。运行本模块单元测试：

```powershell
$env:PSS_MOCK_ENGINE = "1"
pytest tests/test_agent_planner.py -v
```
