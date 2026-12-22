# PrivacyShield Studio — Multi-Agent Development Rules (Orca ADE)

本项目专为 Orca 多 Agent 并行开发设计，旨在将毕业设计核心引擎 `../video-privacy-shield` 工程化升级为「自然语言驱动的视频隐私脱敏工作台 + 红蓝安全体检平台 + MCP 工具服务（一期），以及实时摄像头守护插件（二期）」。

## 1. 并行 Worktree 目录归属红线（避免 Git 合并冲突）

在 Orca 中同时派发多个 Worker 时，严格遵守以下文件所有权边界：

- `shared/`：**只读契约层**。定义全部 Pydantic 数据模型与 `API_ROUTES`。所有 Worker 必须 import `shared.contracts`，禁止私自重命名已有字段；确需扩展时须上报 Coordinator 统一变更。
- `backend/`：仅由 **worker-backend** 修改（含 `tests/test_backend_*.py`）。
- `agent/`：仅由 **worker-agent** 修改（含 `tests/test_agent_*.py`）。
- `frontend/`：仅由 **worker-frontend** 修改（含前端静态资源与构建配置）。
- `realtime/`：二期插件目录，由 **worker-realtime** 修改。

## 2. 复用毕设引擎的正确姿势

- 毕设核心算法仓位于环境变量 `VPS_CORE_ROOT`（默认 `../video-privacy-shield`），请通过 `sys.path` 注入或独立适配层 `backend/engine_adapter.py` 调用 `src.pipeline.VideoPrivacyPipeline` 与 `src.eval.metrics`。
- **绝不修改 `../video-privacy-shield` 内的源码**，保持原毕设实验目录洁净。
- 必须支持 `PSS_MOCK_ENGINE=1` 轻量模拟模式，保证在无 GPU 或 CI 环境下，`pytest` 全套集成测试与前端联调均可在数秒内跑通。

## 3. 代码与交付纪律

- 默认使用简体中文编写代码注释、文档与错误提示。
- 禁止硬编码 `E:\...` 或 `C:\Users\...` 本机绝对路径，全部使用相对路径或环境变量。
- 每个 Worker 在回报完成前，必须运行自身目录对应的 `pytest` / 语法校验并附带实测通过输出。
