# PrivacyShield Studio — Orca 多 Agent 编排实战指南

本目录存放用于 **Orca（stablyai/orca）** 多 worktree 并行开发的标准施工单。由于仓库 `main` 分支已经冻结 `shared/contracts.py` 与目录边界，你可以直接在 Orca 中同时派发 3 个 Worker 并行开发一期全部功能，合并时几乎零冲突。

## 推荐启动姿势（一期三路并行）

1. 在 Orca 中打开仓库目录：`E:\AI\WorkSpace\Antigravity\PrivacyShield-Studio`
2. 基于 `main` 分支同时创建 3 个隔离 worktree，并分别喂入对应施工单：
   - **Worktree 1 (`feat/backend`)** ← 贴入 `docs/orca/01_worker_backend.md`
   - **Worktree 2 (`feat/agent`)** ← 贴入 `docs/orca/02_worker_agent.md`
   - **Worktree 3 (`feat/frontend`)** ← 贴入 `docs/orca/03_worker_frontend.md`
3. 三个 Worker 各自完成本目录单测后，按以下顺序合并回 `main`：
   1. 先合并 `feat/backend`（提供 `/api/*` 与 `/ws/*` 服务基座，同时自动托管 `frontend/` 静态文件）
   2. 再合并 `feat/agent`（挂载 `/api/agent/run` 路由与独立 `agent/mcp_server.py`）
   3. 最后合并 `feat/frontend`（落入 `frontend/` 静态页面与脚本）
4. 联调验证：
   ```powershell
   # 先用轻量模拟模式秒级验通全链路 UI + Agent + 红蓝体检
   $env:PSS_MOCK_ENGINE = "1"
   uvicorn backend.main:app --host 127.0.0.1 --port 8765 --reload

   # 再切回真实 4070 ONNX 毕设引擎实跑
   $env:PSS_MOCK_ENGINE = "0"
   uvicorn backend.main:app --host 127.0.0.1 --port 8765
   ```

## 二期增量扩展（实时摄像头守护）

一期合并验收通过后，从最新 `main` 再开 1 个 worktree：
- **Worktree 4 (`feat/realtime`)** ← 贴入 `docs/orca/04_worker_realtime_phase2.md`
