# PrivacyShield Studio

自然语言驱动的视频隐私选择性脱敏工作台、红蓝安全体检引擎与 MCP 工具服务。

本项目在底层复用自研高精度视频隐私保护算法（`YOLO11n-PrivacyFace` + 双线索主客体解耦 + 前瞻补漏 + 抗压缩局部 DCT 频域扰动，RTX 4070 1080p 48.3 FPS），在上层构建面向真实内容创作与隐私合规场景的完整工程系统：

- **异步推理与任务调度后端 (`backend/`)**：FastAPI + 后台 Worker 队列 + WebSocket 实时帧级进度推送 + SQLite 任务持久化 + 时间轴人工补码覆盖。
- **内置红蓝隐私安全体检 (`backend/auditor.py`)**：一键模拟社交平台 H.264 二次压缩（可配 CRF），结合 PSNR / SSIM 与独立 ArcFace 重识别抽检，输出带风险帧时间戳截图的安全体检报告。
- **自然语言编排 Agent 与 MCP Server (`agent/`)**：支持通过一句自然语言规划并执行「加载白名单 → 区间精准脱敏 → 红蓝安全复检」，并暴露标准 MCP 工具供外部 AI 客户端调用（兼容本地 Qwen4 / DeepSeek / OpenAI 接口）。
- **专业本地 Web 工作台 (`frontend/`)**：视频与白名单拖拽管理、自然语言指令栏、原片/脱敏双画面同步时间轴对比与人工补码、可视化红蓝安全体检看板。
- **二期实时流守护插件 (`realtime/`)**：复用同一 ONNX 引擎与白名单，支持本机摄像头 / RTMP 实时路人遮蔽与虚拟摄像头输出。

## Orca 多 Agent 并行开发指引

项目已完成共享契约（`shared/contracts.py`）与目录边界冻结，可直接在 Orca 中基于 `main` 分支派生并行 worktree 开发，详细分路施工单见 [`docs/orca/ORCA_PLAYBOOK.md`](docs/orca/ORCA_PLAYBOOK.md)：

- [`docs/orca/01_worker_backend.md`](docs/orca/01_worker_backend.md) — 后端异步服务、毕设引擎桥接与红蓝安全体检
- [`docs/orca/02_worker_agent.md`](docs/orca/02_worker_agent.md) — 自然语言任务规划 Agent 与 MCP Server
- [`docs/orca/03_worker_frontend.md`](docs/orca/03_worker_frontend.md) — 双画面时间轴工作台与审计可视化前端
- [`docs/orca/04_worker_realtime_phase2.md`](docs/orca/04_worker_realtime_phase2.md) — 二期实时摄像头与虚拟摄像头守护插件
