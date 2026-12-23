# PrivacyShield Studio

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#快速开始)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20%2B%20WS-009688?logo=fastapi&logoColor=white)](#系统架构)
[![MCP Server](https://img.shields.io/badge/MCP-4%20Tools-1F2937)](#mcp-server-接入)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **自然语言驱动的视频隐私选择性脱敏工作台、红蓝安全体检引擎与标准 MCP 工具服务。**

PrivacyShield Studio 面向真实短视频创作、Vlog 拍摄与隐私合规交付场景，将底层视频人脸隐私保护推理引擎（`YOLO11n-PrivacyFace` + 双线索主客体解耦 + 前瞻补漏 + 抗压缩局部 DCT 频域扰动）封装为完整的前后端协同工作台：支持**一句话自然语言编排**、**双画面同步时间轴对比与人工补码**、**模拟社交平台 H.264 二次压缩（CRF）的红蓝隐私安全体检**，以及可供外部 AI 客户端直接调用的 **Model Context Protocol (MCP) Server**。

---

## 实机效果展示

### 1. 三栏视频脱敏工作台与自然语言 Agent 规划
左栏管理视频素材与主角白名单，中栏提供原片/脱敏并排同步对比、逐帧时间轴与自然语言指令编排（自动解析意图并生成结构化步骤计划），右栏实时监控异步 GPU 队列与推理参数。

![PrivacyShield Studio 三栏工作台与自然语言 Agent 规划](assets/studio_workspace_split.png)

### 2. 50% 滑块叠加实时对比与红蓝安全体检看板
一键切换「滑块叠加」逐像素对比脱敏前后画质保真度；右栏内置红蓝安全体检看板，自动汇报直接重识别攻击率、CRF 28 二次压缩残余重识别率、PSNR / SSIM 与疑似泄露帧数。

![滑块叠加对比与红蓝安全体检看板](assets/studio_slider_audit.png)

### 3. 实时摄像头与虚拟摄像头隐私守护（Phase 2）
切入顶栏「实时摄像头守护」即可启动低延迟多线程帧管线（`maxsize=2` 有界队列丢旧保新），支持本机摄像头、演示视频循环、RTSP 网络流与可选 `pyvirtualcam` 虚拟摄像头输出，运行中支持无中断热切换脱敏算法模式与白名单特征，底部实时监测端到端延迟、推流 FPS、队列丢帧与拦截目标数。

![实时摄像头与虚拟摄像头隐私守护](assets/studio_realtime_guard.png)

### 4. 红蓝安全体检实测捕获的风险帧三联对照图
在对整段 1719 帧演示视频进行抽帧复测时，红蓝体检引擎自动捕获大角度低头导致的局部微泄露帧（`frame #690`），并生成 **原图 / 脱敏后 / CRF 28 二次压缩后** 三联对照证据图，便于用户在时间轴精准定位并执行框选人工补码。

![红蓝体检捕获的风险帧三联对照图](assets/audit_risk_frame_sample.jpg)

---

## 核心特性

- **双模式引擎无缝适配（`backend/engine_adapter.py`）**
  支持对接外部真实毕设 ONNX / CUDA 推理引擎（通过 `VPS_CORE_ROOT` 指定路径，零耦合只读复用），同时内置无 GPU 依赖的确定性 Mock 降级引擎（`PSS_MOCK_ENGINE=1`），开箱即可在任意机器完成全链路体验与自动化测试。
- **异步 GPU 串行调度与断点自愈（`backend/worker.py`）**
  基于单一 `asyncio` 消费者与全局 `GPU_INFERENCE_LOCK` 互斥锁协调离线任务与实时流共享 12GB 显存，避免并发 OOM；支持 1MB 分块流式上传、WebSocket (`/ws/jobs/{job_id}`) 实时进度推送、SQLite WAL 持久化、重启僵尸任务回收及 FFmpeg 单次 H.264 封装保留原视频音轨。
- **内置红蓝隐私安全体检引擎（`backend/auditor.py`）**
  自动按 `start_sec` 帧级对齐抽帧评估 PSNR / SSIM 画质保真度，调用独立 ArcFace (`insightface / buffalo_l`) 结合多脸白名单双向剔除执行重识别攻击测试，并内置 `ffmpeg` H.264 二次压缩（可配 CRF 18–40，默认 CRF 28 模拟微信/抖音传输压缩）复测残余泄露风险，自动截取风险帧三联对照图并生成中文 Markdown 报告。
- **自然语言编排 Agent 与标准 MCP Server（`agent/`）**
  支持对接本地或云端 OpenAI 兼容大模型（默认兼容本地 Qwen4 / DeepSeek 且强制直连防代理劫持），不可达时自动降级为含肯定/否定语义的确定性中文规则解析器，经进程内 `ASGITransport` 零端口硬编码调用后端接口；内置标准 stdio MCP Server，对外暴露 4 个工具供外部 Agent 编排调用。
- **零构建依赖浅色桌面工作台（`frontend/`）**
  原生 ES Modules + HTML5 Canvas / Video 实现，无需 `npm build` 即可由 FastAPI 直接托管；支持并排/滑块双视图同步播放、逐帧步进、画面拖拽框选人工补码（`force_mask` / `force_unmask`）、红蓝审计报告可视化与实时摄像头守护控制台。
- **低延迟实时摄像头与虚拟摄像头守护（`realtime/`）**
  基于采集线程（`maxsize=2` 丢旧保新有界队列）与独立 GPU 推理线程解耦架构，提供 MJPEG 实时预览流（`/api/realtime/feed`）与可选 `pyvirtualcam` 虚拟摄像头推流（无虚拟驱动时自动优雅降级）；支持运行中热切换 `ShieldMode`、热重载主角白名单及 `demo_video` 循环模拟源，并在服务退出时自动回收摄像头与后台线程。

---

## 实测数据（RTX 4070 真实引擎）

以下指标均在本地 `NVIDIA GeForce RTX 4070 (12GB)` + 真实 ONNX 引擎环境下，使用测试视频 `female_and_male.mp4`（768×432, 12 FPS, 1719 帧）与 `proposed_freq_scramble`（抗压缩频域扰动）模式实测所得：

| 测试区间 | 处理帧数 | 端到端耗时 | 平均 PSNR | 平均 SSIM | 直接重识别攻击率 | CRF 28 二次压缩后重识别率 | 疑似泄露帧 | 体检结论 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0:00 ~ 0:05` | 60 帧 | 6.6 s | 32.68 dB | 0.9666 | 0.00% | 0.00% | 0 / 6 | PASS |
| `0:00 ~ 0:10` | 120 帧 | 12.6 s | 32.49 dB | 0.9647 | 0.00% | 0.00% | 0 / 12 | PASS |
| `0:00 ~ 0:20` | 240 帧 | 20.9 s | 32.46 dB | 0.9650 | 0.00% | 0.00% | 0 / 24 | PASS |
| 整片 `0:00 ~ 2:23` | 1719 帧 | 135.2 s (12.7 FPS) | 34.97 dB | 0.9699 | 1.74% | 1.74% | 3 / 172 | PASS |

- **实时摄像头守护（Phase 2）与推理提速实测**：在同机 `RTX 4070 (12GB)` 真实 ONNX-CUDA 引擎上，经零前瞻直出（`lookahead_window=0`）、无白名单跳过特征重计算与批量躯干外观提取优化后：
  - **离线热态整片推理**（无白名单）：稳态吞吐达 **29.59 FPS**（完整音轨直通封装）。
  - **30fps 实时流守护（无白名单）**：以 `MOT17-09`（960×540, 30 FPS）模拟实时流，`proposed_freq_scramble` 模式下稳态推流 **21.38 FPS**、端到端采集至编码延迟 **36.65 ms**；在 12 FPS 原速演示源（`female_and_male.mp4`）下受源帧率封顶稳态 **10.6–10.74 FPS**。
  - **密集人群带白名单实时流**（MOT17 单帧 15–20 人）：批量 MobileNetV3 外观提取将稳态速度由 `7.36 FPS` 提升至 **12.36 FPS（+68%）**，端到端延迟由 `212 ms` 降至 **150 ms**，运行中热切换算法模式与白名单无断流。
- 自动化单元测试覆盖后端 REST API、WebSocket 进度推送、时间段 `start_sec` 帧级对齐与音轨保留、人工补码像素级核验、多脸白名单双向剔除审计、僵尸任务回收、Agent 否定语义降级、MCP 参数契约以及 Phase 2 零前瞻实时帧管线全链路共 **31 项用例全部通过**。

---

## 系统架构

```text
PrivacyShield-Studio/
├── shared/
│   └── contracts.py          # 跨模块统一 Pydantic 数据契约与 API_ROUTES 路由表
├── backend/
│   ├── main.py               # FastAPI 入口、静态媒体挂载、前端托管与 Agent 路由集成
│   ├── worker.py             # 单队列异步串行推理调度、WebSocket 推送与僵尸任务回收
│   ├── engine_adapter.py     # 外部真实毕设 ONNX 引擎桥接 / 离线 Mock 引擎与人工覆写
│   ├── auditor.py            # 红蓝隐私安全体检（PSNR/SSIM + ArcFace + H.264 CRF 复测）
│   ├── store.py              # SQLite WAL 持久化层
│   └── paths.py              # 基于环境变量的运行时存储路径解析
├── agent/
│   ├── planner.py            # OpenAI 兼容 LLM 意图规划 + 确定性中文规则降级解析器
│   ├── executor.py           # 基于后端 REST API 的自动化编排执行器
│   ├── router.py             # /api/agent/run FastAPI 路由
│   └── mcp_server.py         # 标准 stdio MCP Server（4 个可组合隐私治理工具）
├── frontend/
│   ├── index.html            # 零构建依赖三栏专业浅色工作台
│   ├── viewer.js             # 双画面同步播放、滑块叠加对比与 Canvas 人工补码框选
│   ├── app.js                # 资产/白名单/任务监控/红蓝体检看板/Agent 交互逻辑
│   ├── realtime.js           # 实时摄像头守护控制台、MJPEG 预览流与延迟/FPS 仪表盘
│   ├── api.js / contracts.js # 前端接口封装、路由常量与媒体路径映射
│   └── styles.css            # 高密度低干扰桌面端视觉样式
├── realtime/
│   ├── stream_guard.py       # 有界队列采集 + 实时推理/热切换 + 可选 pyvirtualcam 推流
│   ├── router.py             # /api/realtime/{start,stop,config,status,feed} 控制与 MJPEG 路由
│   └── schemas.py            # Phase 2 实时守护请求与状态监控模型
├── tests/                    # 31 项前后端、Agent 与实时守护自动化单元测试
└── docs/orca/                # 多 Agent 并行开发分路施工单与合流验收手册
```

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/yvvsan/PrivacyShield-Studio.git
cd PrivacyShield-Studio
pip install -r requirements.txt
```

### 2. 启动工作台

**方式 A：无 GPU 离线体验（Mock 模拟引擎，开箱即用）**

```bash
# Linux / macOS
PSS_MOCK_ENGINE=1 uvicorn backend.main:app --host 127.0.0.1 --port 8765

# Windows PowerShell
$env:PSS_MOCK_ENGINE="1"
uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

**方式 B：对接真实 ONNX / CUDA 核心引擎**

```bash
# Windows PowerShell
$env:PSS_MOCK_ENGINE="0"
$env:VPS_CORE_ROOT="/path/to/video-privacy-shield"
uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

启动后在浏览器访问 `http://127.0.0.1:8765`，即可进入完整工作台（接口文档见 `http://127.0.0.1:8765/docs`）。

### 3. 运行自动化测试

```bash
# Windows PowerShell
$env:PSS_MOCK_ENGINE="1"
pytest -v
```

---

## MCP Server 接入

`agent/mcp_server.py` 提供标准 stdio MCP 服务，在后端服务运行后可直接挂载到支持 MCP 的 AI 客户端（如 Claude Desktop、Cursor、Antigravity 等）：

```json
{
  "mcpServers": {
    "privacy-shield-studio": {
      "command": "python",
      "args": ["-m", "agent.mcp_server"],
      "cwd": "/path/to/PrivacyShield-Studio",
      "env": {
        "PSS_BACKEND_URL": "http://127.0.0.1:8765"
      }
    }
  }
}
```

已注册工具列表：
- `list_media_and_whitelists`：查询工作台已上传视频与主角白名单列表
- `plan_privacy_workflow`：将中文自然语言解析为结构化脱敏与红蓝体检计划（Dry-Run）
- `run_video_privacy_shield`：提交视频脱敏任务并可选联动执行红蓝安全体检
- `run_privacy_redteam_audit`：对指定脱敏任务发起带 H.264 CRF 二次压缩模拟的红蓝隐私复测

更多细节可参阅 [`agent/README.md`](agent/README.md)。

---

## 多 Agent 并行工程实践

本项目采用 **Contract-First + Git Worktree 多 Agent 并行协作** 模式开发：先冻结 [`shared/contracts.py`](shared/contracts.py) 与目录所有权规范（[`AGENTS.md`](AGENTS.md)），随后通过 Orca 基于 `main` 并行派生 `feat/backend`、`feat/agent`、`feat/frontend` 三条独立 worktree 分路实现、交叉审查 Diff 并按 [`docs/orca/ORCA_PLAYBOOK.md`](docs/orca/ORCA_PLAYBOOK.md) 顺序合流验收；二期实时摄像头守护模块已按 [`docs/orca/04_worker_realtime_phase2.md`](docs/orca/04_worker_realtime_phase2.md) 落地并完成 GPU 真机闭环验证。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
