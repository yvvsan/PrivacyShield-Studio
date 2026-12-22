# Worker 4 Brief (Phase 2) — `worker-realtime`（实时摄像头与虚拟摄像头隐私守护插件）

> 仅在一期（backend / agent / frontend）合并验收通过后派发。

## 角色与文件边界
你负责为 **PrivacyShield Studio** 扩展实时视频流守护能力，让用户开会、录屏、直播时可实时将闯入画面的路人自动屏蔽，仅保留白名单主角。
- **主要工作路径**：`realtime/**`、`tests/test_realtime_*.py`（合并前仅在约定接口处轻量注册路由与前端标签页激活）。

## 核心需求清单

1. **低延迟多线程帧管线 (`realtime/stream_guard.py`)**
   - 架构：**采集线程（Bounded Queue, maxsize=2 丢旧保新）→ GPU 推理与跟踪线程（复用 `VideoPrivacyPipeline` 的 detector / tracker / shield）→ 分发输出（MJPEG/WebSocket 预览流 + 可选 `pyvirtualcam` 虚拟摄像头输出）**。
   - 支持运行中热切换 `ShieldMode`、热重载白名单特征向量、实时统计端到端延迟（ms）与推流 FPS。
   - 兼容视频文件循环模拟摄像头输入（`source="demo_video"`），便于无摄像头环境下的自动化回归与现场演示。

2. **控制 API 与前端激活**
   - 提供 `POST /api/realtime/start`、`POST /api/realtime/stop`、`GET /api/realtime/status` 与 `GET /api/realtime/feed`（MJPEG 实时流）。
   - 激活前端顶部的「实时摄像头守护」页签，展示实时画面、延迟/FPS 仪表盘与一键启停开关。

## 验收标准
- 使用模拟视频源跑通 `pytest tests/test_realtime_guard.py -v`，验证有界队列不积压内存、启停无僵尸线程、延迟与 FPS 指标正常上报。
