# Worker 1 Brief — `worker-backend`（异步推理后端 + 毕设引擎桥接 + 红蓝安全体检）

## 角色与文件边界
你负责 **PrivacyShield Studio** 的后端服务、毕设算法引擎桥接与红蓝隐私安全体检引擎。
- **允许创建/修改的路径**：`backend/**`、`tests/test_backend_*.py`
- **禁止修改的路径**：`shared/**`、`agent/**`、`frontend/**`、`realtime/**`、`../video-privacy-shield/**`
- 所有请求/响应模型与路由路径必须直接导入自 `shared.contracts`（含 `API_ROUTES`）。

## 核心需求清单

1. **毕设引擎安全桥接 (`backend/engine_adapter.py`)**
   - 通过环境变量 `VPS_CORE_ROOT`（默认 `../video-privacy-shield`）动态将毕设核心仓库加入 `sys.path`，导入 `src.pipeline.VideoPrivacyPipeline` 与 `src.pipeline.load_config`。
   - 保持对原仓库只读，不修改其内部任何源码；处理时支持：
     - 4 种 `ShieldMode`（`proposed_adaptive_blur` / `proposed_freq_scramble` / `baseline_frame_fixed` / `baseline_all_mask`）；
     - 白名单图片列表注册（`register_whitelist_images`）；
     - 区间截取（`start_sec` / `end_sec`）与 `manual_overrides`（前端时间轴人工补码 `force_mask` 与解除遮挡 `force_unmask`，在输出帧上按归一化 bbox 执行高斯/频域覆写或原帧回贴）；
     - 进度回调 `progress_cb(processed, total, fps, stage, message)`。
   - **必须实现 Mock 降级模式**：当 `PSS_MOCK_ENGINE=1`（或未检测到 GPU/权重）时，使用纯 OpenCV 对输入视频中心区域模拟高斯模糊并按帧推送进度，确保无 GPU 环境下 3 秒内完整跑通所有 API 与单测。

2. **红蓝隐私安全体检引擎 (`backend/auditor.py`)**
   - 复用 `../video-privacy-shield/src/eval/metrics.py` 的 `compute_psnr`、`compute_ssim`（在 Mock 模式下也直接用 OpenCV/NumPy 计算真实 PSNR/SSIM）。
   - 对脱敏前后视频按 `sample_stride` 抽帧，执行两项实测：
     1. **直接画质与重识别评估**：计算平均 PSNR / SSIM；真实引擎模式下加载 `buffalo_l`（ArcFace）对原片与脱敏片抽检人脸计算残余重识别率，Mock 模式下给出确定性可测结果。
     2. **社交平台二次压缩攻防模拟**：调用 `imageio_ffmpeg` 对脱敏视频以 `simulate_reencode_crf`（默认 28）执行 H.264 二次转码，再复测残余重识别率与 PSNR。
   - 对疑似泄露或高风险帧保存对照截图至 `storage/audits/{audit_id}/`，填入 `AuditRiskFrame.snapshot_url`，并生成结构化中文 `summary_markdown` 与 `RiskLevel`（`reid <= 0.05` 为 `pass`，`<= 0.15` 为 `warn`，其余 `high_risk`）。

3. **FastAPI 服务、SQLite 持久化与异步任务队列 (`backend/main.py`, `backend/store.py`, `backend/worker.py`)**
   - 严格实现 `shared.contracts.API_ROUTES` 中的全部端点：
     - `GET /api/health`（返回引擎模式 real/mock、CUDA 可用性、毕设目录检测状态）
     - `POST /api/videos/upload` 与 `GET /api/videos`（用 OpenCV 读取分辨率/fps/总帧数/时长并落盘 `storage/uploads/`）
     - `POST /api/whitelists`（支持多图上传）与 `GET /api/whitelists`
     - `POST /api/jobs`（提交异步任务，若 `auto_audit=True` 则脱敏完成后自动触发红蓝体检）、`GET /api/jobs`、`GET /api/jobs/{job_id}`
     - `WS /ws/jobs/{job_id}`（实时广播 `JobProgressEvent` JSON）
     - `POST /api/audits`、`GET /api/audits/{audit_id}`
     - 静态文件挂载：`/media/uploads`、`/media/outputs`、`/media/audits`、`/media/whitelists`，并在 `frontend/index.html` 存在时将 `/` 托管至 `frontend/`；若 `agent.router` 存在则自动 `include_router` 挂载 `/api/agent/run`，不存在时提供友好 501 占位不报错。
   - 允许 CORS（开发期放行本地端口），使用 `asyncio` 队列串行调度 GPU 推理任务，防止 12GB 显存并发 OOM。

## 验收标准
完成实现后，运行以下命令并确认全部通过：
```powershell
$env:PSS_MOCK_ENGINE = "1"
pytest tests/test_backend_api.py -v
```
测试须覆盖：视频上传（程序生成 20 帧临时 mp4）、白名单创建、提交脱敏任务并等待完成、红蓝体检报告校验、WebSocket 进度流接收、以及时间轴 `manual_overrides` 生效验证。
