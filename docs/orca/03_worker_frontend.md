# Worker 3 Brief — `worker-frontend`（双画面时间轴 Web 工作台与审计看板）

## 角色与文件边界
你负责 **PrivacyShield Studio** 的前端交互界面，打造一款干净、克制、高密度的桌面级本地 Web 工作台（拒绝廉价霓虹暗黑 AI 模板风，采用类似 Google Workspace / Studio 的清爽浅色专业工具风格）。
- **允许创建/修改的路径**：`frontend/**`
- **禁止修改的路径**：`shared/**`、`backend/**`、`agent/**`、`realtime/**`
- 严格对齐 `shared/contracts.py` 中的 `API_ROUTES` 与全部 JSON 字段名。

## 技术选型要求
- 推荐使用 **零构建依赖的原生现代 ES Modules + HTML5 + CSS3**（`frontend/index.html`、`frontend/styles.css`、`frontend/app.js` 等），让 FastAPI 可直接静态托管，打开即用、无需额外 Node 打包步骤，也方便毕业答辩现场一键启动。

## 核心界面与功能模块

1. **三栏高密度工作台布局**
   - **左栏（资源与白名单管理）**：
     - 视频拖拽上传区 + 已上传视频列表（显示分辨率、帧率、时长，点击切换当前视频）；
     - 主角白名单管理区（输入姓名、上传 1~3 张正脸参考照，支持选中启用/关闭白名单）。
   - **中栏（双画面同步预览 + 交互时间轴 + 人工补码）**：
     - 原视频与脱敏后视频**双屏并排对比**（或滑块对比切换），共享同一个播放/暂停控制条与时间进度同步；
     - 在原画面上支持**鼠标框选区域**并指定帧区间，生成 `ManualMaskOverride`（强制补码 `force_mask` 或解除遮挡 `force_unmask`）列表并可视化标记在时间轴上；
     - 底部集成 **自然语言 Agent 指令栏**（如快捷示例芯片：“仅保留主角并对路人抗压缩频域打码 + 微信压缩体检”），支持「生成计划预览（`execute=false`）」与「一键执行（`execute=true`）」，以步骤卡片展示 `AgentActionStep`。
   - **右栏（算法参数、实时任务监控与红蓝安全体检看板）**：
     - 算法模式切换器（4 种 `ShieldMode` 中文标签 + 简洁原理提示）、起止时间、调试框开关、自动红蓝体检与 CRF 滑块；
     - 通过 WebSocket `/ws/jobs/{job_id}` 展示实时阶段、进度条、当前 FPS 与日志流；
     - **红蓝安全体检结果卡片**：醒目展示安全评级徽章（`PASS / WARN / HIGH_RISK`）、直接重识别攻击率、二次压缩（CRF）残余重识别率、PSNR/SSIM 指标卡，以及可点击放大的**风险帧时间戳截图画廊**（来自 `risk_frames`）。
     - 预留一个灰显带「Phase 2」徽章的「实时摄像头守护」顶部导航标签，平滑衔接二期插件。

2. **离线预览降级体验**
   - 当 `/api/health` 返回正常时完全走真实接口；页面加载自动拉取 `/api/videos`、`/api/whitelists`、`/api/jobs` 恢复上次工作现场，所有错误给出清晰中文 Toast 提示而非静默失败。

## 验收标准
- 检查全部前端脚本无语法错误，HTML/CSS 响应式良好（在 1440×900 与 1920×1080 桌面窗口下无溢出、无双滚动条冲突）。
- 逐项核对 `frontend/app.js` 中使用的所有接口路径与字段名与 `shared/contracts.py` 100% 一致。
