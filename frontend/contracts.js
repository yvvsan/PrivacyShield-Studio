export const API_ROUTES = Object.freeze({
  health: '/api/health',
  upload_video: '/api/videos/upload',
  list_videos: '/api/videos',
  create_whitelist: '/api/whitelists',
  list_whitelists: '/api/whitelists',
  create_job: '/api/jobs',
  list_jobs: '/api/jobs',
  get_job: '/api/jobs/{job_id}',
  ws_job_progress: '/ws/jobs/{job_id}',
  run_audit: '/api/audits',
  get_audit: '/api/audits/{audit_id}',
  agent_run: '/api/agent/run',
  realtime_start: '/api/realtime/start',
  realtime_stop: '/api/realtime/stop',
  realtime_config: '/api/realtime/config',
  realtime_status: '/api/realtime/status',
  realtime_feed: '/api/realtime/feed',
});

export const SHIELD_MODES = Object.freeze([
  {
    value: 'proposed_adaptive_blur',
    label: '自适应动态模糊（Proposed）',
    hint: '按目标运动与 tracked 置信度逐帧调整模糊强度，在主客体解耦基础上兼顾画质与隐私。',
  },
  {
    value: 'proposed_freq_scramble',
    label: '抗压缩频域扰动（Proposed）',
    hint: '对局部 DCT 高频系数定向扰动，抵御社交平台 H.264 二次压缩后的残余重识别。',
  },
  {
    value: 'baseline_frame_fixed',
    label: '帧级固定模糊（Baseline）',
    hint: '对检出人脸统一施加固定 sigma 高斯模糊，作为基础对照方案。',
  },
  {
    value: 'baseline_all_mask',
    label: '全画面遮蔽（Baseline）',
    hint: '整帧强遮蔽，隐私保护最强但可用画质损失最大，用于安全上界对照。',
  },
]);

export const JOB_STATUS_LABELS = Object.freeze({
  queued: '排队中',
  running: '处理中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
});

export const RISK_LEVEL_LABELS = Object.freeze({
  pass: '安全通过',
  warn: '存在风险',
  high_risk: '高风险',
});

export const STAGE_LABELS = Object.freeze({
  queued: '排队等待',
  loading: '加载视频与模型',
  shielding: '逐帧脱敏推理',
  transcoding: '视频转码封装',
  auditing: '红蓝安全体检',
  done: '处理完成',
  error: '处理异常',
});

export const DEFAULT_AGENT_CHIPS = Object.freeze([
  '仅保留白名单里的我，对路人使用抗压缩频域打码，并做一次 CRF 28 微信压缩红蓝体检',
  '先别执行，帮我对比自适应模糊与频域扰动，列出步骤计划',
  '全员打码并开启调试框，导出后自动进行隐私体检',
]);

export function route(name, params = {}) {
  const template = API_ROUTES[name];
  if (!template) {
    throw new Error(`未知 API 路由: ${name}`);
  }
  return template.replace(/\{(\w+)\}/g, (_, key) => {
    const value = params[key];
    if (value === undefined || value === null || value === '') {
      throw new Error(`路由 ${name} 缺少参数: ${key}`);
    }
    return encodeURIComponent(String(value));
  });
}

export function wsUrl(name, params = {}) {
  const path = route(name, params);
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path}`;
}

export function mediaUrl(path) {
  if (!path) return '';
  if (/^https?:\/\//i.test(path) || path.startsWith('blob:') || path.startsWith('data:')) {
    return path;
  }
  const normalized = String(path).replace(/\\/g, '/').replace(/^\/+/, '');
  const storageMatch = normalized.match(/(?:^|\/)(uploads|outputs|audits|whitelists)\/(.+)$/);
  if (storageMatch) {
    return `/media/${storageMatch[1]}/${storageMatch[2]}`;
  }
  if (String(path).startsWith('/')) return `/${normalized}`;
  return `/media/${normalized}`;
}
