import { API_ROUTES, SHIELD_MODES, JOB_STATUS_LABELS, RISK_LEVEL_LABELS, STAGE_LABELS, DEFAULT_AGENT_CHIPS, route, wsUrl, mediaUrl } from './contracts.js?v=3';
import { api, formatNumber, formatPercent, formatTime, escapeHtml, renderMarkdown, cloneOverride } from './api.js?v=3';
import { state } from './state.js?v=3';
import { DualViewer } from './viewer.js?v=3';
import { initRealtime, onRealtimeTabEnter, onRealtimeTabLeave, syncRealtimeOptions } from './realtime.js?v=3';

const $ = (id) => document.getElementById(id);
const viewer = new DualViewer();

let pendingPhotos = [];
let photoObjectUrls = [];

function toast(message, type = 'info', duration = 4600) {
  const el = document.createElement('div');
  el.className = `toast type-${type}`;
  el.innerHTML = `<span>${escapeHtml(message)}</span><button class="toast-close" type="button" aria-label="关闭">✕</button>`;
  el.querySelector('.toast-close').addEventListener('click', () => el.remove());
  $('toast-stack').appendChild(el);
  setTimeout(() => el.remove(), duration);
}

function safeRun(fn, fallbackMessage) {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (error) {
      toast(`${fallbackMessage}：${error.message}`, 'error', 6400);
    }
  };
}

function renderHealth(health) {
  const dot = $('engine-status').querySelector('.status-dot');
  const text = $('engine-status').querySelector('.status-text');
  if (!health) {
    dot.className = 'status-dot status-error';
    text.textContent = '引擎状态不可用';
    $('engine-meta').textContent = '';
    return;
  }
  const mode = String(health.engine_mode ?? health.mode ?? 'unknown');
  const isReal = mode.toLowerCase() === 'real';
  const cuda = health.cuda_available ?? health.cuda;
  dot.className = 'status-dot status-ok';
  text.textContent = isReal ? '引擎在线 · Real' : '引擎在线 · Mock 模拟';
  const cudaText = cuda === undefined ? '' : (cuda ? 'CUDA 可用' : 'CPU 模式');
  const coreDetected = health.core_repo_detected ?? health.core_dir_detected ?? health.core_root_detected;
  const coreText = coreDetected === true ? '毕设核心已就绪' : (coreDetected === false ? '毕设核心未检测' : '');
  $('engine-meta').textContent = [cudaText, coreText].filter(Boolean).join(' · ');
  $('engine-status').title = `engine_mode=${mode} · CUDA=${cuda ?? '未知'} · ${$('engine-meta').textContent}`;
}

async function loadHealth() {
  try {
    const health = await api.get(API_ROUTES.health);
    state.health = health;
    renderHealth(health);
  } catch (error) {
    renderHealth(null);
    toast(`引擎健康检查失败：${error.message}，界面仍可浏览已有预览`, 'error', 7000);
  }
}

async function loadVideos(silent = false) {
  try {
    const data = await api.get(API_ROUTES.list_videos);
    state.videos = Array.isArray(data) ? data : (Array.isArray(data?.videos) ? data.videos : []);
    renderVideos();
    if (!state.currentVideoId && state.videos.length) {
      selectVideo(state.videos[0].video_id, true);
    }
  } catch (error) {
    if (!silent) toast(`拉取视频列表失败：${error.message}`, 'error');
  }
}

function renderVideos() {
  const list = $('video-list');
  $('video-count').textContent = String(state.videos.length);
  if (!state.videos.length) {
    list.innerHTML = '<div class="empty-hint">尚未上传视频</div>';
    return;
  }
  list.innerHTML = state.videos.map((v) => {
    const selected = v.video_id === state.currentVideoId;
    const meta = `${v.width}×${v.height} · ${formatNumber(v.fps, 1)} FPS · ${formatTime(v.duration_sec)} · ${v.total_frames} 帧`;
    return `<div class="asset-item ${selected ? 'is-selected' : ''}" data-video-id="${escapeHtml(v.video_id)}" title="${escapeHtml(v.filename)}">
      <div class="asset-main"><span class="asset-name">${escapeHtml(v.filename)}</span>${selected ? '<span class="badge badge-blue">当前</span>' : ''}</div>
      <div class="asset-meta">${escapeHtml(meta)}</div>
    </div>`;
  }).join('');
  list.querySelectorAll('.asset-item').forEach((el) => {
    el.addEventListener('click', () => selectVideo(el.dataset.videoId, false));
  });
}

function selectVideo(videoId, initial) {
  const video = state.videos.find((v) => v.video_id === videoId);
  if (!video) return;
  state.currentVideoId = videoId;
  $('current-video-name').textContent = video.filename;
  renderVideos();
  viewer.loadOriginal(mediaUrl(video.file_path));
  viewer.loadShielded(null);
  viewer.setShieldedPlaceholder('当前视频尚无脱敏结果，提交任务后显示');
  if (!initial) toast(`已切换至「${video.filename}」`, 'success', 2400);
}

async function uploadVideos(files) {
  const list = Array.from(files || []);
  if (!list.length) return;
  for (const file of list) {
    const form = new FormData();
    form.append('file', file);
    try {
      const video = await api.postForm(API_ROUTES.upload_video, form, { timeout: 120000 });
      if (video && video.video_id) {
        state.videos = [video, ...state.videos.filter((v) => v.video_id !== video.video_id)];
        state.currentVideoId = video.video_id;
        $('current-video-name').textContent = video.filename;
        renderVideos();
        viewer.loadOriginal(mediaUrl(video.file_path));
        viewer.loadShielded(null);
        toast(`视频「${video.filename}」上传成功`, 'success');
      }
    } catch (error) {
      toast(`上传「${file.name}」失败：${error.message}`, 'error', 7000);
    }
  }
}

async function loadWhitelists() {
  try {
    const data = await api.get(API_ROUTES.list_whitelists);
    state.whitelists = Array.isArray(data) ? data : (Array.isArray(data?.whitelists) ? data.whitelists : []);
    if (state.selectedWhitelistId && !state.whitelists.some((w) => w.profile_id === state.selectedWhitelistId)) {
      state.selectedWhitelistId = null;
    }
    renderWhitelists();
  } catch (error) {
    toast(`拉取白名单失败：${error.message}`, 'error');
  }
}

function renderWhitelists() {
  const list = $('whitelist-list');
  $('whitelist-count').textContent = String(state.whitelists.length);
  if (!state.whitelists.length) {
    list.innerHTML = '<div class="empty-hint">尚无白名单档案</div>';
    return;
  }
  list.innerHTML = state.whitelists.map((w) => {
    const active = w.profile_id === state.selectedWhitelistId;
    return `<div class="whitelist-item ${active ? 'is-selected' : ''}" data-profile-id="${escapeHtml(w.profile_id)}">
      <div class="item-row">
        <span class="item-name">${escapeHtml(w.name)}</span>
        <span class="item-actions">
          <button class="btn btn-sm ${active ? 'btn-primary' : 'btn-secondary'}" type="button" data-action="toggle">${active ? '已启用' : '启用'}</button>
          <button class="btn btn-text btn-sm" type="button" data-action="disable" title="取消启用">清除</button>
        </span>
      </div>
      <div class="item-meta">${(w.image_paths || []).length} 张参考照${active ? ' · 将作为本任务保护主角' : ''}</div>
    </div>`;
  }).join('');
  list.querySelectorAll('.whitelist-item').forEach((el) => {
    const id = el.dataset.profileId;
    el.querySelector('[data-action="toggle"]').addEventListener('click', () => {
      state.selectedWhitelistId = state.selectedWhitelistId === id ? null : id;
      renderWhitelists();
      toast(state.selectedWhitelistId ? '已启用主角白名单' : '已取消白名单启用', 'success', 2200);
    });
    el.querySelector('[data-action="disable"]').addEventListener('click', () => {
      if (state.selectedWhitelistId === id) state.selectedWhitelistId = null;
      renderWhitelists();
    });
  });
}

function renderPhotoThumbs() {
  const holder = $('photo-thumbs');
  holder.innerHTML = pendingPhotos.map((file, index) => `
    <div class="photo-thumb">
      <img src="${photoObjectUrls[index]}" alt="${escapeHtml(file.name)}">
      <button type="button" data-index="${index}" title="移除">✕</button>
    </div>`).join('');
  $('photo-picker-label').textContent = pendingPhotos.length
    ? `已选 ${pendingPhotos.length}/3 张` : '点击选择参考照片';
  holder.querySelectorAll('button').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const index = Number(btn.dataset.index);
      URL.revokeObjectURL(photoObjectUrls[index]);
      photoObjectUrls.splice(index, 1);
      pendingPhotos.splice(index, 1);
      renderPhotoThumbs();
    });
  });
}

async function submitWhitelist(e) {
  e.preventDefault();
  const name = $('whitelist-name').value.trim();
  if (!name) { toast('请输入主角姓名', 'warn'); return; }
  if (!pendingPhotos.length || pendingPhotos.length > 3) {
    toast('请选择 1~3 张正脸参考照', 'warn'); return;
  }
  const form = new FormData();
  form.append('name', name);
  for (const file of pendingPhotos) form.append('images', file);
  $('whitelist-submit').disabled = true;
  try {
    const profile = await api.postForm(API_ROUTES.create_whitelist, form);
    if (profile && profile.profile_id) {
      state.whitelists = [profile, ...state.whitelists.filter((w) => w.profile_id !== profile.profile_id)];
      state.selectedWhitelistId = profile.profile_id;
      $('whitelist-name').value = '';
      pendingPhotos.forEach((_, i) => URL.revokeObjectURL(photoObjectUrls[i]));
      pendingPhotos = [];
      photoObjectUrls = [];
      $('whitelist-file-input').value = '';
      renderPhotoThumbs();
      renderWhitelists();
      toast(`白名单「${profile.name}」创建并启用`, 'success');
    }
  } catch (error) {
    toast(`创建白名单失败：${error.message}`, 'error', 7000);
  } finally {
    $('whitelist-submit').disabled = false;
  }
}

function currentFrameFromTime() {
  const fps = state.playback.fps || 25;
  return Math.round((viewer.originalVideo.currentTime || 0) * fps);
}

function showOverrideEditor(bbox) {
  state.pendingBbox = bbox;
  const start = currentFrameFromTime();
  const end = start + Math.max(1, Math.round((state.playback.fps || 25) * 2));
  $('override-start-frame').value = String(start);
  $('override-end-frame').value = String(end);
  $('override-note').value = '';
  $('override-editor').hidden = false;
  $('override-bbox-label').textContent = `框选归一化 bbox [${bbox.join(', ')}]`;
  $('clear-pending-bbox').hidden = false;
  $('timeline-hint').textContent = '设置起止帧与动作后加入补码列表';
}

function addOverride() {
  const bbox = state.pendingBbox;
  if (!bbox) { toast('请先在原画面拖拽框选区域', 'warn'); return; }
  const startFrame = Number($('override-start-frame').value);
  const endFrame = Number($('override-end-frame').value);
  if (!Number.isInteger(startFrame) || !Number.isInteger(endFrame) || startFrame < 0 || endFrame < 0) {
    toast('起止帧必须为非负整数', 'warn'); return;
  }
  const item = cloneOverride({
    start_frame: Math.min(startFrame, endFrame),
    end_frame: Math.max(startFrame, endFrame),
    bbox,
    action: $('override-action').value,
    note: $('override-note').value.trim(),
  });
  state.overrides.push(item);
  state.pendingBbox = null;
  viewer.clearPendingBbox();
  $('override-editor').hidden = true;
  $('clear-pending-bbox').hidden = true;
  $('timeline-hint').textContent = '已在时间轴标注补码区间';
  renderOverrides();
  toast('已添加人工补码覆盖项', 'success', 2400);
}

function renderOverrides() {
  const list = $('override-list');
  const markers = $('timeline-markers');
  if (!state.overrides.length) {
    list.innerHTML = '<div class="empty-hint compact">暂无人工补码覆盖项</div>';
    markers.innerHTML = '';
    return;
  }
  const total = state.playback.totalFrames || Math.max(1, state.playback.duration * (state.playback.fps || 25));
  list.innerHTML = state.overrides.map((ov, index) => {
    const actionLabel = ov.action === 'force_mask' ? '强制补码' : '解除遮挡';
    return `<div class="override-item" data-index="${index}">
      <div class="override-left">
        <span class="override-swatch ${escapeHtml(ov.action)}"></span>
        <div>
          <div class="asset-name">${actionLabel} · 帧 ${ov.start_frame}–${ov.end_frame}</div>
          <div class="item-meta">bbox [${ov.bbox.join(', ')}]${ov.note ? ` · ${escapeHtml(ov.note)}` : ''}</div>
        </div>
      </div>
      <button class="btn btn-text btn-sm" type="button" data-action="remove">删除</button>
    </div>`;
  }).join('');
  list.querySelectorAll('.override-item').forEach((el) => {
    el.querySelector('[data-action="remove"]').addEventListener('click', () => {
      state.overrides.splice(Number(el.dataset.index), 1);
      renderOverrides();
      viewer.renderBboxes();
    });
  });
  markers.innerHTML = state.overrides.map((ov) => {
    const left = total > 0 ? (ov.start_frame / total) * 100 : 0;
    const width = total > 0 ? Math.max(0.8, ((ov.end_frame - ov.start_frame + 1) / total) * 100) : 1;
    const tip = `${ov.action === 'force_mask' ? '强制补码' : '解除遮挡'} 帧 ${ov.start_frame}-${ov.end_frame}${ov.note ? ' · ' + ov.note : ''}`;
    return `<div class="timeline-marker ${escapeHtml(ov.action)}" style="left:${left}%;width:${Math.min(100 - left, width)}%" title="${escapeHtml(tip)}"></div>`;
  }).join('');
  viewer.renderBboxes();
}

function renderModeOptions() {
  $('shield-mode').innerHTML = SHIELD_MODES.map((m) => `<option value="${m.value}">${m.label}</option>`).join('');
  $('shield-mode').value = 'proposed_freq_scramble';
  updateModeHint();
}
function updateModeHint() {
  const mode = SHIELD_MODES.find((m) => m.value === $('shield-mode').value);
  $('mode-hint').textContent = mode ? mode.hint : '';
}

function buildJobRequest() {
  const startRaw = $('start-sec').value.trim();
  const endRaw = $('end-sec').value.trim();
  const request = {
    video_id: state.currentVideoId,
    mode: $('shield-mode').value,
    whitelist_profile_id: state.selectedWhitelistId || null,
    start_sec: startRaw === '' ? null : Number(startRaw),
    end_sec: endRaw === '' ? null : Number(endRaw),
    draw_debug: $('draw-debug').checked,
    auto_audit: $('auto-audit').checked,
    audit_crf: Number($('audit-crf').value),
    manual_overrides: state.overrides.map(cloneOverride),
  };
  if (!request.video_id) throw new Error('请先上传或选择一个视频');
  return request;
}

async function submitJob(e) {
  e.preventDefault();
  let payload;
  try { payload = buildJobRequest(); } catch (err) { toast(err.message, 'warn'); return; }
  $('submit-job-btn').disabled = true;
  try {
    const job = await api.post(API_ROUTES.create_job, payload);
    if (job?.job_id) {
      state.activeJobId = job.job_id;
      pushLog(`任务已提交：${job.job_id}（${payload.mode}）`);
      renderMonitor({ job_id: job.job_id, status: 'queued', stage: 'queued', progress: 0, message: '任务已进入队列' }, []);
      toast('脱敏任务已提交，正在实时追踪进度', 'success');
      watchJob(job.job_id);
      await loadJobs(true);
    }
  } catch (error) {
    toast(`提交脱敏任务失败：${error.message}`, 'error', 7000);
  } finally {
    $('submit-job-btn').disabled = false;
  }
}

function pushLog(message) {
  const stream = $('log-stream');
  const line = document.createElement('div');
  line.className = 'log-line';
  line.textContent = `[${new Date().toLocaleTimeString('zh-CN', { hour12: false })}] ${message}`;
  stream.appendChild(line);
  while (stream.children.length > 60) stream.firstChild.remove();
  stream.scrollTop = stream.scrollHeight;
}

function renderMonitor(event, logs = null) {
  if (!event) return;
  const status = String(event.status ?? 'queued');
  const stage = String(event.stage ?? 'queued');
  $('monitor-title').textContent = `${STAGE_LABELS[stage] ?? stage} · ${event.job_id ?? ''}`;
  const badge = $('monitor-status');
  badge.textContent = JOB_STATUS_LABELS[status] ?? status;
  badge.className = `status-pill ${status}`;
  $('monitor-progress').style.width = `${Math.min(100, Math.max(0, Number(event.progress) || 0))}%`;
  const progress = `${formatNumber(event.progress, 1)}%`;
  const frames = `${event.processed_frames ?? 0} / ${event.total_frames ?? 0} 帧`;
  const fps = `${formatNumber(event.current_fps, 1)} FPS`;
  $('monitor-meta').textContent = `${progress} · ${frames} · ${fps}${event.message ? ` · ${event.message}` : ''}`;
  if (logs !== null) {
    $('log-stream').innerHTML = '';
    for (const log of logs) pushLog(log);
  }
  if (event.message && logs === null) pushLog(`[${STAGE_LABELS[stage] ?? stage}] ${event.message}`);
}

function stopWatching() {
  if (state.ws) {
    try { state.ws.close(); } catch { /* 忽略 */ }
    state.ws = null;
  }
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function watchJob(jobId) {
  stopWatching();
  state.activeJobId = jobId;
  let settled = false;

  const finish = async (job) => {
    if (settled) return;
    settled = true;
    stopWatching();
    await loadJobs(true);
    if (job) {
      const outputUrl = job.output_video_url || null;
      if (outputUrl) {
        viewer.loadShielded(mediaUrl(outputUrl));
      }
      if (job.status === 'completed') {
        toast('脱敏任务已完成', 'success');
        if (job.audit_id) {
          state.activeAuditId = job.audit_id;
          await loadAudit(job.audit_id);
        } else {
          await loadJobs();
        }
      } else if (job.status === 'failed') {
        toast(`脱敏任务失败：${job.error || '未知错误'}`, 'error', 8000);
      }
    }
  };

  try {
    const ws = new WebSocket(wsUrl('ws_job_progress', { job_id: jobId }));
    state.ws = ws;
    ws.addEventListener('open', () => pushLog(`WebSocket 已连接：${jobId}`));
    ws.addEventListener('message', async (e) => {
      let event;
      try { event = JSON.parse(e.data); } catch { return; }
      if (event.job_id && event.job_id !== jobId) return;
      renderMonitor(event);
      if (event.status === 'completed' || event.status === 'failed' || event.status === 'cancelled') {
        await finish(await fetchJobSafe(jobId));
      }
    });
    ws.addEventListener('error', () => {
      if (!settled) {
        pushLog('WebSocket 不可用，自动切换为 HTTP 轮询');
        startPolling(jobId, finish);
      }
    });
    ws.addEventListener('close', () => {
      if (!settled) startPolling(jobId, finish);
    });
  } catch {
    startPolling(jobId, finish);
  }
}

async function fetchJobSafe(jobId) {
  try {
    return await api.get(route('get_job', { job_id: jobId }));
  } catch {
    return null;
  }
}

function startPolling(jobId, finish) {
  if (state.pollTimer) return;
  let failures = 0;
  state.pollTimer = setInterval(async () => {
    const job = await fetchJobSafe(jobId);
    if (!job) {
      failures += 1;
      if (failures >= 3) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        toast('任务进度查询连续失败，请手动刷新任务列表', 'error');
      }
      return;
    }
    failures = 0;
    renderMonitor({
      job_id: job.job_id,
      status: job.status,
      stage: job.status === 'completed' ? 'done' : (job.status === 'failed' ? 'error' : 'shielding'),
      progress: job.status === 'completed' ? 100 : 0,
      processed_frames: job.total_frames || 0,
      total_frames: job.total_frames || 0,
      current_fps: job.fps || 0,
      message: job.error || '',
    });
    if (['completed', 'failed', 'cancelled'].includes(job.status)) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      await finish(job);
    }
  }, 1200);
}

async function loadJobs(silent = false) {
  try {
    const data = await api.get(API_ROUTES.list_jobs);
    state.jobs = Array.isArray(data) ? data : (Array.isArray(data?.jobs) ? data.jobs : []);
    renderJobs();
    const active = state.jobs.find((j) => j.status === 'running' || j.status === 'queued');
    if (active && !state.ws && !state.pollTimer) {
      state.activeJobId = active.job_id;
      watchJob(active.job_id);
    }
  } catch (error) {
    if (!silent) toast(`拉取任务列表失败：${error.message}`, 'error');
  }
}

function renderJobs() {
  const list = $('job-list');
  $('job-count').textContent = String(state.jobs.length);
  if (!state.jobs.length) {
    list.innerHTML = '<div class="empty-hint">暂无任务记录</div>';
    return;
  }
  list.innerHTML = state.jobs.map((job) => {
    const status = String(job.status ?? 'queued');
    const badgeClass = status === 'completed' ? 'badge-green' : status === 'failed' ? 'badge-red' : 'badge-blue';
    const mode = SHIELD_MODES.find((m) => m.value === job.mode)?.label || job.mode;
    return `<div class="job-item" data-job-id="${escapeHtml(job.job_id)}">
      <div class="item-row">
        <span class="item-name" title="${escapeHtml(job.job_id)}">${escapeHtml(job.job_id)}</span>
        <span class="badge ${badgeClass}">${escapeHtml(JOB_STATUS_LABELS[status] ?? status)}</span>
      </div>
      <div class="item-meta">${escapeHtml(mode ?? '')} · ${formatNumber(job.fps, 1)} FPS · ${formatNumber(job.elapsed_sec, 1)}s</div>
      <div class="item-actions" style="margin-top:6px">
        ${job.output_video_url ? '<button class="btn btn-secondary btn-sm" type="button" data-action="preview">查看结果</button>' : ''}
        <button class="btn btn-text btn-sm" type="button" data-action="audit">红蓝体检</button>
        ${status === 'running' || status === 'queued' ? '<button class="btn btn-text btn-sm" type="button" data-action="monitor">追踪</button>' : ''}
      </div>
    </div>`;
  }).join('');
  list.querySelectorAll('.job-item').forEach((el) => {
    const job = state.jobs.find((j) => j.job_id === el.dataset.jobId);
    if (!job) return;
    const preview = el.querySelector('[data-action="preview"]');
    if (preview) preview.addEventListener('click', () => {
      viewer.loadShielded(mediaUrl(job.output_video_url));
      toast('已加载脱敏后画面', 'success', 2200);
    });
    el.querySelector('[data-action="audit"]').addEventListener('click', safeRun(async () => {
      const report = await api.post(
        API_ROUTES.run_audit,
        {
          job_id: job.job_id,
          simulate_reencode_crf: Number($('audit-crf').value),
        },
        { timeout: 180000 },
      );
      if (report?.audit_id) {
        state.activeAuditId = report.audit_id;
        renderAudit(report);
        toast('红蓝安全体检已完成', 'success');
      }
    }, '执行红蓝体检失败'));
    const monitor = el.querySelector('[data-action="monitor"]');
    if (monitor) monitor.addEventListener('click', () => {
      $('log-stream').innerHTML = '';
      watchJob(job.job_id);
      toast('已重新连接任务进度流', 'info', 2200);
    });
  });
}

async function loadAudit(auditId) {
  try {
    const report = await api.get(route('get_audit', { audit_id: auditId }));
    renderAudit(report);
    $('audit-refresh-btn').hidden = false;
  } catch (error) {
    toast(`加载体检报告失败：${error.message}`, 'error');
  }
}

function renderAudit(report) {
  if (!report) return;
  state.activeAuditId = report.audit_id;
  $('audit-empty').hidden = true;
  $('audit-dashboard').hidden = false;
  $('audit-refresh-btn').hidden = false;
  const level = String(report.risk_level ?? 'pass');
  $('audit-level').textContent = level.toUpperCase();
  $('audit-hero').className = `audit-hero level-${level}`;
  $('audit-hero-title').textContent = RISK_LEVEL_LABELS[level] ?? level;
  $('audit-hero-sub').textContent = `报告 ${report.audit_id} · 二次压缩 CRF ${report.reencode_crf ?? '—'}`;
  $('metric-reid').textContent = formatPercent(report.reid_attack_rate);
  $('metric-reencode-reid').textContent = formatPercent(report.reencode_reid_attack_rate);
  $('metric-psnr').textContent = formatNumber(report.mean_psnr_db);
  $('metric-ssim').textContent = formatNumber(report.mean_ssim);
  $('metric-reencode-psnr').textContent = formatNumber(report.reencode_psnr_db);
  $('metric-leak').textContent = String(report.leak_frame_count ?? 0);
  $('metric-reencode-crf').textContent = `CRF ${report.reencode_crf ?? '—'}`;
  $('metric-sampled').textContent = `抽检 ${report.sampled_frames ?? 0} 帧`;
  $('audit-summary').innerHTML = renderMarkdown(report.summary_markdown || '暂无体检总结。');

  const frames = Array.isArray(report.risk_frames) ? report.risk_frames : [];
  $('risk-count').textContent = String(frames.length);
  const gallery = $('risk-gallery');
  if (!frames.length) {
    gallery.innerHTML = '<div class="empty-hint compact">未检出风险帧</div>';
    return;
  }
  gallery.innerHTML = frames.map((f, index) => {
    const url = mediaUrl(f.snapshot_url);
    const thumb = url
      ? `<img class="risk-frame-thumb" src="${escapeHtml(url)}" alt="风险帧 ${escapeHtml(f.frame_idx)}" loading="lazy">`
      : '<div class="risk-frame-missing">无截图</div>';
    const sim = f.reid_similarity === null || f.reid_similarity === undefined
      ? '' : `<div class="risk-frame-sim">重识别相似度 ${formatNumber(f.reid_similarity, 3)}</div>`;
    return `<button class="risk-frame-card" type="button" data-index="${index}">
      ${thumb}
      <div class="risk-frame-info">
        <div class="risk-frame-time">帧 ${escapeHtml(f.frame_idx)} · ${formatTime(f.timestamp_sec)}</div>
        <div class="risk-frame-reason" title="${escapeHtml(f.reason || '')}">${escapeHtml(f.reason || '疑似隐私泄露')}</div>
        ${sim}
      </div>
    </button>`;
  }).join('');
  gallery.querySelectorAll('.risk-frame-card').forEach((el) => {
    el.addEventListener('click', () => openSnapshotModal(frames[Number(el.dataset.index)]));
  });
}

function openSnapshotModal(frame) {
  const url = mediaUrl(frame.snapshot_url);
  $('snapshot-title').textContent = `风险帧 #${frame.frame_idx} · ${formatTime(frame.timestamp_sec)}`;
  $('snapshot-sub').textContent = frame.reason || '疑似隐私泄露';
  $('snapshot-body').innerHTML = url
    ? `<img src="${escapeHtml(url)}" alt="风险帧截图">
       <div class="modal-meta">
         <span>帧序号：${escapeHtml(frame.frame_idx)}</span>
         <span>时间戳：${formatNumber(frame.timestamp_sec, 2)} 秒</span>
         <span>重识别相似度：${frame.reid_similarity === null || frame.reid_similarity === undefined ? '—' : formatNumber(frame.reid_similarity, 3)}</span>
       </div>`
    : '<div class="empty-hint">该风险帧未提供截图文件</div>';
  $('snapshot-modal').hidden = false;
}

function renderAgentChips() {
  $('agent-chips').innerHTML = DEFAULT_AGENT_CHIPS.map((text, i) =>
    `<button class="chip" type="button" data-index="${i}" title="${escapeHtml(text)}">${escapeHtml(text)}</button>`).join('');
  $('agent-chips').querySelectorAll('.chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('agent-instruction').value = DEFAULT_AGENT_CHIPS[Number(btn.dataset.index)];
      $('agent-instruction').focus();
    });
  });
}

async function runAgent(execute) {
  const instruction = $('agent-instruction').value.trim();
  if (!instruction) { toast('请输入自然语言指令或点击快捷芯片', 'warn'); return; }
  const btn = execute ? $('agent-exec-btn') : $('agent-plan-btn');
  btn.disabled = true;
  const payload = {
    instruction,
    video_id: state.currentVideoId || null,
    whitelist_profile_id: state.selectedWhitelistId || null,
    execute,
  };
  try {
    const resp = await api.post(API_ROUTES.agent_run, payload, { timeout: 300000 });
    renderAgentResult(resp);
    if (resp?.job_id) {
      state.activeJobId = resp.job_id;
      watchJob(resp.job_id);
      await loadJobs(true);
    }
    if (resp?.audit_id) {
      state.activeAuditId = resp.audit_id;
      await loadAudit(resp.audit_id);
    }
    toast(execute ? 'Agent 指令执行完成' : '已生成 Agent 计划预览', 'success');
  } catch (error) {
    toast(`Agent 指令处理失败：${error.message}`, 'error', 7000);
  } finally {
    btn.disabled = false;
  }
}

function renderAgentResult(resp) {
  const box = $('agent-result');
  box.hidden = false;
  const steps = Array.isArray(resp.steps) ? resp.steps : [];
  const stepsHtml = steps.map((step, index) => {
    const args = Object.keys(step.arguments || {}).length ? JSON.stringify(step.arguments) : '{}';
    const statusMap = { planned: '计划中', executed: '已执行', failed: '失败' };
    return `<div class="step-card">
      <span class="step-index">${index + 1}</span>
      <div class="step-content">
        <div class="item-row"><span class="step-name">${escapeHtml(step.tool_name)}</span><span class="badge ${step.status === 'executed' ? 'badge-green' : step.status === 'failed' ? 'badge-red' : 'badge-gray'}">${escapeHtml(statusMap[step.status] ?? step.status)}</span></div>
        <div class="step-args">${escapeHtml(args)}</div>
        ${step.result_summary ? `<div class="step-result">${escapeHtml(step.result_summary)}</div>` : ''}
      </div>
    </div>`;
  }).join('');
  const linkHtml = [
    resp.job_id ? `<span class="badge badge-blue">任务 ${escapeHtml(resp.job_id)}</span>` : '',
    resp.audit_id ? `<span class="badge badge-green">体检 ${escapeHtml(resp.audit_id)}</span>` : '',
  ].filter(Boolean).join(' ');
  box.innerHTML = `
    <div class="agent-result-head"><span class="mini-title">执行结果</span><span>${linkHtml}</span></div>
    <div class="agent-plan-summary">${escapeHtml(resp.plan_summary || '已完成规划')}</div>
    ${stepsHtml ? `<div class="step-list">${stepsHtml}</div>` : ''}
    ${resp.reply_markdown ? `<div class="agent-markdown">${renderMarkdown(resp.reply_markdown)}</div>` : ''}`;
}

function bindEvents() {
  const dropzone = $('video-dropzone');
  const videoInput = $('video-file-input');
  dropzone.addEventListener('click', () => videoInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); videoInput.click(); }
  });
  videoInput.addEventListener('change', () => uploadVideos(videoInput.files));
  ['dragenter', 'dragover'].forEach((evt) => dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.add('is-dragover');
  }));
  ['dragleave', 'drop'].forEach((evt) => dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); dropzone.classList.remove('is-dragover');
  }));
  dropzone.addEventListener('drop', (e) => uploadVideos(e.dataTransfer?.files));

  $('whitelist-form').addEventListener('submit', safeRun(submitWhitelist, '创建白名单失败'));
  const photoPicker = $('photo-picker');
  const photoInput = $('whitelist-file-input');
  photoPicker.addEventListener('click', () => photoInput.click());
  photoPicker.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); photoInput.click(); }
  });
  photoInput.addEventListener('change', () => {
    const files = Array.from(photoInput.files || []).filter((f) => f.type.startsWith('image/'));
    if (files.length + pendingPhotos.length > 3) {
      toast('最多仅支持 3 张正脸参考照', 'warn');
    }
    const allowed = files.slice(0, Math.max(0, 3 - pendingPhotos.length));
    for (const file of allowed) {
      pendingPhotos.push(file);
      photoObjectUrls.push(URL.createObjectURL(file));
    }
    photoInput.value = '';
    renderPhotoThumbs();
  });

  document.querySelectorAll('.segment').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.segment').forEach((b) => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      viewer.setViewMode(btn.dataset.view);
    });
  });

  $('play-toggle').addEventListener('click', () => viewer.togglePlay());
  $('step-back').addEventListener('click', () => viewer.stepFrame(-1));
  $('step-forward').addEventListener('click', () => viewer.stepFrame(1));
  $('playback-rate').addEventListener('change', (e) => viewer.setRate(Number(e.target.value)));
  $('override-action').addEventListener('change', viewer.renderBboxes.bind(viewer));

  const timelineBar = $('timeline-bar');
  let scrubbing = false;
  const seekFromEvent = (e) => {
    const rect = timelineBar.getBoundingClientRect();
    viewer.seekRatio((e.clientX - rect.left) / rect.width);
  };
  timelineBar.addEventListener('pointerdown', (e) => {
    if (e.target.closest('.timeline-marker')) return;
    scrubbing = true;
    timelineBar.setPointerCapture(e.pointerId);
    seekFromEvent(e);
  });
  timelineBar.addEventListener('pointermove', (e) => { if (scrubbing) seekFromEvent(e); });
  timelineBar.addEventListener('pointerup', () => { scrubbing = false; });
  $('timeline-track').addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') viewer.stepFrame(-1);
    if (e.key === 'ArrowRight') viewer.stepFrame(1);
  });

  window.addEventListener('pss:bbox-ready', (e) => showOverrideEditor(e.detail));
  $('clear-pending-bbox').addEventListener('click', () => {
    viewer.clearPendingBbox();
    $('override-editor').hidden = true;
    $('clear-pending-bbox').hidden = true;
    $('timeline-hint').textContent = '先在原画面框选区域';
  });
  $('override-cancel').addEventListener('click', () => $('clear-pending-bbox').click());
  $('override-add').addEventListener('click', addOverride);

  $('shield-mode').addEventListener('change', updateModeHint);
  $('audit-crf').addEventListener('input', (e) => { $('audit-crf-value').textContent = e.target.value; });
  $('job-form').addEventListener('submit', safeRun(submitJob, '提交任务失败'));
  $('agent-plan-btn').addEventListener('click', () => runAgent(false));
  $('agent-exec-btn').addEventListener('click', () => runAgent(true));
  $('audit-refresh-btn').addEventListener('click', () => {
    if (state.activeAuditId) loadAudit(state.activeAuditId);
  });

  document.querySelectorAll('.nav-tab[data-nav]').forEach((tab) => {
    tab.addEventListener('click', () => {
      const nav = tab.dataset.nav;
      const isRealtime = nav === 'realtime';
      const wb = $('workbench-view');
      const rt = $('realtime-view');
      if (wb) wb.hidden = isRealtime;
      if (rt) rt.hidden = !isRealtime;
      document.querySelectorAll('.nav-tab[data-nav]').forEach((t) => t.classList.remove('is-active'));
      tab.classList.add('is-active');
      if (isRealtime) {
        onRealtimeTabEnter();
      } else {
        onRealtimeTabLeave();
        const target = nav === 'audit' ? 'panel-right' : 'panel-center';
        $(target).scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  });

  $('snapshot-close').addEventListener('click', () => { $('snapshot-modal').hidden = true; });
  $('snapshot-modal').addEventListener('click', (e) => {
    if (e.target === $('snapshot-modal')) $('snapshot-modal').hidden = true;
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') $('snapshot-modal').hidden = true;
  });
  window.addEventListener('resize', () => viewer.syncSizes());
}

function updateTransportAvailability() {
  const hasVideo = Boolean(viewer.originalVideo.src);
  $('play-toggle').disabled = !hasVideo;
  $('step-back').disabled = !hasVideo;
  $('step-forward').disabled = !hasVideo;
}

async function bootstrap() {
  renderModeOptions();
  renderAgentChips();
  bindEvents();
  initRealtime({ toast });
  setInterval(updateTransportAvailability, 500);
  updateTransportAvailability();
  await Promise.allSettled([loadHealth(), loadVideos(), loadWhitelists(), loadJobs(true)]);
  syncRealtimeOptions();
}

bootstrap();
