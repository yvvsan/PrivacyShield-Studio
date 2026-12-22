import { API_ROUTES, SHIELD_MODES } from './contracts.js?v=3';
import { api, formatNumber, escapeHtml } from './api.js?v=3';
import { state } from './state.js?v=3';

const $ = (id) => document.getElementById(id);

let statusTimer = null;
let initialized = false;
let isRunning = false;
let notify = () => {};

function setFeedActive(active) {
  const img = $('rt-feed-img');
  const placeholder = $('rt-feed-placeholder');
  if (!img || !placeholder) return;
  if (active) {
    img.src = `${API_ROUTES.realtime_feed}?t=${Date.now()}`;
    img.hidden = false;
    placeholder.hidden = true;
  } else {
    img.removeAttribute('src');
    img.hidden = true;
    placeholder.hidden = false;
  }
}

function updateSourceFields() {
  const kind = $('rt-source-type')?.value || 'demo_video';
  const camWrap = $('rt-camera-wrap');
  const videoWrap = $('rt-video-wrap');
  if (camWrap) camWrap.hidden = kind !== 'camera';
  if (videoWrap) videoWrap.hidden = kind !== 'uploaded';
}

export function syncRealtimeOptions() {
  const modeSelect = $('rt-mode');
  if (modeSelect && !modeSelect.options.length) {
    modeSelect.innerHTML = SHIELD_MODES.map((m) => `<option value="${m.value}">${escapeHtml(m.label)}</option>`).join('');
    modeSelect.value = 'proposed_freq_scramble';
  }

  const videoSelect = $('rt-video-id');
  if (videoSelect) {
    const prev = videoSelect.value;
    if (!state.videos.length) {
      videoSelect.innerHTML = '<option value="">暂无已上传视频</option>';
    } else {
      videoSelect.innerHTML = state.videos
        .map((v) => `<option value="${escapeHtml(v.video_id)}">${escapeHtml(v.filename)} (${v.width}×${v.height})</option>`)
        .join('');
      if (prev && state.videos.some((v) => v.video_id === prev)) {
        videoSelect.value = prev;
      } else if (state.currentVideoId && state.videos.some((v) => v.video_id === state.currentVideoId)) {
        videoSelect.value = state.currentVideoId;
      }
    }
  }

  const wlSelect = $('rt-whitelist-id');
  if (wlSelect) {
    const prev = wlSelect.value;
    const opts = ['<option value="">不启用白名单（脱敏所有目标）</option>']
      .concat(state.whitelists.map((w) => `<option value="${escapeHtml(w.profile_id)}">${escapeHtml(w.name)} (${(w.image_paths || []).length} 张)</option>`));
    wlSelect.innerHTML = opts.join('');
    if (prev && state.whitelists.some((w) => w.profile_id === prev)) {
      wlSelect.value = prev;
    } else if (!prev && state.selectedWhitelistId && state.whitelists.some((w) => w.profile_id === state.selectedWhitelistId)) {
      wlSelect.value = state.selectedWhitelistId;
    }
  }
}

function renderStatus(st) {
  if (!st) return;
  const wasRunning = isRunning;
  isRunning = Boolean(st.running);

  const pill = $('rt-status-pill');
  if (pill) {
    pill.textContent = isRunning ? '守护中' : '已停止';
    pill.className = `status-pill ${isRunning ? 'running' : ''}`;
  }
  const srcLabel = $('rt-source-label');
  if (srcLabel) {
    srcLabel.textContent = st.source_label || '尚未启动实时流';
  }
  const engineBadge = $('rt-engine-badge');
  if (engineBadge) {
    engineBadge.textContent = st.engine_mode === 'real' ? 'Real 引擎' : 'Mock 模拟';
    engineBadge.className = `badge ${st.engine_mode === 'real' ? 'badge-green' : 'badge-blue'}`;
  }

  const startBtn = $('rt-start-btn');
  const stopBtn = $('rt-stop-btn');
  if (startBtn) startBtn.disabled = isRunning;
  if (stopBtn) stopBtn.disabled = !isRunning;

  $('rt-metric-latency').textContent = isRunning ? `${formatNumber(st.latency_ms, 1)} ms` : '—';
  $('rt-metric-fps').textContent = isRunning ? formatNumber(st.fps, 1) : '—';
  $('rt-metric-frames').textContent = String(st.frames_processed ?? 0);
  $('rt-metric-dropped').textContent = String(st.frames_dropped ?? 0);
  $('rt-metric-masked').textContent = String(st.masked_targets ?? 0);

  const vcamHint = $('rt-vcam-status');
  if (vcamHint) {
    if (st.virtual_cam_active) {
      vcamHint.textContent = '虚拟摄像头推流中';
      vcamHint.className = 'rt-hint is-ok';
    } else if (st.virtual_cam_error) {
      vcamHint.textContent = st.virtual_cam_error;
      vcamHint.className = 'rt-hint is-warn';
    } else {
      vcamHint.textContent = '未开启虚拟摄像头（仅网页预览）';
      vcamHint.className = 'rt-hint';
    }
  }

  const errBox = $('rt-error-box');
  if (errBox) {
    if (st.last_error) {
      errBox.textContent = st.last_error;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
    }
  }

  if (wasRunning && !isRunning) {
    setFeedActive(false);
  }
}

async function pollStatus() {
  try {
    const st = await api.get(API_ROUTES.realtime_status);
    renderStatus(st);
    const img = $('rt-feed-img');
    if (st.running && img && img.hidden) {
      setFeedActive(true);
    }
  } catch {
    // 静默忽略短暂轮询抖动
  }
}

async function startStream() {
  syncRealtimeOptions();
  const kind = $('rt-source-type').value;
  let source = 'demo_video';
  let videoId = null;

  if (kind === 'camera') {
    source = String($('rt-camera-index').value || '0').trim();
  } else if (kind === 'uploaded') {
    videoId = $('rt-video-id').value || null;
    if (!videoId) {
      notify('请先在离线工作台上传一个视频', 'warn');
      return;
    }
    source = 'demo_video';
  } else {
    videoId = state.videos.length ? state.videos[0].video_id : null;
    source = 'demo_video';
  }

  const payload = {
    source,
    video_id: videoId,
    mode: $('rt-mode').value,
    whitelist_profile_id: $('rt-whitelist-id').value || null,
    enable_virtual_cam: $('rt-virtual-cam').checked,
    target_fps: Number($('rt-target-fps').value) || 30,
    draw_debug: $('rt-draw-debug').checked,
  };

  $('rt-start-btn').disabled = true;
  try {
    const st = await api.post(API_ROUTES.realtime_start, payload);
    renderStatus(st);
    setFeedActive(Boolean(st.running));
    notify('实时摄像头守护已启动', 'success', 2600);
    if (st.virtual_cam_error) {
      notify(st.virtual_cam_error, 'warn', 5500);
    }
  } catch (error) {
    $('rt-start-btn').disabled = false;
    notify(`启动实时守护失败：${error.message}`, 'error', 6500);
  }
}

async function stopStream() {
  $('rt-stop-btn').disabled = true;
  try {
    const st = await api.post(API_ROUTES.realtime_stop, {});
    setFeedActive(false);
    renderStatus(st);
    notify('实时摄像头守护已停止', 'info', 2200);
  } catch (error) {
    notify(`停止实时守护失败：${error.message}`, 'error');
  }
}

async function pushLiveConfig(patch) {
  if (!isRunning) return;
  try {
    const st = await api.post(API_ROUTES.realtime_config, patch);
    renderStatus(st);
    notify('运行参数已热更新', 'success', 1800);
  } catch (error) {
    notify(`热更新失败：${error.message}`, 'error');
  }
}

export function onRealtimeTabEnter() {
  syncRealtimeOptions();
  pollStatus();
  if (!statusTimer) {
    statusTimer = setInterval(pollStatus, 1000);
  }
}

export function onRealtimeTabLeave() {
  if (statusTimer) {
    clearInterval(statusTimer);
    statusTimer = null;
  }
  // 切换页签时断开网页预览流，释放连接但保留后台守护状态
  const img = $('rt-feed-img');
  if (img && !img.hidden) {
    setFeedActive(false);
  }
}

export function initRealtime({ toast }) {
  if (initialized) return;
  initialized = true;
  notify = toast || notify;

  syncRealtimeOptions();
  updateSourceFields();

  $('rt-source-type').addEventListener('change', updateSourceFields);
  $('rt-start-btn').addEventListener('click', startStream);
  $('rt-stop-btn').addEventListener('click', stopStream);
  $('rt-mode').addEventListener('change', () => pushLiveConfig({ mode: $('rt-mode').value }));
  $('rt-whitelist-id').addEventListener('change', () => {
    const val = $('rt-whitelist-id').value;
    pushLiveConfig({ whitelist_profile_id: val ? val : null });
  });
  $('rt-draw-debug').addEventListener('change', () => {
    pushLiveConfig({ draw_debug: $('rt-draw-debug').checked });
  });
  $('rt-feed-img').addEventListener('error', () => {
    if (isRunning) {
      $('rt-feed-placeholder').hidden = false;
    }
  });
}
