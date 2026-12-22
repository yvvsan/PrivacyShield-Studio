import { state } from './state.js';
import { formatTime } from './api.js';

const $ = (id) => document.getElementById(id);

export class DualViewer {
  constructor() {
    this.originalVideo = document.createElement('video');
    this.originalVideo.className = 'sr-video';
    this.originalVideo.playsInline = true;
    this.originalVideo.muted = true;
    this.originalVideo.preload = 'auto';
    this.originalHost = $('original-host');
    document.body.appendChild(this.originalVideo);

    this.originalCanvas = $('original-canvas');
    this.originalCtx = this.originalCanvas.getContext('2d');
    this.bboxCanvas = $('bbox-canvas');
    this.bboxCtx = this.bboxCanvas.getContext('2d');
    this.shieldedVideo = $('shielded-video');
    this.sliderAfterCanvas = $('slider-after-canvas');
    this.sliderCtx = this.sliderAfterCanvas.getContext('2d');
    this.compareStage = $('compare-stage');
    this.bboxOverlay = $('bbox-canvas');
    this.sliderDivider = $('slider-divider');

    this.drawPending = false;
    this.dragStart = null;
    this.draggingSlider = false;
    this.rafId = null;

    this.bindEvents();
    this.startRenderLoop();
  }

  bindEvents() {
    this.originalVideo.addEventListener('loadedmetadata', () => {
      state.playback.duration = Number.isFinite(this.originalVideo.duration) ? this.originalVideo.duration : 0;
      state.playback.fps = state.videos.find((v) => v.video_id === state.currentVideoId)?.fps || 0;
      state.playback.totalFrames = state.videos.find((v) => v.video_id === state.currentVideoId)?.total_frames || 0;
      $('original-placeholder').hidden = true;
      this.syncSizes();
      this.renderBboxes();
      this.emitTimeUpdate();
    });

    this.originalVideo.addEventListener('play', () => { state.playback.playing = true; this.syncShieldedTime(false); });
    this.originalVideo.addEventListener('pause', () => { state.playback.playing = false; this.shieldedVideo.pause(); });
    this.originalVideo.addEventListener('ended', () => { state.playback.playing = false; this.shieldedVideo.pause(); });
    this.originalVideo.addEventListener('timeupdate', () => this.emitTimeUpdate());
    this.originalVideo.addEventListener('seeked', () => this.syncShieldedTime(true));

    this.shieldedVideo.addEventListener('loadedmetadata', () => {
      $('shielded-placeholder').hidden = true;
      const sd = this.shieldedVideo.duration;
      if (Number.isFinite(sd) && sd > 0 && (this.originalVideo.currentTime || 0) > sd) {
        // 加载了片段脱敏结果且当前进度超出区间时，自动回到起点便于直接对比
        this.originalVideo.currentTime = 0;
      }
      this.syncSizes();
      this.syncShieldedTime(true);
    });
    window.addEventListener('resize', () => this.syncSizes());

    this.bboxOverlay.addEventListener('pointerdown', (e) => this.onBboxDown(e));
    this.bboxOverlay.addEventListener('pointermove', (e) => this.onBboxMove(e));
    this.bboxOverlay.addEventListener('pointerup', (e) => this.onBboxUp(e));
    this.bboxOverlay.addEventListener('pointercancel', () => { this.dragStart = null; });

    this.compareStage.addEventListener('pointerdown', (e) => {
      if (state.viewMode !== 'slider') return;
      if (e.target.closest('.slider-divider') || e.target.closest('.slider-handle')) {
        this.draggingSlider = true;
        this.setSliderFromEvent(e);
        return;
      }
      if (e.target === this.compareStage || e.target === this.sliderAfterCanvas) {
        this.draggingSlider = true;
        this.setSliderFromEvent(e);
      }
    });
    window.addEventListener('pointermove', (e) => {
      if (this.draggingSlider && state.viewMode === 'slider') this.setSliderFromEvent(e);
    });
    window.addEventListener('pointerup', () => { this.draggingSlider = false; });
  }

  setSliderFromEvent(e) {
    const rect = this.compareStage.getBoundingClientRect();
    const pos = ((e.clientX - rect.left) / rect.width) * 100;
    this.compareStage.style.setProperty('--slider-pos', `${Math.min(100, Math.max(0, pos))}%`);
  }

  syncSizes() {
    const rect = this.originalHost.getBoundingClientRect();
    const hostW = rect.width || 640;
    const hostH = rect.height || 360;
    const vw = this.originalVideo.videoWidth || hostW;
    const vh = this.originalVideo.videoHeight || hostH;
    const scale = Math.min(hostW / vw, hostH / vh) || 1;
    const w = Math.max(1, Math.round(vw * scale));
    const h = Math.max(1, Math.round(vh * scale));
    for (const canvas of [this.originalCanvas, this.bboxCanvas, this.sliderAfterCanvas]) {
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    this.renderBboxes();
  }

  startRenderLoop() {
    const tick = () => {
      const ready = this.originalVideo.readyState >= 2;
      if (ready) {
        const w = this.originalCanvas.width;
        const h = this.originalCanvas.height;
        this.originalCtx.clearRect(0, 0, w, h);
        this.originalCtx.drawImage(this.originalVideo, 0, 0, w, h);
        if (state.viewMode === 'slider') {
          this.sliderCtx.clearRect(0, 0, w, h);
          if (this.shieldedVideo.readyState >= 2) {
            this.sliderCtx.drawImage(this.shieldedVideo, 0, 0, w, h);
          } else {
            this.sliderCtx.drawImage(this.originalVideo, 0, 0, w, h);
          }
        }
        this.renderBboxes();
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  loadOriginal(url) {
    if (!url) {
      this.originalVideo.removeAttribute('src');
      this.originalVideo.load();
      $('original-placeholder').hidden = false;
      return;
    }
    $('original-placeholder').hidden = true;
    this.originalVideo.src = url;
    this.originalVideo.load();
  }

  loadShielded(url) {
    state.shieldedVideoUrl = url || null;
    if (!url) {
      this.shieldedVideo.removeAttribute('src');
      this.shieldedVideo.load();
      $('shielded-placeholder').hidden = false;
      $('shielded-placeholder').textContent = '提交脱敏任务后显示结果';
      $('shielded-badge').textContent = '等待任务';
      return;
    }
    $('shielded-placeholder').hidden = true;
    this.shieldedVideo.src = url;
    this.shieldedVideo.load();
    this.syncShieldedTime();
    $('shielded-badge').textContent = '脱敏结果';
  }

  setViewMode(mode) {
    state.viewMode = mode;
    this.compareStage.classList.toggle('view-split', mode === 'split');
    this.compareStage.classList.toggle('view-slider', mode === 'slider');
    this.syncSizes();
  }

  emitTimeUpdate() {
    const t = this.originalVideo.currentTime || 0;
    state.playback.currentTime = t;
    const fps = state.playback.fps;
    const frame = fps > 0 ? Math.round(t * fps) : 0;
    $('time-readout').textContent = `${formatTime(t)} / ${formatTime(state.playback.duration)}`;
    $('frame-readout').textContent = `帧 ${frame} / ${state.playback.totalFrames}`;
    $('timeline-fill').style.width = `${state.playback.duration > 0 ? (t / state.playback.duration) * 100 : 0}%`;
    $('timeline-cursor').style.left = `${state.playback.duration > 0 ? (t / state.playback.duration) * 100 : 0}%`;
    this.syncShieldedTime();
  }

  syncShieldedTime(forceSeek = false) {
    if (!state.shieldedVideoUrl) return;
    const sd = this.shieldedVideo.duration;
    if (!Number.isFinite(sd) || sd <= 0) return;

    const t = this.originalVideo.currentTime || 0;
    const inRange = t < sd - 0.04;

    if (!inRange) {
      // 超出脱敏片段时长时稳稳停在末尾帧，绝不调用 play() 触发重头闪回
      if (!this.shieldedVideo.paused) {
        this.shieldedVideo.pause();
      }
      const tail = Math.max(0, sd - 0.04);
      if (Math.abs((this.shieldedVideo.currentTime || 0) - tail) > 0.15) {
        try { this.shieldedVideo.currentTime = tail; } catch { /* 忽略 */ }
      }
      $('shielded-badge').textContent = `片段截至 ${formatTime(sd)}`;
      return;
    }

    $('shielded-badge').textContent = '脱敏结果';
    const drift = Math.abs((this.shieldedVideo.currentTime || 0) - t);
    const threshold = forceSeek || !state.playback.playing ? 0.04 : 0.30;
    if (drift > threshold) {
      try { this.shieldedVideo.currentTime = t; } catch { /* 元数据尚未就绪 */ }
    }
    this.shieldedVideo.playbackRate = state.playback.rate || 1;
    if (state.playback.playing && this.shieldedVideo.paused) {
      this.shieldedVideo.play().catch(() => {});
    } else if (!state.playback.playing && !this.shieldedVideo.paused) {
      this.shieldedVideo.pause();
    }
  }

  async togglePlay() {
    if (!this.originalVideo.src) return;
    if (this.originalVideo.paused) {
      try {
        await this.originalVideo.play();
        if (state.shieldedVideoUrl) {
          const sd = this.shieldedVideo.duration;
          const t = this.originalVideo.currentTime || 0;
          if (Number.isFinite(sd) && sd > 0 && t < sd - 0.04) {
            this.shieldedVideo.playbackRate = state.playback.rate || 1;
            await this.shieldedVideo.play().catch(() => {});
          }
        }
      } catch {
        state.playback.playing = false;
      }
    } else {
      this.originalVideo.pause();
      this.shieldedVideo.pause();
    }
  }

  stepFrame(delta) {
    if (!this.originalVideo.src) return;
    this.originalVideo.pause();
    this.shieldedVideo.pause();
    const fps = state.playback.fps || 25;
    const next = Math.max(0, Math.min(state.playback.duration || 0, (this.originalVideo.currentTime || 0) + delta / fps));
    this.originalVideo.currentTime = next;
    this.syncShieldedTime(true);
    this.emitTimeUpdate();
  }

  seekRatio(ratio) {
    if (!this.originalVideo.src || !state.playback.duration) return;
    const clamped = Math.min(1, Math.max(0, ratio));
    const next = clamped * state.playback.duration;
    this.originalVideo.currentTime = next;
    this.syncShieldedTime(true);
    this.emitTimeUpdate();
  }

  setRate(rate) {
    state.playback.rate = rate;
    this.originalVideo.playbackRate = rate;
    this.shieldedVideo.playbackRate = rate;
  }

  getCanvasNormCoords(e) {
    const rect = this.bboxCanvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;
    const y = (e.clientY - rect.top) / rect.height;
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
  }

  onBboxDown(e) {
    if (!this.originalVideo.src) return;
    const [x, y] = this.getCanvasNormCoords(e);
    this.dragStart = [x, y];
    this.drawPending = true;
    this.bboxCanvas.setPointerCapture(e.pointerId);
    this.renderBboxes();
  }

  onBboxMove(e) {
    if (!this.dragStart) return;
    const [x, y] = this.getCanvasNormCoords(e);
    state.pendingBbox = [
      Number(Math.min(this.dragStart[0], x).toFixed(4)),
      Number(Math.min(this.dragStart[1], y).toFixed(4)),
      Number(Math.max(this.dragStart[0], x).toFixed(4)),
      Number(Math.max(this.dragStart[1], y).toFixed(4)),
    ];
    this.renderBboxes();
  }

  onBboxUp() {
    if (!this.dragStart) return;
    this.dragStart = null;
    const bbox = state.pendingBbox;
    if (bbox && (bbox[2] - bbox[0]) > 0.005 && (bbox[3] - bbox[1]) > 0.005) {
      this.drawPending = false;
      window.dispatchEvent(new CustomEvent('pss:bbox-ready', { detail: bbox }));
    } else {
      state.pendingBbox = null;
      this.drawPending = false;
      this.renderBboxes();
    }
  }

  clearPendingBbox() {
    state.pendingBbox = null;
    this.drawPending = false;
    this.renderBboxes();
  }

  renderBboxes() {
    const ctx = this.bboxCtx;
    const w = this.bboxCanvas.width;
    const h = this.bboxCanvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!w || !h) return;

    const currentFrame = state.playback.fps > 0
      ? Math.round((this.originalVideo.currentTime || 0) * state.playback.fps)
      : 0;

    for (const ov of state.overrides) {
      if (currentFrame < ov.start_frame || currentFrame > ov.end_frame) continue;
      this.drawBox(ctx, w, h, ov.bbox, ov.action === 'force_mask' ? '#f59e0b' : '#10b981', ov.action);
    }

    if (this.drawPending && this.dragStart && state.pendingBbox) {
      this.drawBox(ctx, w, h, state.pendingBbox, '#2563eb', '框选中');
    } else if (state.pendingBbox) {
      this.drawBox(ctx, w, h, state.pendingBbox, '#2563eb', '待添加');
    }
  }

  drawBox(ctx, w, h, bbox, color, label) {
    const x = bbox[0] * w;
    const y = bbox[1] * h;
    const bw = (bbox[2] - bbox[0]) * w;
    const bh = (bbox[3] - bbox[1]) * h;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color === '#f59e0b' ? 'rgba(245,158,11,0.16)'
      : color === '#10b981' ? 'rgba(16,185,129,0.16)' : 'rgba(37,99,235,0.16)';
    ctx.lineWidth = 2;
    ctx.fillRect(x, y, bw, bh);
    ctx.strokeRect(x, y, bw, bh);
    if (label) {
      ctx.font = '600 11px sans-serif';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(x, Math.max(0, y - 18), tw + 10, 18);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + 5, Math.max(12, y - 5));
    }
    ctx.restore();
  }

  setShieldedBadge(text) {
    $('shielded-badge').textContent = text;
  }

  setShieldedPlaceholder(text) {
    $('shielded-placeholder').hidden = false;
    $('shielded-placeholder').textContent = text;
  }
}
