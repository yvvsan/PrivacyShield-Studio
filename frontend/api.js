export async function apiRequest(path, options = {}) {
  const { method = 'GET', body, formData, timeout = 20000 } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  const headers = {};
  let payload = body;
  if (formData) {
    payload = formData;
  } else if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    payload = JSON.stringify(body);
  }
  try {
    const response = await fetch(path, {
      method,
      headers,
      body: payload,
      signal: controller.signal,
    });
    const text = await response.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }
    if (!response.ok) {
      const detail = data && typeof data === 'object' ? (data.detail ?? data.message ?? JSON.stringify(data)) : data;
      throw new Error(typeof detail === 'string' ? detail : `HTTP ${response.status}`);
    }
    return data;
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error('请求超时，请确认后端服务已启动');
    }
    if (error instanceof TypeError) {
      throw new Error('无法连接后端服务，请检查服务是否已启动');
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  get: (path, options) => apiRequest(path, { ...options, method: 'GET' }),
  post: (path, body, options) => apiRequest(path, { ...options, method: 'POST', body }),
  postForm: (path, formData, options) => apiRequest(path, { ...options, method: 'POST', formData }),
};

export function formatNumber(value, digits = 2) {
  const num = Number(value);
  if (!Number.isFinite(num)) return '—';
  return num.toFixed(digits);
}

export function formatPercent(value, digits = 1) {
  const num = Number(value);
  if (!Number.isFinite(num)) return '—';
  return `${(num * 100).toFixed(digits)}%`;
}

export function formatTime(sec) {
  const num = Number(sec);
  if (!Number.isFinite(num) || num < 0) return '00:00';
  const total = Math.floor(num);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[ch]));
}

export function renderMarkdown(text) {
  const lines = String(text ?? '').split(/\r?\n/);
  const out = [];
  let inList = false;
  const inline = (s) => escapeHtml(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (/^\s*[-*]\s+/.test(line)) {
      if (!inList) { out.push('<ul>'); inList = true; }
      out.push(`<li>${inline(line.replace(/^\s*[-*]\s+/, ''))}</li>`);
      continue;
    }
    if (inList) { out.push('</ul>'); inList = false; }
    if (/^#{1,4}\s+/.test(line)) {
      out.push(`<h4>${inline(line.replace(/^#{1,4}\s+/, ''))}</h4>`);
    } else if (!line.trim()) {
      out.push('<div class="md-gap"></div>');
    } else {
      out.push(`<p>${inline(line)}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

export function cloneOverride(override) {
  return {
    start_frame: Number(override.start_frame),
    end_frame: Number(override.end_frame),
    bbox: override.bbox.map((v) => Number(v)),
    action: override.action,
    note: String(override.note ?? ''),
  };
}
