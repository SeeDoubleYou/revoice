// Small helpers: building elements, calling the API, formatting.

/** h('div.panel', {onclick}, child, 'text'): text always goes in as text, never as HTML. */
export function h(spec, props, ...children) {
  if (props === null || typeof props !== 'object' || props instanceof Node || Array.isArray(props)) {
    children.unshift(props);
    props = {};
  }
  const [tag, ...classes] = spec.split('.');
  const el = document.createElement(tag || 'div');
  if (classes.length) el.className = classes.join(' ');
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    if (k.startsWith('aria-')) { el.setAttribute(k, v); continue; }
    if (v === false) continue;
    if (k in el && k !== 'list') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export const fill = (el, ...children) => {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
};

export class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

export async function api(method, path, body) {
  let res;
  try {
    res = await fetch('/api/' + path, {
      method,
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    offline(true);
    throw new ApiError('ReVoice is not running.', 0, {});
  }
  offline(false);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new ApiError(data.error || 'Something went wrong.', res.status, data);
  return data;
}
export const get = (path) => api('GET', path);
export const post = (path, body = {}) => api('POST', path, body);

const offline = (yes) => { document.getElementById('offline').hidden = !yes; };

let toastTimer;
export function toast(message) {
  const el = document.getElementById('toast');
  el.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.textContent = ''; }, 7000);
}

/** Run an action from a button: disabled while busy, problems shown instead of swallowed. */
export const act = (fn) => async (e) => {
  const button = e.currentTarget;
  if (button.disabled) return;
  button.disabled = true;
  try {
    await fn();
  } catch (err) {
    toast(err.message);
  } finally {
    button.disabled = false;
  }
};

export const q = encodeURIComponent;

export function span(seconds) {
  const m = Math.round(seconds / 60);
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function clock(seconds, hours = seconds >= 3600) {
  const s = Math.max(0, Math.floor(seconds));
  const two = (n) => String(n).padStart(2, '0');
  const tail = `${two(Math.floor(s / 60) % 60)}:${two(s % 60)}`;
  return hours ? `${Math.floor(s / 3600)}:${tail}` : tail;
}

export function bytes(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} kB`;
}

/** Ask before something that can't be undone. Resolves to true or false. */
export function confirmBox(title, text, yes, no = 'Keep it') {
  return new Promise((resolve) => {
    const d = h('dialog.confirm', {
      onclose: () => { d.remove(); resolve(d.returnValue === 'yes'); },
    }, h('div.stack.mid', h('h2', title), h('p.muted', text), h('div.row',
      h('button.primary', { onclick: () => d.close('yes') }, yes),
      h('button', { onclick: () => d.close('no') }, no))));
    document.body.append(d);
    d.showModal();
  });
}

// One line plays at a time, whatever button started it.
const sound = new Audio();
let soundButton = null;
const quiet = () => {
  if (soundButton) soundButton.classList.remove('playing');
  soundButton = null;
};
sound.addEventListener('ended', quiet);
export const stopSound = () => { sound.pause(); quiet(); };
export function playSound(url, button) {
  if (soundButton === button) return stopSound();
  stopSound();
  soundButton = button;
  sound.src = url;
  sound.play().catch((e) => {
    if (e.name === 'AbortError') return;        // another line was started first
    quiet();
    toast('This line can’t be played yet.');
  });
}
