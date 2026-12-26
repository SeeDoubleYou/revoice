// The film player on the Done screen. The server makes 20-second clips on demand (see preview.py);
// two <video> elements take turns, so the next clip is ready when the current one ends.
import { clock, h } from './lib.js';

const CLIP = 20;

export function player(job) {
  const duration = job.duration || 0;
  const last = Math.max(0, Math.ceil(duration / CLIP - 0.02) - 1);
  const base = `/api/jobs/${job.id}/clip/`;
  let track = 'dub';
  let index = 0;
  let wanted = false;           // the person pressed play
  let sliding = false;
  let dead = false;

  const videos = [0, 1].map(() => h('video', { preload: 'auto', playsInline: true }));
  let [on, next] = videos;
  const message = h('p', 'Loading …');
  const playButton = h('button.round', { onclick: () => (wanted ? pause() : play()) });
  const at = h('span.mono.small', '');
  const slider = h('input', {
    type: 'range', min: 0, max: Math.max(1, duration), step: 0.1, value: 0,
    'aria-label': 'Position in the film',
    oninput: () => { sliding = true; show(+slider.value); },
    onchange: () => { sliding = false; seek(+slider.value); },
  });
  const marks = job.marks.map((m) => {
    const i = h('i');
    // The slider's thumb is about 16 px wide, so its travel is that much shorter than the bar.
    i.style.left = `calc(8px + (100% - 16px) * ${m.at / Math.max(1, duration)})`;
    return i;
  });
  const dubButton = h('button', { onclick: () => setTrack('dub') }, `${job.target_name} dub`);
  const origButton = h('button', { onclick: () => setTrack('original') }, 'Original');

  const url = (i, t = track) => `${base}${i}/${t}.mp4?v=${job.mix}`;
  const time = () => index * CLIP + on.currentTime;

  function load(video, i) {
    if (video.dataset.src !== url(i) || video.error) {
      video.dataset.src = url(i);
      video.src = url(i);
    }
  }
  function show(t) {
    at.textContent = `${clock(t, duration >= 3600)} / ${clock(duration)}`;
    slider.setAttribute('aria-valuetext', clock(t));
    if (!sliding) slider.value = t;
  }
  function paint() {
    playButton.textContent = wanted ? '❚❚' : '▶';
    playButton.setAttribute('aria-label', wanted ? 'Pause' : 'Play');
    dubButton.setAttribute('aria-pressed', track === 'dub');
    origButton.setAttribute('aria-pressed', track === 'original');
    videos.forEach((v) => v.classList.toggle('on', v === on));
  }
  function busy(text) {
    message.textContent = text;
    message.hidden = !text;
  }
  function start() {
    if (wanted && !dead) {
      on.play().catch((e) => {
        if (e.name === 'NotAllowedError') pause();      // the browser wants a click first
      });
    }
  }
  function open(i, offset) {
    on.pause();
    next.pause();
    if (next.dataset.src === url(i)) [on, next] = [next, on];
    index = i;
    const fresh = on.dataset.src !== url(i);
    load(on, i);
    if (fresh || on.readyState < 2) busy('Loading …');
    const target = on;
    const ready = () => {
      if (target !== on || index !== i) return;
      target.currentTime = Math.min(offset, target.duration || CLIP);
      start();
    };
    if (on.readyState >= 1) ready();
    else on.addEventListener('loadedmetadata', ready, { once: true });
    paint();
  }
  function seek(t) {
    t = Math.min(Math.max(0, t), Math.max(0, duration - 0.2));
    show(t);
    open(Math.min(last, Math.floor(t / CLIP)), t % CLIP);
  }
  function setTrack(t) {
    if (t === track) return;
    const now = time();
    track = t;
    open(index, now - index * CLIP);
  }
  function play() {
    wanted = true;
    if (index === last && on.ended) seek(0);
    else start();
    paint();
  }
  function pause() {
    wanted = false;
    on.pause();
    paint();
  }

  for (const v of videos) {
    v.addEventListener('timeupdate', () => { if (v === on && !sliding) show(time()); });
    v.addEventListener('canplay', () => {
      if (v !== on) return;
      busy('');
      if (index < last) load(next, index + 1);
    });
    v.addEventListener('waiting', () => { if (v === on) busy('Loading …'); });
    v.addEventListener('playing', () => { if (v === on) busy(''); });
    v.addEventListener('ended', () => {
      if (v !== on) return;
      if (index < last) open(index + 1, 0);
      else pause();
    });
    v.addEventListener('error', () => {
      if (v !== on || dead) return;
      busy('This part can’t be played here. The new file itself is fine: open it in your own player.');
    });
  }

  const el = h('div.player',
    h('div.screen', videos, message),
    h('div.controls', playButton, h('div.time', slider, marks), at,
      h('div.toggle', { role: 'group', 'aria-label': 'Sound' }, dubButton, origButton)));
  show(0);
  open(0, 0);
  return {
    el,
    destroy() {
      dead = true;
      for (const v of videos) {
        v.pause();
        v.removeAttribute('src');
        v.load();
      }
    },
  };
}
