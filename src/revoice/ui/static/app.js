// ReVoice in the browser. Each screen is a function returning {el, destroy}; the address after #
// decides which one shows, so Back, reload and closing the window all work while a dub runs.
import { act, api, bytes, clock, confirmBox, fill, get, h, playSound, post, q, span, stopSound, toast }
  from './lib.js';
import { costs, dollars, helpScreen } from './help.js';
import { player } from './player.js';

const view = document.getElementById('view');
let current = null;
let system = null;

const go = (hash) => { location.hash = hash; };
const remember = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } };
const recall = (k) => { try { return localStorage.getItem(k); } catch { return null; } };

/** Call fn now and then again and again until stopped, never overlapping. */
function poll(fn, every) {
  let timer;
  let stopped = false;
  const tick = async () => {
    try { await fn(); } catch (e) { if (e.status) console.warn(e); }
    if (!stopped) timer = setTimeout(tick, every);
  };
  tick();
  return () => { stopped = true; clearTimeout(timer); };
}

/** A tick box with an explanation; the choice is remembered on this computer. */
function tick(key, title, about, standard = false) {
  const box = h('input', { type: 'checkbox', id: key, onchange: () => remember(key, box.checked ? '1' : '0') });
  box.checked = (recall(key) ?? (standard ? '1' : '0')) === '1';
  return { box, el: h('label.check', box, h('span', h('b', title), h('span.muted.small', about))) };
}
const checkFirst = () => tick('check-first', 'Let me read the lines before they are recorded',
  'The dub stops after translating. Correcting lines then costs nothing.');

async function loadSystem(to) {
  system = await get(`system?to=${q(to)}`);
  const names = { cuda: 'NVIDIA GPU', mps: 'Apple GPU', cpu: 'no graphics card' };
  document.getElementById('device').textContent =
    system.device ? `This computer · ${names[system.device] || system.device}` : 'This computer';
  return system;
}

// ---- Start -------------------------------------------------------------------------------------

function startScreen() {
  let file = null;
  let to = recall('to') || 'nl';
  let gone = false;
  let copying = false;       // a dropped film is on its way in

  const fileBox = h('div');
  const langSelect = h('select.big', {
    id: 'lang', onchange: () => { to = langSelect.value; remember('to', to); refresh(); },
  });
  const servicesBox = h('fieldset.services');
  /** The service a step uses: the person's own pick while it works, else the one ReVoice suggests. */
  const picked = (s) => {
    const ready = (name) => s.options.find((o) => o.name === name && !o.problem);
    return ready(recall(`use-${s.stage}`)) || ready(s.default);
  };
  const setupBox = h('div');
  const button = h('button.primary.big', { onclick: act(() => start(false)) }, 'Dub');
  const under = h('p.muted.small');
  under.style.textAlign = 'center';
  under.style.marginTop = '-12px';

  const price = h('p.muted.small', { id: 'price' });
  price.style.textAlign = 'center';

  const from = h('select', { id: 'from' });
  const loudness = h('select', { id: 'loudness' },
    [['match', 'Same as the original'], ['home', 'Louder, for laptops and TVs'],
      ['web', 'Loud, for web clips'], ['ebu', 'European broadcast (EBU R128)'],
      ['atsc', 'US broadcast (ATSC A/85)']].map(([v, t]) => h('option', { value: v }, t)));
  const output = h('input', { type: 'text', id: 'output', spellcheck: false });
  const paidMinutes = h('input', { type: 'number', id: 'paid', min: 1, step: 1, value: recall('paid-minutes') || 20, onchange: () => { remember('paid-minutes', paidMinutes.value); paint(); } });
  let subs = null;           // the picked .srt: path, name, language
  const subsName = h('span.muted.small.grow', { id: 'subs' });
  const setSubs = (found) => {
    subs = found;
    subsName.textContent = !subs ? 'Found automatically'
      : `${subs.name} (${subs.language || 'language not recognised'})`;
  };
  setSubs(null);
  const chooseSubs = () => pickFile('subs', subs ? subs.path : file ? file.path : recall('folder'), async (f) => {
    try { setSubs(await get(`subtitles?path=${q(f.path)}`)); } catch (e) { toast(e.message); }
    if (!gone) paint();
  });
  const field = (id, label, control) => h('div.stack.tight', h('label', { htmlFor: id }, label), control);
  const paidField = field('paid', 'Minutes of the film for AudioShake, at most', paidMinutes);
  const first = checkFirst();
  const keepOriginal = tick('keep-original', 'Keep the original sound as a second track', 'So you can switch between the two while watching.', true);
  const pick = (id, options, standard) => {
    const s = h('select', { id, onchange: () => remember(id, s.value) }, options.map(([v, t]) => h('option', { value: v }, t)));
    s.value = recall(id) || standard;
    if (!s.value) s.value = standard;
    return s;
  };
  const speed = pick('speed', [['1.1', 'At most 10% faster'], ['1.2', 'At most 20% faster (usual)'], ['1.3', 'At most 30% faster']], '1.2');
  const echo = pick('echo', [['match', 'Like the original scene (usual)'], ['less', 'Less than the original'], ['none', 'None']], 'match');
  const device = pick('use-device', [['auto', 'Graphics card, if there is one'], ['cpu', 'Processor only (very slow)']], 'auto');
  const advanced = h('details', h('summary', 'Advanced options (all optional)'), h('div.grid',
    field('from', 'Original language', from),
    field('loudness', 'Loudness', loudness),
    h('div.stack.tight', h('label', 'Extra subtitles as a translation hint'), h('div.row',
      h('button', { onclick: chooseSubs }, 'Choose .srt file'), subsName)),
    paidField, field('speed', 'Speaking faster to fit the time', speed),
    field('echo', 'Echo on the new voices', echo), field('use-device', 'Work with', device), field('output', 'Save the new file as', output)), keepOriginal.el);

  // Only a part of the film: checked by the server, which knows how long the film is.
  const time = (id, placeholder) => h('input', {
    type: 'text', id, placeholder, spellcheck: false, autocomplete: 'off', onchange: () => checkPart(),
  });
  const startAt = time('start', '0:00');
  const length = time('length', 'to the end');
  const partError = h('p.small.bad', { role: 'alert' });
  partError.hidden = true;
  const partBox = h('details', h('summary', 'Dub only a part'), h('div.stack.tight', h('div.grid',
    field('start', 'Start at', startAt), field('length', 'Length', length)),
  h('p.muted.small', 'Write times like 1:02:30 or 2:00. The new file holds only this part.'), partError));
  partBox.hidden = true;
  const part = () => `&start=${q(startAt.value.trim())}&length=${q(length.value.trim())}`;
  async function checkPart() {
    if (!file) return;
    const asked = part();
    let error = '';
    try {
      const found = await get(`probe?path=${q(file.path)}&to=${to}${asked}`);
      if (gone || asked !== part()) return;
      file = found;
      output.placeholder = file.output;
    } catch (e) { error = e.message; }
    if (asked !== part()) return;
    partError.textContent = error;
    partError.hidden = !error;
    paint();
  }

  function paintFile() {
    if (copying) return;     // the progress bar is there
    if (!file) {
      fill(fileBox, h('div.drop.empty', h('b', 'Drop a video here'),
        h('button', { onclick: choose }, 'Choose a file')));
      return;
    }
    const facts = [span(file.duration)];
    if (file.language) facts.push(file.language);
    if (file.channels > 2) facts.push('surround sound');
    const lang = langName();
    facts.push(file.hints ? `${lang} subtitles found, used as hints`
      : file.subtitles.length ? `${file.subtitles.join(', ')} subtitles found` : 'no subtitles found');
    fill(fileBox, h('div.drop', h('div.row', h('div.grow', h('b', file.name),
      h('div.muted.small', facts.join(' · '))), h('button', { onclick: choose }, 'Change file'))));
  }

  const langName = () => system.languages.find((l) => l.code === to).name;

  function paint() {
    if (!system) return;
    const option = (l) => h('option', { value: l.code },
      l.native === l.name ? l.name : `${l.native} (${l.name})`);
    if (!langSelect.options.length) {
      fill(langSelect,
        h('optgroup', { label: 'Ready' }, system.languages.filter((l) => l.ready).map(option)),
        h('optgroup', { label: 'Coming next (less tested)' },
          system.languages.filter((l) => !l.ready).map(option)));
      if (!system.languages.some((l) => l.code === to)) to = 'nl';
      langSelect.value = to;
      fill(from, h('option', { value: '' }, 'Detect automatically'), system.languages.map(option));
    }
    const chosen = {};
    for (const s of system.services) chosen[s.stage] = picked(s);
    const focused = servicesBox.contains(document.activeElement) && document.activeElement.name;
    fill(servicesBox, h('legend', 'Who does what'), system.services.map((s) => h('div.service',
      { role: 'radiogroup', 'aria-label': s.label }, h('div.service-name', s.label),
      h('div.switch', s.options.map((o) => h('label', { className: o.problem ? 'off' : '' },
        h('input', {
          type: 'radio', name: s.stage, value: o.name, checked: chosen[s.stage] === o, disabled: Boolean(o.problem),
          onchange: () => { remember(`use-${s.stage}`, o.name); paint(); },
        }), h('b', o.title), h('span', o.problem || o.about)))))),
    system.services.some((s) => s.options.some((o) => o.problem))
      ? h('p.muted.small', 'Add keys and install engines in ', h('a', { href: '#/settings' }, 'Settings'), '.') : null);
    paidField.hidden = chosen.separator?.name !== 'mixed';
    if (focused) servicesBox.querySelector(`input[name="${focused}"]:checked`)?.focus();

    const needs = [];
    if (!system.ffmpeg) {
      needs.push(['ffmpeg is missing. ReVoice needs it to read and write video. ',
        h('a', { href: 'https://ffmpeg.org/download.html', target: '_blank', rel: 'noopener' }, 'Get ffmpeg')]);
    }
    if (!chosen.voice) needs.push('No voice engine is installed yet, so there is nothing to speak the new lines.');
    // Without a translator the subtitles are the translation, so there must be some.
    // A file whose language can't be told is taken at the person's word.
    const usable = subs && (!subs.code || subs.code === to);
    const stuck = file && chosen.translator?.name === 'hints' && !file.hints && !usable;
    if (stuck) {
      const why = subs ? `${subs.name} is in ${subs.language}, so it still has to be translated into ${langName()}.`
        : `This film still has to be translated into ${langName()}.`;
      needs.push([`${why} Add a Claude API key in `, h('a', { href: '#/settings' }, 'Settings'),
        `, or use subtitles that are already in ${langName()}: `,
        h('button', { onclick: chooseSubs }, 'Choose .srt file')]);
    }
    const settings = h('a', { href: '#/settings' }, 'Set this up');
    const notes = [...needs, ...Object.values(chosen).flatMap((o) => o?.notes || []).filter((n) => !(stuck && n.startsWith('Subtitles are used')))];
    fill(setupBox, notes.length ? h('ul.notes', notes.map((n) => h('li', n)),
      h('li', settings)) : null);
    setupBox.hidden = !notes.length;

    partBox.hidden = !file;
    button.disabled = !file || copying || needs.length > 0 || !partError.hidden;
    button.textContent = `Dub into ${langName()}`;
    const rates = system.paces.filter((p) => system.services.every((s) => p.engines[s.stage] === chosen[s.stage]?.name))
      .map((p) => p.pace).sort((a, b) => a - b);
    const takes = file && rates.length ? `About ${span(file.dubbed * rates[rates.length >> 1])} · ` : '';
    const paid = file ? costs(Object.fromEntries(Object.entries(chosen).map(([k, v]) => [k, v?.name])),
      file.dubbed, Number(paidMinutes.value) || 20) : [];
    price.textContent = paid.length ? `Costs: ${paid.map(([who, n]) => `${who} ${n === null ? 'credits' : dollars(n)}`).join(', ')}. An estimate.` : '';
    under.textContent = copying ? 'You can dub once the film is copied'
      : !file ? 'Choose a video first'
        : needs.length ? 'Not ready yet: see the note above the button'
          : !partError.hidden ? 'Not ready yet: check the times under "Dub only a part"'
            : `${takes}You can close this page while it runs`;
    paintFile();
  }

  async function refresh() {
    try {
      await loadSystem(to);
      if (file) await setFile(file.path);
    } catch (e) { toast(e.message); }
    if (!gone) paint();
  }

  /** Another film is coming: forget what belonged to the last one. Subtitles picked before there was
   * a film, while this one is copied in, or with its name, are meant for it and stay. */
  function newFilm(name) {
    startAt.value = length.value = output.value = '';
    partError.hidden = true;
    if (file && subs && !subs.name.startsWith(name.replace(/\.[^.]*$/, ''))) setSubs(null);
    file = null;
  }

  async function setFile(path) {
    file = await get(`probe?path=${q(path)}&to=${to}${partError.hidden ? part() : ''}`);
    output.placeholder = file.output;
    paint();
  }

  const choose = () => pickFile('video', recall('folder'), async (f, folder) => {
    remember('folder', folder);
    newFilm(f.name);
    try { await setFile(f.path); } catch (e) { toast(e.message); paint(); }
  });

  async function start(fresh) {
    const options = {
      ...Object.fromEntries(system.services.filter(picked).map((s) => [s.stage, picked(s).name])),
      source_lang: from.value, loudness: loudness.value, output: output.value.trim(),
      audioshake_minutes: Number(paidMinutes.value) || 20, max_speedup: Number(speed.value), echo: echo.value,
      device: device.value, keep_original_audio: keepOriginal.box.checked,
      subs: subs ? [subs.path] : [], start: startAt.value.trim(), length: length.value.trim(),
    };
    try {
      const { id } = await post('jobs', { path: file.path, to, options, fresh, check: first.box.checked });
      go(`/dub/${id}`);
    } catch (e) {
      if (e.status !== 409 || !e.data.id) throw e;
      if (e.data.status === 'running') return go(`/dub/${e.data.id}`);
      const done = e.data.status === 'done';
      const again = await confirmBox(`You already ${done ? 'dubbed' : 'started'} this file`,
        done ? 'Dub it again from the start? This replaces the earlier dub, including your edits.'
          : 'Start again from the beginning? You can also open it and continue where it stopped.',
        'Start again', done ? 'Open the dub' : 'Open it');
      if (again) await start(true);
      else go(`/dub/${e.data.id}`);
    }
  }

  // ---- dropping a file
  const over = (e) => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    fileBox.firstChild?.classList.add('over');
  };
  const leave = () => fileBox.firstChild?.classList.remove('over');
  const drop = async (e) => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    leave();
    if (copying) return;
    const f = e.dataTransfer.files[0];
    try {
      let { path } = await post('locate', { name: f.name, size: f.size });
      newFilm(f.name);
      if (!path) {
        copying = true;
        const copy = copyIn(f);
        paint();
        try { path = await copy; } finally { copying = false; }
      }
      if (path && !gone) await setFile(path);
      else if (!gone) paint();
    } catch (err) {
      toast(err.message);
      if (!gone) paint();
    }
  };
  function copyIn(f) {
    // The page can't see where the file came from and it is in none of the usual folders.
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      const bar = h('progress', { max: 1, value: 0, 'aria-label': 'Copying' });
      fill(fileBox, h('div.drop.stack.mid', h('div', h('b', f.name),
        h('div.muted.small', 'Copying the file into ReVoice. Choosing it with the button instead '
          + 'skips this step and saves the dub next to the original.')), bar,
      h('div', h('button', { onclick: () => x.abort() }, 'Stop'))));
      x.upload.onprogress = (e) => { bar.value = e.loaded / e.total; };
      x.onload = () => {
        const data = JSON.parse(x.responseText || '{}');
        if (x.status === 200) resolve(data.path);
        else reject(new Error(data.error || 'Copying failed.'));
      };
      x.onerror = () => reject(new Error('Copying failed. Use Choose a file instead.'));
      x.onabort = () => resolve(null);
      x.open('POST', `/api/upload?name=${q(f.name)}`);
      x.send(f);
    });
  }
  document.addEventListener('dragover', over);
  document.addEventListener('dragleave', leave);
  document.addEventListener('drop', drop);

  const el = h('div.stack.narrow',
    h('div', h('h1', 'Dub a video'), h('p.muted', 'Pick a file and a language. ReVoice keeps every '
      + 'actor’s own voice and writes a new file next to the original.')),
    fileBox, partBox, h('div.stack.tight', h('label', { htmlFor: 'lang' }, 'Dub into'), langSelect),
    servicesBox, setupBox, first.el, price, button, under, advanced);
  button.disabled = true;
  refresh();
  return {
    el,
    destroy() {
      gone = true;
      document.removeEventListener('dragover', over);
      document.removeEventListener('dragleave', leave);
      document.removeEventListener('drop', drop);
    },
  };
}

/** Browse this computer's folders. The browser's own file window would hide where the file is. */
function pickFile(kind, startAt, done) {
  const icon = (d) => {
    const t = document.createElement('template');
    t.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="${d}"/></svg>`;
    return t.content.firstChild;
  };
  const folderIcon = 'M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z';
  const fileIcon = 'M6 3h8l4 4v14H6zM14 3v4h4';
  const list = h('div.files');
  const places = h('div.row.places');
  const path = h('input', {
    type: 'text', 'aria-label': 'Folder', spellcheck: false,
    onkeydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); open(path.value); } },
  });
  async function open(where) {
    let data;
    try {
      data = await get(`files?kind=${kind}${where ? `&path=${q(where)}` : ''}`);
    } catch (e) {
      if (where && !path.value) return open('');       // the remembered folder is gone
      return toast(e.message);
    }
    path.value = data.path;
    fill(places, data.places.map((p) => h('button', { onclick: () => open(p.path) }, p.name)));
    const rows = [];
    if (data.parent) rows.push(h('button', { onclick: () => open(data.parent) }, icon(folderIcon), 'Up one folder'));
    for (const d of data.dirs) {
      rows.push(h('button', { onclick: () => open(d.path) }, icon(folderIcon), h('span', d.name)));
    }
    for (const f of data.files) {
      rows.push(h('button', { onclick: () => { d.close(); done(f, data.path); } }, icon(fileIcon),
        h('b', f.name), h('span.size', bytes(f.size))));
    }
    if (!data.files.length) {
      rows.push(h('p.muted.small', kind === 'subs' ? 'No .srt files in this folder.' : 'No videos in this folder.'));
      rows.at(-1).style.padding = '14px 16px';
    }
    fill(list, rows);
    list.scrollTop = 0;
  }
  const d = h('dialog', { onclose: () => d.remove() },
    h('div.row.between', h('h2', kind === 'subs' ? 'Choose subtitles' : 'Choose a video'),
      h('button', { onclick: () => d.close() }, 'Close')), places, path, list);
  document.body.append(d);
  d.showModal();
  open(startAt || '');
}

// ---- one dub: Working or Done ------------------------------------------------------------------

function dubScreen(id) {
  const el = h('div');
  let shown = null;         // which layout is up: working | stopped | done
  let part = null;
  let stop = () => {};

  async function refresh() {
    let job;
    try {
      job = await get(`jobs/${id}`);
    } catch (e) {
      if (e.status !== 404) throw e;
      stop();
      fill(el, h('div.stack.narrow', h('h1', 'This dub no longer exists'), h('a', { href: '#/jobs' }, 'All dubs')));
      return;
    }
    const kind = job.busy ? 'busy' : job.status === 'done' ? 'done'
      : ['running', 'pausing', 'queued'].includes(job.status) ? 'working' : 'stopped';
    if (kind !== shown) {
      part?.destroy?.();
      shown = kind;
      part = { done: donePart, working: workingPart, stopped: stoppedPart, busy: busyPart }[kind](job, restart);
      fill(el, part.el);
    }
    part.update?.(job);
    if (kind !== 'working' && kind !== 'busy') stop();
  }
  const restart = () => {
    stop();
    shown = null;
    stop = poll(refresh, 1000);
  };
  restart();
  return { el, destroy() { stop(); part?.destroy?.(); stopSound(); } };
}

const cancelDub = (job) => act(async () => {
  if (await confirmBox('Cancel this dub?', 'The work done so far is thrown away. The original film is not touched.',
    'Cancel the dub', 'Keep it')) {
    await api('DELETE', `jobs/${job.id}`);
    go('/');
  }
});

function workingPart(first) {
  const heading = h('h1');
  const sub = h('p.muted');
  const bar = h('progress', { max: 1, 'aria-label': 'Overall progress' });
  const steps = h('ol.steps');
  const warnings = h('div');
  const heard = h('div.stack.mid');
  const pause = h('button', {
    onclick: act(async () => { await post(`jobs/${first.id}/pause`); }),
  }, 'Pause');
  let lineKey = '';
  let warned = 0;

  function update(job) {
    const p = job.progress;
    if (job.status === 'queued') {
      heading.textContent = 'Waiting for its turn';
      sub.textContent = job.ahead > 1 ? `${job.ahead - 1} other in line before this one` : 'Starts when the current dub has finished';
      bar.hidden = true;
      return;
    }
    if (!p) return;
    bar.hidden = false;
    bar.value = p.overall;
    const pct = Math.floor(p.overall * 100);
    heading.textContent = job.status === 'pausing' ? 'Pausing …' : `Dubbing … ${pct}%`;
    const begun = new Date(p.started * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    sub.textContent = job.status === 'pausing' ? 'Finishing the current bit, so nothing is lost'
      : `${p.eta ? `About ${span(p.eta)} left` : 'Working out how long this takes'} · started ${begun}`;
    pause.disabled = job.status === 'pausing';
    fill(steps, p.steps.map((s) => h(`li.${s.state}`,
      h('span.dot', { 'aria-hidden': 'true' }, s.state === 'done' ? '✓' : ''),
      h('div.grow', h('b', s.label), s.note ? h('div.muted.small', s.note) : null),
      s.state === 'active' && s.fraction > 0 ? h('span.muted.small', `${Math.floor(s.fraction * 100)}%`) : null,
      s.seconds >= 1 ? h('span.mono.muted', span(s.seconds)) : null)));
    if (job.warnings.length !== warned) {       // rebuilding would close it under the reader
      warned = job.warnings.length;
      const open = warnings.firstChild?.open;
      fill(warnings, h('details', { open }, h('summary', `Notes (${warned})`),
        h('ul.notes', job.warnings.map((w) => h('li', w)))));
    }
    // Rebuild only when there is a new line, so a button doesn't vanish under the pointer.
    const key = p.lines.map((l) => l.id).join();
    if (key !== lineKey) {
      lineKey = key;
      fill(heard, p.lines.map((l) => {
        const b = h('button.round', {
          'aria-label': `Play the line: ${l.text}`,
          onclick: () => playSound(`/api/jobs/${job.id}/lines/${q(l.id)}/dub.wav?v=${q(l.path)}`, b),
        }, '▶');
        return h('div.said', b, h('div', h('div.muted.small', `${l.speaker} · ${clock(l.start)}`), l.text));
      }));
    }
    if (!p.lines.length) fill(heard, h('p.muted.small', 'New lines appear here as soon as they are recorded.'));
  }

  const el = h('div.split', h('div.stack',
    h('div', h('div.muted.small', `${first.name} → ${first.target_name}`), heading, sub),
    bar, steps, warnings, h('div.row', pause, h('button.plain', { onclick: cancelDub(first) }, 'Cancel'))),
  h('aside.panel.stack.mid', h('h2', 'Listen while it works'), heard,
    h('p.muted.small', 'You can close this page. If the computer sleeps or ReVoice stops, the dub '
      + 'continues from where it was.')));
  return { el, update };
}

function busyPart(job) {
  return {
    el: h('div.stack.narrow',
      h('div', h('div.muted.small', `${job.name} → ${job.target_name}`), h('h1', 'Being worked on outside the app')),
      h('p', 'A command in another window, or an agent such as Claude, is working on this dub. '
        + 'Pause it there if you want it to stop. This page changes by itself when it is done.')),
  };
}

function stoppedPart(job, restart) {
  const failed = job.status === 'failed';
  const refused = job.refused.length;
  const read = (cls, text) => h(`a.button${cls}`, { href: `#/dub/${job.id}/review` }, text);
  const again = h(job.check || refused ? 'button' : 'button.primary', {
    onclick: act(async () => { await post(`jobs/${job.id}/resume`); restart(); }),
  }, failed ? 'Try again' : job.check ? 'Record the voices' : 'Continue');
  return {
    el: h('div.stack.narrow',
      h('div', h('div.muted.small', `${job.name} → ${job.target_name}`),
        h('h1', job.check ? 'The lines are ready to read' : refused ? `${job.error.split(' ')[0]} refuses some lines` : failed ? 'This dub ran into a problem'
          : job.credits ? `Paused: ${job.credits.service} has no credits left` : 'Paused')),
      job.outside ? h('p.notes.small', 'This dub was last worked on outside the app. If an agent such as Claude is doing it, '
        + 'ask the agent to go on instead of continuing here: it may still be correcting lines.') : null,
      job.check ? h('p', 'Check who says what, songs that should stay as they are, and lines that are cut off. '
        + 'Nothing is recorded yet, so changes cost nothing.') : null,
      failed ? h('p.panel.bad', job.error) : job.credits ? h('p', job.error) : job.check ? null : h('p.muted', 'Everything so far is saved. Continue whenever you like.'),
      refused ? h('p.muted.small', 'Give the harshest lines milder words, then try again. The same words are never sent twice.')
        : failed && !job.needs_setup ? h('p.muted.small', 'Finished steps are kept, so trying again continues from here.') : null,
      h('div.row', job.needs_setup ? h('a.button.primary', { href: '#/settings' }, 'Open settings') : null,
        job.credits?.url ? h('a.button', { href: job.credits.url, target: '_blank', rel: 'noopener' }, 'Add credits') : null,
        job.check ? read('.primary', 'Read the lines') : refused ? read('.primary', 'Change these lines') : null,
        again, job.lines_ready && !job.check && !refused ? read('', 'Read and change lines') : null,
        h('button.plain', { onclick: cancelDub(job) }, 'Cancel this dub')), againPart(job, restart)),
  };
}

/** Do a step again, with what that costs and what is lost. */
function againPart(job, restart) {
  const steps = [
    ['mix', 'Put the film together', 'Free. For another amount of echo, or when the new file is lost.'],
    ['voice', 'Record the voices', 'Lines whose words did not change keep their recording.'],
    ['translate', 'Translate', 'Everything is translated again. Your corrections are lost, and a paid voice records nearly all lines again.'],
    ['transcribe', 'Listen to the film', 'Everything from here on is made again, and paid again. Your corrections are lost.'],
    ['separate', 'Split voices from music', 'Everything from here on is made again, and paid again. Your corrections are lost.'],
  ].filter(([k]) => job.status === 'done' || k !== 'mix');
  const about = h('p.muted.small');
  const which = h('select', { 'aria-label': 'Step', onchange: () => show() }, steps.map(([k, t]) => h('option', { value: k }, t)));
  const echo = h('select', { 'aria-label': 'Echo on the new voices' }, [['match', 'Echo like the original scene'], ['less', 'Less echo than the original'], ['none', 'No echo']].map(([v, t]) => h('option', { value: v }, t)));
  echo.value = job.echo || 'match';
  const show = () => { about.textContent = steps.find(([k]) => k === which.value)[2]; };
  show();
  const run = act(async () => {
    const [step, title, text] = steps.find(([k]) => k === which.value);
    if (!await confirmBox(`${title} again?`, text, 'Do it again', 'Leave it')) return;
    await post(`jobs/${job.id}/redo`, { step, echo: echo.value, check: recall('check-first') === '1' });
    restart();
  });
  return h('details', h('summary', 'Do a step again'), h('div.stack.mid', h('div.row', h('div.grow', which), h('div.grow', echo),
    h('button', { onclick: run }, 'Do it again')), about));
}

function donePart(job, restart) {
  const film = job.mix ? player(job) : null;
  const update = act(async () => { await post(`jobs/${job.id}/update`); restart(); });
  const number = (n, label, cls = '') => h('div', h(`b${cls}`, n.toLocaleString()), h('span.muted.small', label));
  const name = (job.output || job.name).split(/[\\/]/).pop();

  function chip(v) {
    const b = h('button', { title: 'Rename', onclick: edit }, h('em', v.name.slice(0, 1).toUpperCase()), v.name);
    function edit() {
      let finished = false;
      const input = h('input', {
        type: 'text', value: v.name, 'aria-label': `New name for ${v.name}`, maxLength: 60,
        onkeydown: (e) => {
          if (e.key === 'Enter') save();
          if (e.key === 'Escape') { finished = true; input.replaceWith(b); b.focus(); }
        },
        onblur: () => save(),
      });
      async function save() {
        if (finished) return;
        finished = true;
        const value = input.value.trim();
        try {
          if (value && value !== v.name) {
            await post(`jobs/${job.id}/voices`, { id: v.id, name: value });
            v.name = value;
          }
        } catch (e) { toast(e.message); }
        input.replaceWith(chip(v));
      }
      b.replaceWith(input);
      input.select();
    }
    return b;
  }

  function nextPart() {
    const n = job.next || {};
    if (n.id) {
      return h('div.panel.stack.mid', h('h2', 'Next part'), h('p.muted.small', 'The next part of this film carries on from this one. Its file holds all parts so far.'),
        h('div', h('a.button', { href: `#/dub/${n.id}` }, 'Open the next part')));
    }
    if (n.start === undefined) return null;
    const length = h('input', { type: 'text', placeholder: 'to the end', 'aria-label': 'How much of the film', size: 10 });
    const first = checkFirst();
    const run = act(async () => {
      const { id } = await post(`jobs/${job.id}/continue`, { length: length.value.trim(), check: first.box.checked });
      go(`#/dub/${id}`);
    });
    return h('div.panel.stack.mid', h('h2', 'Dub the next part'),
      h('p.muted.small', `Carries on at ${n.at}, between two lines, with the same voices and services. ${span(n.left)} of the film left. `
        + 'What is done stays as it is, and the new file holds all parts so far.'), first.el,
      h('div.row', h('label.row', 'Length', length), h('button.primary', { onclick: run }, 'Dub the next part')));
  }

  const sizes = [job.parts > 1 ? `${job.parts} parts in one film` : null, `${job.target_name} dub as the default sound`, 'original sound kept', `${job.target_name} subtitles included`].filter(Boolean);
  return {
    el: h('div.stack',
      h('div.row.between',
        h('div.grow', h('div.good.small', job.seconds ? `Done in ${span(job.seconds)}` : 'Done'),
          h('h1', name), h('p.muted.small', sizes.join(' · '))),
        h('div.row',
          job.edited ? h('button.primary', { onclick: update }, 'Update file') : null,
          job.uploaded ? h('a.button', { href: `/api/jobs/${job.id}/download` }, 'Download') : null,
          h('button', { onclick: act(() => post(`jobs/${job.id}/reveal`)) }, 'Show in folder'))),
      job.edited ? h('p.notes.small', 'You re-recorded lines that are not in the file yet. Press Update file to add them.') : null,
      job.output_exists ? null : h('p.notes.small', `The new file is no longer at ${job.output}.`),
      film?.el,
      h('div.panel.row.between', h('div.grow', h('b', 'Hear something wrong?'),
        h('div.muted.small', `Change the words or the voice of a line and record it again.${job.flagged
          ? ` ${job.flagged} ${job.flagged === 1 ? 'line is' : 'lines are'} worth a listen.` : ''}`)),
      h('a.button.big.primary', { href: `#/dub/${job.id}/review` }, 'Edit the lines')),
      h('div.grid',
        h('div.panel.stack.mid', h('h2', 'Quality check'), h('div.numbers',
          number(job.dubbed, 'lines dubbed'), number(job.fit, 'fit their timing', '.good'),
          number(job.flagged, 'worth a listen', job.flagged ? '.warn' : '')),
        job.flagged ? h('p.muted.small', 'Orange marks on the timeline are lines that are spoken fast, run '
          + 'long or were not translated. The file is ready to watch as it is.') : null),
        h('div.panel.stack.mid', h('h2', `Voices (${job.voices.length})`),
          h('div.voices', job.voices.map(chip)),
          h('p.muted.small', 'Click a name to change it. You can give a line another voice in Review.'))),
      nextPart(),
      job.warnings.length ? h('details', h('summary', `Notes from this dub (${job.warnings.length})`),
        h('ul.notes', job.warnings.map((w) => h('li', w)))) : null,
      againPart(job, restart)),
    destroy: () => film?.destroy(),
  };
}

// ---- Review ------------------------------------------------------------------------------------

const FLAGS = { rushed: 'spoken fast', overrun: 'runs long', untranslated: 'not translated', unclear: 'maybe unclear' };
const flagOf = (l) => (l.flags[0] ? FLAGS[l.flags[0].split(':')[0]] || l.flags[0] : null);
const wordCount = (t) => (t.match(/[\p{L}\p{N}_]+/gu) || []).length;

function reviewScreen(id) {
  let job;
  let data;
  let filter = 'flagged';
  let selected = null;
  let before = false;           // nothing is recorded yet: changes are only stored
  let typed = false;            // the editor holds text that is not recorded yet
  let gone = false;
  const pending = new Map();    // lines being recorded: id -> {since, draft}
  const drafts = new Map();     // what was typed for a line whose recording failed
  const el = h('div');
  const list = h('div.panel.lines');
  const editor = h('aside.panel.stack.mid.editor');
  const filters = h('div.toggle', { role: 'group', 'aria-label': 'Show' });
  const updateButton = h('button.primary', {
    onclick: act(async () => { await post(`jobs/${id}/update`); go(`/dub/${id}`); }),
  }, 'Update file');
  const recordAll = h('button.primary', {
    onclick: act(async () => {
      if (typed && !await confirmBox('Record the voices?', 'What you typed in the open line is not saved yet.', 'Record', 'Keep typing')) return;
      await post(`jobs/${id}/resume`);
      go(`/dub/${id}`);
    }),
  }, 'Record the voices');
  const people = h('details', h('summary', 'Who is who'));

  const shown = {
    refused: (l) => job.refused.includes(l.id),
    flagged: (l) => l.flags.length > 0, all: () => true, edited: (l) => l.edited,
  };
  const kept = (l) => l.kind !== 'speech' || !l.translation;

  function paintList() {
    const count = (f) => data.lines.filter(shown[f]).length;
    fill(filters, [job.refused.length ? ['refused', 'Refused'] : null, before ? null : ['flagged', 'Worth a listen'],
      ['all', 'All'], ['edited', 'Edited']].filter(Boolean).map(([f, t]) =>
      h('button', {
        'aria-pressed': f === filter,
        onclick: () => { filter = f; paintList(); },
      }, `${t} (${count(f).toLocaleString()})`)));
    updateButton.disabled = !data.edited || pending.size > 0;
    updateButton.title = pending.size ? 'Wait until the line is recorded' : '';
    const lines = data.lines.filter((l) => shown[filter](l) || pending.has(l.id));
    const top = list.scrollTop;
    fill(list, lines.length ? lines.map(row) : h('p.muted', filter === 'edited'
      ? 'You have not changed any lines yet.' : 'Nothing left to check. Enjoy the film.'));
    if (!lines.length) list.firstChild.style.padding = '20px';
    list.scrollTop = top;
  }
  function row(l) {
    const flag = flagOf(l);
    const busy = pending.get(l.id);
    return h('button', {
      'aria-current': l.id === selected ? 'true' : null, 'data-line': l.id, onclick: () => select(l.id),
    }, h('span.mono.muted', clock(l.start)), h('b.small', data.speakers[l.speaker] || l.speaker),
    h('span.muted', l.text), h('span', busy?.draft ? busy.draft.text : kept(l) ? h('i.muted', l.kind === 'song' ? 'original sound stays' : 'kept original') : l.translation),
    busy ? h('span.tag.warn', h('span.spin'), 'recording') : h(`span.tag${flag ? '.warn' : l.edited || !kept(l) ? '.good' : '.muted'}`, flag || (l.edited ? 'edited' : kept(l) || before ? '' : 'fits')));
  }

  /** Names, and the kind of voice, which decides who plays them until the voices are recorded. */
  function paintPeople() {
    const open = people.open;
    const save = (v, change) => async () => {
      try {
        await post(`jobs/${id}/correct`, { speakers: [{ id: v.id, ...change() }] });
        data = await get(`jobs/${id}/lines`);
        paintList();
        if (!typed) paintEditor();
      } catch (e) { toast(e.message); }
    };
    fill(people, h('summary', `Who is who (${data.voices.length})`), h('div.stack.mid',
      h('p.muted.small', before ? 'The kind of voice decides who plays a character, so set it before the voices are recorded.'
        : 'The kind of voice no longer has an effect: the voices are chosen.'),
      h('div.people', data.voices.map((v) => {
        const name = h('input', { type: 'text', value: v.name, maxLength: 60, 'aria-label': `Name of ${v.name}` });
        name.onchange = save(v, () => ({ name: name.value.trim() || v.name }));
        const kind = h('select', { 'aria-label': `Kind of voice of ${v.name}`, disabled: !before },
          [v.kind ? null : ['', 'Not known'], ['man', 'Man'], ['woman', 'Woman'], ['boy', 'Boy'], ['girl', 'Girl']]
            .filter(Boolean).map(([k, t]) => h('option', { value: k }, t)));
        kind.value = v.kind;
        kind.onchange = save(v, () => ({ kind: kind.value }));
        return [name, kind, h('span.muted.small', `${v.lines} ${v.lines === 1 ? 'line' : 'lines'}`)];
      }).flat())));
    people.open = open;
  }

  async function select(lineId) {
    if (lineId === selected) return;
    if (typed && !await confirmBox('Leave this line?', 'What you typed is not recorded yet.', 'Leave it', 'Keep typing')) return;
    selected = lineId;
    paintList();
    paintEditor();
    if (editor.getBoundingClientRect().top > innerHeight) editor.scrollIntoView({ block: 'start' });
  }

  /** Show the lines that another page, or this one before a reload, is having recorded. */
  function noticeRecordings() {
    for (const l of data.lines) {
      if (l.recording !== null && !pending.has(l.id)) pending.set(l.id, { since: Date.now() - l.recording * 1000 });
      else if (l.recording === null && pending.has(l.id) && !pending.get(l.id).draft) pending.delete(l.id);
    }
  }
  const timer = setInterval(async () => {
    for (const s of editor.querySelectorAll('[data-since]')) s.textContent = span((Date.now() - s.dataset.since) / 1000);
    if (![...pending.values()].some((p) => !p.draft)) return;       // this page hears from its own
    const before = pending.size;
    try { data = await get(`jobs/${id}/lines`); } catch { return; }
    noticeRecordings();
    if (gone || pending.size === before) return;
    paintList();
    if (!typed) paintEditor();
  }, 1000);

  function paintEditor() {
    stopSound();
    typed = false;
    const l = data.lines.find((x) => x.id === selected);
    if (!l) {
      fill(editor, h('p.muted', before ? 'Pick a line to change its words or who says it.' : 'Pick a line to hear it, change the words or record it again.'));
      return;
    }
    const text = h('textarea', { id: 'line-text', rows: 3, value: l.translation, oninput: () => { typed = true; fit(); } });
    const fits = h('span.small', { 'aria-live': 'polite' });
    const seconds = (t) => wordCount(t) / l.wps;
    const verdict = (t) => (seconds(t) <= l.budget * 1.05 ? ['good', 'should fit'] : ['warn', 'probably too long']);
    function fit() {
      if (!text.value.trim()) { fits.textContent = ''; return; }
      const [cls, words] = verdict(text.value);
      fits.className = `small ${cls}`;
      fits.textContent = `About ${seconds(text.value).toFixed(1)} s of ${l.budget.toFixed(1)} s: ${words}`;
    }
    const someone = h('input', { type: 'text', id: 'line-someone', maxLength: 60, placeholder: 'Name of the character', 'aria-label': 'Name of the new character' });
    someone.hidden = true;
    const voice = h('select', {
      id: 'line-voice',
      onchange: () => { typed = true; someone.hidden = voice.value !== '+'; if (!someone.hidden) someone.focus(); },
    }, Object.entries(data.speakers).map(([k, n]) => h('option', { value: k }, n)), h('option', { value: '+' }, 'Someone else …'));
    voice.value = l.speaker;
    const who = () => {
      if (voice.value !== '+') return { speaker: voice.value };
      if (!someone.value.trim()) throw new Error('Type the name of the character.');
      return { new_speaker: someone.value.trim() };
    };
    const delivery = h('input', { type: 'text', id: 'line-delivery', value: l.delivery, maxLength: 200, placeholder: 'e.g. whispering, scared', oninput: () => { typed = true; } });
    const emotion = h('select', { id: 'line-emotion', onchange: () => { typed = true; } },
      [['original', 'As original'], ['calmer', 'Calmer'], ['stronger', 'Stronger']]
        .map(([v, t]) => h('option', { value: v }, t)));
    emotion.value = l.emotion;
    const original = h('button', {
      onclick: () => playSound(`/api/jobs/${id}/lines/${q(l.id)}/original.wav`, original),
    }, '▶ Original');
    const dub = h('button', {
      disabled: !l.take, onclick: () => playSound(`/api/jobs/${id}/lines/${q(l.id)}/dub.wav?v=${l.take}`, dub),
    }, '▶ Dub');
    original.style.flex = dub.style.flex = '1';
    const status = h('p.muted.small', { role: 'status' }, before ? 'Nothing is recorded yet, so changes are free.' : 'Only this line is recorded again. Press Update file when you have finished.');
    const correct = async (change) => {
      const mine = l.id;
      await post(`jobs/${id}/correct`, { lines: [{ id: mine, ...change }] });
      await reload();
      paintPeople();
      if (selected === mine) paintEditor();
    };
    const save = h('button.primary', {
      onclick: act(async () => {
        const w = who();
        await correct({ text: text.value, speaker: w.new_speaker || w.speaker, emotion: emotion.value, delivery: delivery.value.trim(), kind: 'speech' });
        toast('Saved.');
      }),
    }, 'Save this line');
    const busy = pending.get(l.id);
    const draft = busy?.draft || drafts.get(l.id);
    if (draft) {
      text.value = draft.text;
      emotion.value = draft.emotion;
      delivery.value = draft.delivery;
      voice.value = draft.new_speaker ? '+' : draft.speaker;
      someone.value = draft.new_speaker || '';
      someone.hidden = !draft.new_speaker;
      typed = !busy;
    }
    const keep = h('button', { onclick: act(() => correct({ kind: 'song' })) }, 'Keep the original sound here');
    const record = h('button.primary', {
      onclick: act(async () => {
        const mine = l.id;
        const change = { text: text.value, ...who(), emotion: emotion.value, delivery: delivery.value };
        if (!change.text.trim()) throw new Error('Type what the character should say.');
        drafts.delete(mine);
        pending.set(mine, { since: Date.now(), draft: change });
        paintList();
        paintEditor();
        let problem = null;
        try {
          await post(`jobs/${id}/lines/${q(mine)}/record`, change);
        } catch (e) {
          problem = e;
          drafts.set(mine, change);         // nothing typed is lost
        }
        pending.delete(mine);
        const where = `The line at ${clock(l.start)}`;
        if (gone) return toast(problem ? `${where} was not recorded. ${problem.message}` : `${where} is recorded.`);
        const here = selected === mine;
        try { await reload(); } catch { paintList(); }
        if (!typed) paintPeople();
        if (here) paintEditor();
        if (problem) return toast(here ? problem.message : `${where} was not recorded. ${problem.message}`);
        if (here) editor.querySelector('[data-dub]').click();
        else toast(`${where} is recorded.`);
      }),
    }, l.translation ? 'Re-record this line' : 'Record this line');
    if (busy) {
      const time = h('span', { 'data-since': busy.since }, span((Date.now() - busy.since) / 1000));
      record.className = 'recording';
      fill(record, h('span.spin'), 'Recording …', time);
      status.textContent = 'Recording this line. It plays by itself when it is ready; the first one takes longest, while the voice '
        + 'engine starts. You can go on with another line meanwhile.';
    }
    dub.dataset.dub = '';
    const reasons = l.flags.map((f) => f.split(': ').pop());
    fill(editor,
      h('div.small.muted', `${clock(l.start)} · ${data.speakers[l.speaker] || l.speaker}`),
      reasons.length ? h('div.small.warn', reasons.join('; ')) : null,
      h('p.muted', `“${l.text}”`), h('div.row', original, before ? null : dub),
      h('div.stack.tight', h('label', { htmlFor: 'line-text' }, `${job.target_name} line`), text, fits),
      l.candidates.length ? h('div.stack.tight', h('div.small.muted', 'Other wordings'),
        l.candidates.map((c) => {
          const [cls, words] = verdict(c);
          return h('button.pick', { onclick: () => { text.value = c; typed = true; fit(); } }, h('span', c), h(`span.${cls}`, words));
        })) : null,
      h('div.two', h('div', h('label.small', { htmlFor: 'line-voice' }, 'Voice'), voice),
        h('div', h('label.small', { htmlFor: 'line-emotion' }, 'Emotion'), emotion)),
      someone,
      h('div', h('label.small', { htmlFor: 'line-delivery' }, 'How it is played, in English (only for ElevenLabs)'), delivery),
      before ? save : record, kept(l) ? null : keep,
      l.flags.length && !before ? h('button', {
        onclick: act(async () => {
          const at = data.lines.filter(shown.flagged).findIndex((x) => x.id === l.id);
          await post(`jobs/${id}/lines/${q(l.id)}/approve`);
          await reload();
          const rest = data.lines.filter(shown.flagged);
          selected = rest.length ? rest[Math.min(at, rest.length - 1)].id : null;
          paintList();
          paintEditor();
        }),
      }, l.take ? 'Sounds fine, next' : 'Keep the original voice, next') : null,
      status);
    if (busy) for (const c of editor.querySelectorAll('button, input, select, textarea')) if (c !== original) c.disabled = true;
    fit();
  }

  async function reload() {
    data = await get(`jobs/${id}/lines`);
    noticeRecordings();
    paintList();
  }

  (async () => {
    try {
      job = await get(`jobs/${id}`);
      if (job.busy || (job.status !== 'done' && !job.lines_ready)) return go(`/dub/${id}`);
      before = job.status !== 'done';
      data = await get(`jobs/${id}/lines`);
      noticeRecordings();
    } catch (e) {
      return fill(el, h('div.stack.narrow', h('h1', 'This can’t be reviewed'), h('p.muted', e.message),
        h('a', { href: '#/jobs' }, 'All dubs')));
    }
    if (before || !data.lines.some(shown.flagged)) filter = job.refused.length ? 'refused' : 'all';
    selected = [...pending.keys()][0] ?? data.lines.find(shown[filter])?.id ?? null;
    fill(el, h('div.stack', h('div.row.between',
      h('div', h('a.small.muted', { href: `#/dub/${id}` }, `← ${(job.output || job.name).split(/[\\/]/).pop()}`), h('h1', before ? 'Read the lines' : 'Review lines')),
      h('div.row', filters, before ? recordAll : updateButton)), people, h('div.split', list, editor)));
    paintPeople();
    paintList();
    paintEditor();
  })();
  return { el, destroy() { gone = true; clearInterval(timer); stopSound(); } };
}

// ---- all dubs ----------------------------------------------------------------------------------

function jobsScreen() {
  const list = h('div.stack.mid');
  const words = {
    running: (j) => `Dubbing, ${Math.floor((j.overall || 0) * 100)}%`, pausing: () => 'Pausing …',
    queued: () => 'Waiting for its turn', failed: () => 'Ran into a problem',
    paused: (j) => (j.check ? 'The lines are ready to read' : j.credits ? `Paused: ${j.credits.service} has no credits left` : 'Paused'),
    done: () => 'Done',
  };
  const tone = { done: '.good', failed: '.bad', paused: '.muted' };
  let last = '';
  const stop = poll(async () => {
    const { jobs } = await get('jobs');
    const key = JSON.stringify(jobs);
    if (key === last) return;
    last = key;
    const focus = list.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    fill(list, jobs.length ? jobs.map((j) => h('div.row',
      h('a.panel.job.grow', { href: `#/dub/${j.id}`, 'data-key': `open-${j.id}` },
        h('div.grow', h('b', j.name), h('div.muted.small', [`into ${j.target_name}`,
          j.duration ? span(j.duration) : null].filter(Boolean).join(' · '))),
        h(`span.small${j.busy ? '.warn' : tone[j.status] || '.warn'}`, j.busy ? 'Being worked on outside the app' : words[j.status](j))),
      !j.busy && ['done', 'paused', 'failed'].includes(j.status) ? h('button.plain', {
        'data-key': `remove-${j.id}`, 'aria-label': `Remove ${j.name}`,
        onclick: act(async () => {
          const text = j.status === 'done'
            ? 'The dubbed film stays where it is. Reviewing or changing lines is no longer possible.'
            : 'The work done so far is thrown away. The original film is not touched.';
          if (await confirmBox('Remove this dub?', text, 'Remove')) await api('DELETE', `jobs/${j.id}`);
        }),
      }, 'Remove') : null)) : h('p.muted', 'No dubs yet. ', h('a', { href: '#/' }, 'Dub a video')));
    if (focus) list.querySelector(`[data-key="${focus}"]`)?.focus();
  }, 1500);
  return { el: h('div.stack.narrow', h('h1', 'Dubs'), list), destroy: stop };
}

// ---- Settings ----------------------------------------------------------------------------------

function settingsScreen() {
  const voice = h('div.stack.mid');
  const keysBox = h('div.stack');
  const models = h('div.stack.mid');
  let last = '';
  const stop = poll(async () => {
    const s = await loadSystem(recall('to') || 'nl');
    const key = JSON.stringify([s.setup, s.voices, s.voice_engines, s.keys, s.settings]);
    if (key === last) return;
    const typing = keysBox.contains(document.activeElement) && document.activeElement.value;
    last = key;
    paintVoice(s);
    if (!typing) paintKeys(s);
    if (!models.contains(document.activeElement)) paintModels(s);
  }, 2000);

  function paintVoice(s) {
    fill(voice, h('h2', 'Voices on this computer'),
      s.setup.running ? [h('p', 'Installing the voice engine. This can take a while.'), h('progress', { 'aria-label': 'Installing' }),
        h('p.muted.small.mono', s.setup.log)]
        : [s.voices.length ? h('p.good', `✓ Installed: ${s.voices.join(' and ')}.`) : null,
          s.voice_offer ? [h('p.muted', s.voice_offer.for === 'dialogue'
            ? 'ElevenLabs dialogue also needs Chatterbox on this computer, to put the actors’ voices on the performance. It is free, and a download of about 6 GB.' : s.voices.length
            ? `${s.voice_offer.title} is the better voice engine for this computer. It is free, and a download of about 10 GB.`
            : `To make voices on this computer, ReVoice needs a free voice engine, ${s.voice_offer.title}. It is a large download of several gigabytes, and works best with an NVIDIA graphics card.`),
            s.setup.error ? h('p.bad', `Installing failed: ${s.setup.error}`) : null,
            h('div', h('button.primary', { onclick: act(async () => { await post('setup/voice'); }) }, 'Install the voice engine'))] : null,
        s.voice_engines.some((e) => !e.ready && e.name !== s.voice_offer?.name) ? h('details', h('summary', 'Other voice engines'),
          h('div.stack.mid', s.voice_engines.filter((e) => !e.ready && e.name !== s.voice_offer?.name).map((e) => h('div.row',
            h('div.grow', h('b', e.title), h('div.muted.small', e.name === 'chatterbox' ? 'About 6 GB. Needed for ElevenLabs dialogue, and for a smaller graphics card.'
              : 'About 10 GB. The better free voice, for a graphics card with 6 GB.')),
            h('button', { onclick: act(async () => { await post('setup/voice', { name: e.name }); }) }, 'Install'))))) : null]);
  }
  function paintModels(s) {
    fill(models, h('p.muted.small', 'Leave these empty for the usual ones. They count for every dub that starts or continues from now on; for Ollama, restart ReVoice.'),
      s.settings.map((x) => {
        const input = h('input', { type: 'text', id: x.name, value: x.value, placeholder: 'the usual one', spellcheck: false, autocomplete: 'off', disabled: x.source === 'environment' });
        const save = act(async () => {
          await post('keys', { name: x.name, value: input.value });
          last = '';
          toast('Saved.');
        });
        return h('div.stack.tight', h('label', { htmlFor: x.name }, x.label), h('div.row', h('div.grow', input),
          h('button', { onclick: save, disabled: x.source === 'environment' }, 'Save')),
        x.source === 'environment' ? h('div.muted.small', `Set outside ReVoice, as ${x.name}.`) : null);
      }));
  }
  const link = (href, text) => h('a', { href, target: '_blank', rel: 'noopener' }, text);
  const where = {
    ANTHROPIC_API_KEY: ['Translates the lines so they fit the timing. ', 'https://platform.claude.com/settings/keys'],
    HF_TOKEN: [['Free. Gives every character their own voice. First ',
      link('https://huggingface.co/pyannote/speaker-diarization-community-1', 'accept the terms of pyannote community-1'),
      ', then make a token of the type Read. '], 'https://huggingface.co/settings/tokens'],
    ELEVENLABS_API_KEY: ['Paid. Makes voices, and listens to the film. Only "ElevenLabs clones" sends them the actors’ voices. ', 'https://elevenlabs.io/app/settings/api-keys'],
    AUDIOSHAKE_API_KEY: ['Paid. Cleaner split of voices, music and effects. ', 'https://dashboard.audioshake.ai', 'Go to AudioShake'],
  };
  function paintKeys(s) {
    fill(keysBox, h('div', h('h2', 'Services'), h('p.muted.small', 'Keys are stored on this computer only, readable by you alone.')),
      s.keys.map((k) => {
        const input = h('input', {
          type: 'password', id: k.name, autocomplete: 'off',
          placeholder: k.set ? 'Saved. Paste a new key to replace it' : 'Paste your key',
        });
        const save = (value) => act(async () => {
          const v = value ?? input.value;
          if (value === undefined && !v.trim()) return toast('Paste a key first.');
          await post('keys', { name: k.name, value: v });
          last = '';
          document.activeElement?.blur();
          input.value = '';
          toast(v ? 'Saved.' : 'Removed.');
        });
        return h('div.stack.tight', h('label', { htmlFor: k.name }, k.label, k.set ? h('span.good', '  ✓') : null),
          h('div.muted.small', where[k.name][0], link(where[k.name][1], where[k.name][2] || 'Get a key')),
          h('div.row', h('div.grow', input), h('button', { onclick: save() }, 'Save'),
            k.source === 'app' ? h('button.plain', { onclick: save('') }, 'Remove') : null),
          k.source === 'environment' ? h('div.muted.small', `Set outside ReVoice, as ${k.name}.`) : null);
      }));
  }
  return {
    el: h('div.stack.narrow', h('h1', 'Settings'), h('div.panel', voice), h('div.panel', keysBox),
      h('details.panel', h('summary', 'Other models (for who knows what they want)'), models)),
    destroy: stop,
  };
}

// ---- which screen ------------------------------------------------------------------------------

function route() {
  const path = location.hash.slice(1) || '/';
  const m = path.match(/^\/dub\/([A-Za-z0-9-]+)(\/review)?$/);
  current?.destroy?.();
  current = m ? (m[2] ? reviewScreen(m[1]) : dubScreen(m[1]))
    : path === '/jobs' ? jobsScreen() : path === '/settings' ? settingsScreen() : path === '/help' ? helpScreen() : startScreen();
  fill(view, current.el);
  scrollTo(0, 0);
  for (const a of document.querySelectorAll('nav a')) {
    if (a.getAttribute('href') === `#${path}`) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}
addEventListener('hashchange', route);
route();
loadSystem(recall('to') || 'nl').catch(() => {});

/** The dub's status in the tab, so it can be followed from another one. How it ended stays there
 *  until the person has looked. */
let followed = null;
let ended = '';
function paintTitle(jobs) {
  const name = (j) => j.name.replace(/\.\w{2,4}(?= \(|$)/, '');
  const now = jobs.find((j) => ['running', 'pausing'].includes(j.status)) || jobs.find((j) => j.busy);
  const last = jobs.find((j) => j.id === followed);
  if (now) ended = '';
  else if (last && document.hidden) {
    const how = last.status === 'done' ? '✓ Done' : last.status === 'failed' ? '⚠ Problem' : last.check ? '✓ Ready to read' : 'Paused';
    ended = `${how} · ${name(last)}`;
  }
  followed = now ? now.id : null;
  const state = !now ? '' : now.busy ? 'Dubbing' : now.status === 'pausing' ? 'Pausing' : `${Math.floor((now.overall || 0) * 100)}%`;
  document.title = now ? `${state} · ${name(now)}` : ended || 'ReVoice';
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden || !ended) return;
  ended = '';
  document.title = 'ReVoice';
});

const navJobs = document.getElementById('nav-jobs');
poll(async () => {
  const { jobs } = await get('jobs');
  const n = jobs.filter((j) => ['running', 'pausing', 'queued'].includes(j.status)).length;
  navJobs.textContent = n ? `Dubs (${n} running)` : 'Dubs';
  paintTitle(jobs);
}, 4000);
