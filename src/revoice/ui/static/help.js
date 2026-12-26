// The Help page: what each choice does, what it costs, and how to work with an agent. Plain text only.
import { h, toast } from './lib.js';

/** What a film of 103 minutes cost in December 2026, per minute, in dollars. */
export const RATES = { claude: 0.08, dialogue: 0.12, audioshake: 0.49 };

/** Roughly what a dub costs: [['Claude', dollars], ...]. A paid service without a measured price
 * has null. `services` maps each step to its service. */
export function costs(services, seconds, paidMinutes) {
  const minutes = seconds / 60;
  const out = [];
  if (services.translator === 'claude') out.push(['Claude', RATES.claude * minutes]);
  if (services.voice === 'dialogue') out.push(['ElevenLabs', RATES.dialogue * minutes]);
  else if (services.voice === 'elevenlabs' || services.transcriber === 'scribe') out.push(['ElevenLabs', null]);
  if (services.separator === 'audioshake') out.push(['AudioShake', RATES.audioshake * minutes]);
  if (services.separator === 'mixed') out.push(['AudioShake', RATES.audioshake * Math.min(minutes, paidMinutes)]);
  return out;
}
export const dollars = (n) => (n < 1 ? 'under $1' : `about $${Math.round(n)}`);

const list = (...items) => h('ul.help', items.map((x) => h('li', x)));
const section = (title, ...children) => h('section.panel.stack.mid', h('h2', title), children);
const table = (head, rows) => h('div.scroll', h('table', h('thead', h('tr', head.map((x) => h('th', x)))),
  h('tbody', rows.map((r) => h('tr', r.map((x, i) => (i ? h('td', x) : h('th', { scope: 'row' }, x))))))));

const AGENT = 'Dub a film with ReVoice on this computer. First read AGENTS.md in the ReVoice folder and follow it. '
  + 'Tell me what it will cost before anything is paid for, read and correct the lines before the voices are '
  + 'recorded, and keep me posted after every step. The film is: ';

export function helpScreen() {
  const copy = h('button', {
    onclick: async () => {
      try { await navigator.clipboard.writeText(AGENT); toast('Copied. Add the name of your film at the end.'); }
      catch { toast('Copying is not allowed here. Select the text instead.'); }
    },
  }, 'Copy');
  return {
    el: h('div.stack.narrow', h('h1', 'Help'),
      section('For the best result',
        list('Split voices from music with Demucs + AudioShake, listen with ElevenLabs Scribe, translate with Claude, and speak with ElevenLabs dialogue.',
          'Add subtitles as a hint, best in the language you dub into. ReVoice finds them next to the film or inside it.',
          'Turn on "Let me read the lines before they are recorded". Correcting a line then costs nothing. Look at who says what, songs, and lines that are cut off.',
          'Try a part first, such as 15 minutes, and then use "Dub the next part". Nothing is made twice, and the last part’s file is the whole film.')),
      section('Which service does what',
        table(['Service', 'Step', 'Good to know'], [
          ['Demucs', 'Split', 'Free. As good as AudioShake in quiet scenes. In loud ones it loses bangs and crashes under the new lines.'],
          ['Demucs + AudioShake', 'Split', 'Demucs for the whole film, AudioShake for the loudest scenes only. You choose how many minutes at most under Advanced options.'],
          ['AudioShake', 'Split', 'Paid for the whole film.'],
          ['Whisper', 'Listen', 'Free. Needs the Hugging Face key to tell voices apart.'],
          ['ElevenLabs Scribe', 'Listen', 'Paid. Tells voices apart by itself.'],
          ['Claude', 'Translate', 'Paid. Also checks who says each line.'],
          ['Ollama', 'Translate', 'Free, on this computer. How good it is depends on the model.'],
          ['ElevenLabs dialogue', 'Speak', 'Paid, the most natural. Plays whole scenes. Only text is sent; Chatterbox on this computer adds the actors’ voices.'],
          ['VoxCPM2', 'Speak', 'Free, line by line. Needs a graphics card with 6 GB.'],
          ['Chatterbox', 'Speak', 'Free, line by line, for a smaller graphics card.'],
          ['ElevenLabs clones', 'Speak', 'Paid, line by line. The actors’ voices are sent to ElevenLabs, and deleted there afterwards.']])),
      section('What it costs',
        h('p', 'Measured on one talkative film of 1 hour 43 in December 2026. Prices change.'),
        table(['Service', 'Whole film'], [
          ['ElevenLabs Scribe and dialogue', 'about $12 (53,500 credits)'], ['AudioShake, whole film', 'about $50'],
          ['AudioShake, 20 loud minutes', 'about $10'], ['Claude', 'about $8'],
          ['Time, with an RTX 3060 laptop', 'about 5 hours']])),
      section('While it runs',
        list('Keep the computer on and awake. You can close this page, but not the ReVoice window.',
          'Pause whenever you like. After a power cut, start ReVoice again and press Continue. What was paid for is kept.',
          'Around 90% the progress stands still for a long time: ReVoice then listens back to every line and redoes the unclear ones.',
          'When a service has no credits left, the dub pauses and says which one. It never goes on with a lesser service. Add credits and press Continue.')),
      section('When ElevenLabs refuses a line',
        h('p', 'It does not speak serious threats, for example. Press "Change these lines", give the harshest ones milder words, and try again. '
          + 'Trying again without changing them does not help, and ReVoice does not send the same words twice.')),
      section('Changing lines',
        list('In Review you can change the words, who speaks, how it is played, and whether the original sound stays (for songs and television).',
          'Recording a line again with ElevenLabs costs a few credits. Voices on this computer are free.',
          '"Maybe unclear" means speech recognition did not understand the line. Short cries often get this and sound fine.',
          'Press Update file when you have finished. Later parts of the film are updated too.')),
      section('Let an agent do it',
        h('p', 'An agent such as Claude Code can dub a film for you: it reads all lines, corrects them and watches over the run. Give it this:'),
        h('p.quote', AGENT), h('div', copy),
        list('Don’t press Continue, Try again or Record the voices here while the agent works on a dub, also not when it says Paused: the agent may be correcting lines at that moment. Ask it to go on or to pause.',
          'While its command runs, this app says "Being worked on outside the app" and leaves the dub alone.',
          'Paste keys in Settings, never in a chat.',
          'When it has finished, you can review lines here as usual.')),
      section('On another computer',
        h('p', 'Install ReVoice there as the README says, paste your keys in Settings, copy the film and its subtitles, and choose the same services. '
          + 'The words and voices come out a little different each time. A dub that has started can’t be moved, and dubbing again costs the full amount again.'))),
  };
}
