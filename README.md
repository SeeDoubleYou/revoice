# ReVoice

Dub videos, from clips to full movies, into a new language with the original actors' own voices.
See and hear it on the [project page](https://seedoubleyou.dev/revoice/).

```bash
revoice ui
```

opens the app in your browser: drop a film, pick a language, press one button. The same from the
command line:

```bash
revoice "Home Alone (1990).mkv" --to nl
```

Either one writes `Home Alone (1990).nl.mkv` next to the original: the picture untouched, a Dutch dub as
the default audio track, the original audio kept as a second track, and the Dutch dub script as subtitles
(also saved as `Home Alone (1990).nl.srt`). Songs stay in the original language. ReVoice never overwrites
a file it did not write: if `Home Alone (1990).nl.srt` is already there, its own becomes
`Home Alone (1990).2.nl.srt`.

- [How it works](#how-it-works) · [Which service for which step](#which-service-for-which-step) ·
  [What it costs](#what-it-costs)
- [Install](#install) · [Keys](#keys)
- [The app](#the-app) · [The command line](#the-command-line) · [Correcting lines](#correcting-lines)
- [Pausing, credits and refused lines](#pausing-credits-and-refused-lines) · [Settings](#settings-outside-the-command)

An AI agent that runs ReVoice for someone reads [`AGENTS.md`](AGENTS.md) first. The quality benchmark
lives in [`benchmark/`](benchmark/README.md).

## How it works

| Step | Name | What happens |
|---|---|---|
| 1 | `prepare` | Cut out the part to dub, if you asked for one; find subtitles; decode the sound |
| 2 | `separate` | Split voices from music and effects |
| 3 | `transcribe` | Write down what is said, with word timings, and tell the voices apart. Sung lines are left alone |
| 4 | `translate` | Check who says each line, then translate with the whole film as context and the subtitles as hints: three versions per line, of different lengths |
| 5 | `voice` | Speak every line in the character's own voice, fit it in the time of the original (at most about 20 % faster, else a shorter version), listen back, and redo what came out unclear |
| 6 | `mix` | Mute the original voice under each line, put the new one in its place at the same level, stereo position and with the echo of the scene, match the loudness, write the file |

Everything a step makes is saved in a job folder (`~/.revoice/jobs/...`), including `script.json`: every
line with speaker, timings, source text, subtitle hint, translations, recording and flags. Recordings are
kept by their words, voice and take, so changing one line records only that line again.

## Which service for which step

You pick the service for each step: in the app under "Who does what", on the command line with
`--engine STAGE=NAME`. The app remembers your choice.

| Stage | Name | Where | Good to know |
|---|---|---|---|
| `separator` | `demucs` | your computer, free | As good as AudioShake in quiet scenes. In loud ones it takes bangs and crashes for voices, and they vanish under the new lines |
| | `mixed` | both | Demucs for the whole film, AudioShake for the loudest scenes only, at most `--audioshake-minutes` (20) |
| | `audioshake` | paid | AudioShake for the whole film |
| | `none` | | No splitting: music drops out under every line. For tests |
| `transcriber` | `faster-whisper` | your computer, free | Whisper large-v3; needs `pyannote` to tell voices apart |
| | `scribe` | paid (ElevenLabs) | Tells the voices apart by itself |
| | `subtitles` | | Reads the film's own subtitles instead of listening; loose timing |
| `diarizer` | `pyannote` | your computer, free | Tells voices apart; not used with `scribe` |
| | `single` | | One voice for everyone |
| `translator` | `claude` | paid | Claude; needs a key or `ant auth login` |
| | `ollama` | your computer, free | A local model; quality depends on the model |
| | `hints` | | The existing subtitles in the new language, word for word |
| `voice` | `dialogue` | paid (ElevenLabs) + your computer | **The most natural.** Stock voices of the new language play whole scenes as one conversation; Chatterbox then gives every line the character's own voice on your computer. Only text is sent, never a voice |
| | `voxcpm` | your computer, free | VoxCPM2, line by line. Needs a graphics card with 6 GB |
| | `chatterbox` | your computer, free | Line by line, for a smaller card |
| | `elevenlabs` | paid | Clones the actors' voices at ElevenLabs, line by line. **The actors' voices are sent there** and deleted after the run |
| | `placeholder` | | A test tone |

Without a choice, every step uses what runs on your computer. `--quality premium` picks the paid service
for every step whose key is set. `revoice doctor` shows what is ready and what each needs.

**Our advice for a film:**

```bash
revoice "Movie.mkv" --to nl --subs "Movie.nl.srt" --engine separator=mixed --engine transcriber=scribe \
        --engine translator=claude --engine voice=dialogue
```

### What it costs

Measured on one talkative film of 1 hour 43 (about 1,440 lines) in December 2026. Prices change, so look
at the services' own pages before a big job.

| | Whole film |
|---|---|
| ElevenLabs, `scribe` + `dialogue` | about 53,500 credits (about $12) |
| AudioShake, `audioshake` | about $50 |
| AudioShake, `mixed` with 20 minutes | about $10 |
| Claude | about $8 |
| Time, on a laptop with an RTX 3060 (6 GB) | about 5 hours, plus about 40 minutes for Demucs |

## Install

You need:

- Python 3.12 or 3.13 (3.12 is what we use; Windows: `winget install Python.Python.3.12`)
- [ffmpeg](https://ffmpeg.org/download.html) on the PATH (Windows: `winget install ffmpeg`, macOS:
  `brew install ffmpeg`, Linux: your package manager)
- for the services on your own computer, an NVIDIA graphics card with 6 GB, and about 40 GB of free disk
  for the models and one film
- [git](https://git-scm.com/downloads) (Windows: `winget install Git.Git`)

**Windows (PowerShell):**

```powershell
git clone https://github.com/SeeDoubleYou/revoice
cd revoice
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[local]" -c constraints.txt
revoice setup chatterbox
revoice setup voxcpm
revoice doctor
```

**macOS and Linux:** the same, with `python3.12 -m venv .venv` and `source .venv/bin/activate`. On a Mac
leave out `--index-url ...`.

- `constraints.txt` holds the versions a whole film was dubbed with. Leave `-c constraints.txt` out for
  the newest ones.
- `revoice setup chatterbox` (about 6 GB) is needed for the voices `dialogue` and `chatterbox`.
  `revoice setup voxcpm` (about 10 GB) is only needed for the voice `voxcpm`. Each gets an environment of
  its own in `~/.revoice/envs`. `--cpu` installs them without graphics card support.
- Without a graphics card everything still runs, but very slowly. With paid services only,
  `pip install -e ".[premium]"` is enough for `audioshake`, `scribe`, `claude` and the voice
  `elevenlabs`. The voice `dialogue` always needs `[local]` and Chatterbox.

### Keys

Paste them in the app's **Settings**, or set them as environment variables (those win). The app keeps them
in `~/.revoice/keys.json`, readable by you only.

| Name | For | Get it at |
|---|---|---|
| `ANTHROPIC_API_KEY` | `claude` | <https://platform.claude.com/settings/keys>, or run `ant auth login` instead |
| `ELEVENLABS_API_KEY` | `scribe`, `dialogue`, `elevenlabs` | <https://elevenlabs.io/app/settings/api-keys> |
| `AUDIOSHAKE_API_KEY` | `audioshake`, `mixed` | <https://dashboard.audioshake.ai> |
| `HF_TOKEN` | `pyannote` | A Read token from <https://huggingface.co/settings/tokens>. First accept the terms at <https://huggingface.co/pyannote/speaker-diarization-community-1> |

## The app

```
revoice ui [--port N] [--no-browser] [--engine STAGE=NAME]
```

| Switch | What it does |
|---|---|
| `--port N` | Use this port (default: 8765, or the next free one) |
| `--no-browser` | Only print the address |
| `--engine STAGE=NAME` | Fix the service for a step, for every dub started in the app |

It runs on Windows, macOS and Linux, listens on this computer only, and lets in only the browser it opened.
Keep its terminal window open; you can close the page.

**Start.** Drop or choose a file, pick the language, press Dub. Everything else is optional:

| Option | What it does |
|---|---|
| Who does what | The service for each step, see [above](#which-service-for-which-step) |
| Dub only a part | Start and length, like `1:02:30` or `2:00` |
| Original language | Normally detected |
| Loudness | See `--loudness` below |
| Extra subtitles | An `.srt` file as a translation hint; any name and language |
| Let me read the lines before they are recorded | The dub stops after translating, so that you can correct lines before a paid voice speaks them |
| Minutes of the film for AudioShake, at most | Only with Demucs + AudioShake |
| Speaking faster to fit the time | At most 10, 20 (usual) or 30 % |
| Echo on the new voices | As in the original scene (usual), less, or none. Can be changed afterwards for free: "Do a step again", "Put the film together" |
| Work with | The graphics card, or the processor only |
| Keep the original sound as a second track | On by default |
| Save the new file as | Normally next to the original |

Above the button is an estimate of what the paid services cost for this film.

A dropped file is looked up in your usual folders, and copied into `~/.revoice/uploads` if it isn't there,
because a web page can't see where a file lives. Choosing it with the button skips that copy.

**Working.** Six steps with the time left, and finished lines to listen to. Pause and continue at any time;
further films wait in line.

**Reading the lines.** With the box above ticked, or whenever a dub is paused after translating: change the
words, who says a line (also someone new), how it is played, and whether the original sound stays, such as for
songs and television. Under "Who is who" you set names and the kind of voice (man, woman, boy, girl). Then
press **Record the voices**.

**Refused lines.** When ElevenLabs refuses lines, the app shows them under "Change these lines".

**Done.** Play the film with the new or the original sound, with marks at lines worth a listen. The file is
already written. **Edit the lines**, under the player, opens Review.

**Review.** Change the words, the voice, the emotion (as the original, calmer, stronger) or the way of
playing of a line, record just that line again, or keep the original sound there. Then press **Update file**. "Sounds fine, next" takes a mark away.
While a line is recorded you can go on with another one.

**The browser tab** shows how far the running dub is, and how it ended until you have looked.

**Dub the next part** on a finished part carries on where it stopped.

**Do a step again** is under a paused or finished dub, and says what it costs and what is lost.

**Settings** has the keys, the voice engines to install and, for who wants them, other models. **Help** has
the services, the costs, tips, and a text to give to an agent.

Dubs started on the command line show up here too. While a command or an agent works on one, the app says
"Being worked on outside the app" and leaves it alone.

## The command line

```
revoice FILE [FILE or FOLDER ...] [switches]
```

| Switch | What it does |
|---|---|
| `--to LANG` | Language to dub into: `nl`, `Dutch`, `Nederlands` ... (default `nl`) |
| `--from LANG` | Spoken language of the original (default: detect) |
| `--subs FILE.srt` | Subtitles as a translation hint; may be given more than once, any name |
| `--engine STAGE=NAME` | The service for a step, once per step |
| `--audioshake-minutes N` | With `separator=mixed`: how much of the film AudioShake may do at most (default 20). Of the effects that Demucs alone loses under the new voices, 10 minutes saved about half in the one film measured (103 minutes), 20 minutes 70%, 30 minutes 80%, 40 minutes 88% |
| `--quality standard\|premium` | For steps without `--engine`: on your computer, or paid where a key is set (default `standard`) |
| `--start TIME` | Dub only a part: where it starts (`1:02:30`, `2:00` or seconds) |
| `--length TIME` | How long that part is (default: to the end) |
| `--continue` | Dub the next part, from where the last one stopped, and join them. With `--length`: how much. It keeps the services and subtitles of the part before |
| `-o FILE`, `--output FILE` | The new file (default: `Movie.nl.mkv` next to the original) |
| `--loudness PRESET` | `match` (default): as loud as the original; `home` (-18 LUFS): laptops and TVs; `web` (-16): web clips; `ebu` (-23) and `atsc` (-24): broadcast |
| `--echo match\|less\|none` | Room echo on the new voices: as much as in the original scene (default), less, or none. To change it later, for free: the same command with `--redo mix` |
| `--songs keep` | Songs stay in the original language; the only choice for now |
| `--until STEP` | Stop after this step. `--until translate` lets you read the lines before a paid voice speaks them |
| `--redo STEP` | Do this step and everything after it again. See the warning below |
| `--device NAME` | `auto` (default), `cuda`, `mps` or `cpu` |
| `--work-dir FOLDER` | Another job folder. The app, `jobs` and `--continue` only find dubs in the normal place |
| `--estimate` | Show the services, length and output file; dub nothing |
| `--json` | Progress as JSON lines, for scripts |
| `--version`, `--help` | |

`STEP` is one of `prepare`, `separate`, `transcribe`, `translate`, `voice`, `mix`.

**`--redo` can cost money.** `separate` pays AudioShake again when it is used, `transcribe` pays Scribe,
and `translate` pays Claude and gives other words, which a paid voice then has to record. `voice` keeps
recordings whose words did not change, and `mix` is free.

Other commands:

| Command | What it does |
|---|---|
| `revoice ui` | The [app](#the-app) |
| `revoice doctor [--to LANG]` | What this computer can run, and what is missing |
| `revoice jobs [--json]` | All dubs with their name (`JOB` below) and state |
| `revoice lines JOB` | Read the lines, see [below](#correcting-lines) |
| `revoice change JOB FILE.json` | Correct lines |
| `revoice setup chatterbox\|voxcpm [--cpu]` | Install a voice engine |

Exit codes, and `kind` in the last line of `--json`:

| Code | `kind` | Meaning |
|---|---|---|
| 0 | `result`, `stopped`, `changed` | Done; stopped where `--until` asked; lines changed |
| 1 | `failed`, `unavailable` | Something went wrong, or a service can't run here. The message says what |
| 2 | | A wrong switch or file; nothing was done |
| 4 | `credits` | A service has no credits left; `service` and `url` say which and where to add them |
| 5 | `refused` | ElevenLabs will not speak these `lines` |
| 6 | `busy` | The app or another command is working on this dub |
| 130 | `paused` | Stopped with Ctrl+C |

### Films in parts

First `--length 15:00`, then `--continue` for the rest. The next part starts between two lines, keeps the
characters' voices and makes nothing again. Its file holds all parts so far; after the last one, that is
the whole film with its picture untouched. An earlier part can only be removed after the later ones.

With `--start` or `--length` the new file holds only that part, named `Movie 1.02.30-1.04.30.nl.mkv`. The
picture of a part is encoded again; a whole film keeps its picture untouched.

### Subtitles

Text subtitle tracks inside the file and `Movie.*.srt` files next to it are found by themselves
(`Movie.nl.srt`, `Movie.Dutch.srt`, `Movie.en.sdh.srt`). Subtitles in the new language help the
translation most. A file given with `--subs` may have any name: ReVoice recognises its language. Without
Claude or a local model, those subtitles are the translation, so ReVoice says so first when there are none.

## Correcting lines

In the app: **Read the lines** before the voices are recorded, **Review** once a dub is finished. On the
command line at any moment after `transcribe`:

```bash
revoice jobs                                   # the name of the dub
revoice lines JOB                              # all lines: number, time in the film, who, original, dub
revoice change JOB changes.json                # or - to read them from stdin
```

| Switch of `lines` | What it shows |
|---|---|
| `--flagged` | Only lines worth a listen |
| `--start TIME`, `--end TIME` | Only this stretch of the film |
| `--ids 12,13b` | Only these lines |
| `--speakers` | The speakers instead: id, name, kind of voice, number of lines |
| `--json` | One JSON object per line, with everything: candidates, subtitle hint, path of the recording |

`changes.json` holds a list of lines, or `{"lines": [...], "speakers": [...]}`. Give only what changes:

```json
{
  "lines": [
    {"id": "12", "text": "Nieuwe woorden."},
    {"id": "13", "speaker": "Kevin"},
    {"id": "14", "kind": "song"},
    {"id": "15", "again": true, "emotion": "stronger", "delivery": "whispering, scared"}
  ],
  "speakers": [{"id": "speaker_4", "name": "Kate", "kind": "woman"}]
}
```

| Field of a line | What it does |
|---|---|
| `id` | Which line; always needed |
| `text` | The new words. They are never shortened or translated again |
| `speaker` | An id or a name. A name nobody has yet makes a new speaker |
| `kind` | `speech`; `song` or `nonverbal` keeps the original sound |
| `emotion` | `original`, `calmer` or `stronger` |
| `delivery` | A few English words on how to play it. Only the ElevenLabs voices use it |
| `again` | `true`: record the same words once more |

A speaker's `kind` is `man`, `woman`, `boy` or `girl`, and decides which stock voice plays them. It has no
effect once the voice was chosen, in the step `voice`.

When something in the file is wrong, nothing is changed. Before the step `voice`, changes are only stored.
In a finished dub, the changed lines are recorded again and the film is mixed again, with later parts too.

Flags: `unclear` (speech recognition did not understand it; short cries often get this and sound fine),
`rushed` (spoken faster than natural), `overrun` (runs past the original line), `untranslated` (the
original voice was kept).

## Pausing, credits and refused lines

- **Pause** in the app, or Ctrl+C. Continue in the app, or run the same command again. What was paid for
  is kept.
- **After a power cut or a crash** start the app again and press Continue, or run the same command. Only
  what was being made at that moment is made again.
- **No credits left:** the dub pauses and says which service. It never goes on with another service. Add
  credits and continue.
- **Refused lines:** ElevenLabs refuses some words, such as serious threats. The dub stops and names the
  lines. Give the harshest ones milder words with `revoice change`, then continue. ReVoice does not send
  the same words again, so pressing "Try again" without changing them does nothing.
- **Unclear lines:** a voice made on your computer is redone twice at most. With `dialogue` only the worst
  are recorded again, at most 5 % of the lines per round; the others only get their own voice again, which
  is free.
- **One at a time:** the app and the command line never work on the same dub at once.

## Settings outside the command

The models can also be chosen in the app, under Settings, Other models. An environment variable wins.

| Environment variable | What it does |
|---|---|
| `REVOICE_HOME` | Where jobs, keys, uploads and voice engines live (default `~/.revoice`) |
| `REVOICE_CLAUDE_MODEL`, `REVOICE_CLAUDE_EFFORT` | Which Claude translates, and how hard it thinks (`high`) |
| `REVOICE_OLLAMA_MODEL`, `OLLAMA_HOST` | The local model (`qwen3:32b`) and where Ollama runs |
| `REVOICE_WHISPER_MODEL` | Whisper's size (`large-v3`) |
| `REVOICE_SCRIBE_MODEL`, `REVOICE_PYANNOTE_MODEL` | Another version of Scribe or pyannote |
| `REVOICE_ELEVENLABS_MODEL` | The model of the voice `elevenlabs`; `dialogue` does not use this |
| `REVOICE_CHATTERBOX_PYTHON` | A Python that has Chatterbox, instead of `revoice setup chatterbox` |

From Python every switch is an option, and there are a few more:

```python
from revoice import dub

job = dub("Home Alone.mkv", "nl", separator="mixed", voice="dialogue", on_event=print)
result = job.run()                  # or job.run(until="translate")
print(result.output, result.flagged)
script = job.script()               # every line
job.change([{"id": "12", "text": "Nieuwe woorden."}])
```

| Option | Default | What it does |
|---|---|---|
| `max_speedup` | 1.2 | How much faster a line may be spoken to fit |
| `max_slowdown` | 0.92 | How much slower, when it is much shorter than the original |
| `max_retranslate` | 2 | How often a line that is too long gets a shorter version |
| `keep_original_audio` | `True` | Keep the original sound as a second track |
| `write_benchmark_manifest` | `True` | Write `<job>/bench/manifest.yaml`, for [revoice-bench](benchmark/README.md) |

`lipsync` exists but does nothing yet.

## Development

```bash
pip install -e '.[test]'
pytest -q tests
```

The tests run the whole pipeline on a generated clip with offline stand-in engines (no models, no
network), plus request-shape tests for the paid services. They take a few minutes.

Dutch and English are tuned; other languages work where the services cover them.

## Personal use

ReVoice makes new recordings in the voices of the films you give it. Use it on your own copies, for
yourself. The output file is tagged as containing an AI-generated dub.

## License

ReVoice's code is under the [MIT license](LICENSE). The models and services it uses have their own terms.
So do two things in `docs/`: the fonts (SIL Open Font License 1.1) and `docs/example.mp4`, a scene from
*Tears of Steel*, (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
shortened and with a Dutch dub added.
