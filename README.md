# ReVoice

Dub videos, from clips to full movies, into a new language with the original actors' cloned voices.

```bash
revoice ui
```

opens the app in your browser: drop a film, pick a language, press one button. The same from the
command line:

```bash
revoice "Home Alone (1990).mkv" --to nl
```

Either one writes `Home Alone (1990).nl.mkv` next to the original: the picture untouched, a Dutch dub as the
default audio track, the original audio kept as a second track, and the Dutch dub script as
subtitles (also saved as `Home Alone (1990).nl.srt`). Songs stay in the original language. ReVoice
never overwrites a file it did not write: if `Home Alone (1990).nl.srt` is already there, its own
becomes `Home Alone (1990).2.nl.srt`.

The quality benchmark lives in [`benchmark/`](benchmark/README.md).

## The app

`revoice ui` runs on Windows, macOS and Linux and opens in any current browser.

- **Start**: drop or choose a file, pick the language, press Dub. Everything else is optional.
- **Working**: six steps with the time left, and finished lines to listen to. Pause and continue at
  any time; further films wait in line. You can close the page, but keep the terminal window open.
- **Done**: play the film with the new or the original sound, with marks at lines worth a listen.
  The file is already written.
- **Review** (optional): change the words, voice or emotion of a line, re-record just that line, then
  press Update file.
- **Settings**: install the free voice engine and save service keys, instead of using the terminal.
  Keys are stored in `~/.revoice/keys.json`; environment variables win over them.

The app listens on this computer only, and only the browser it opened gets in. A dropped file is
looked up in your usual folders (and copied into `~/.revoice/uploads` if it isn't there), because a
web page can't see where a file lives. Dubs started on the command line show up in the app too.

## How it works

| Step | What happens | On your computer | Paid, online |
|---|---|---|---|
| 1. Separate | Split voices from music and effects | Demucs `htdemucs_ft` | AudioShake dialogue / music+FX |
| 2. Listen | Transcribe with word timings; tell voices apart | Whisper large-v3 (faster-whisper) + pyannote community-1 | ElevenLabs Scribe (speakers included) |
| 3. Translate | Checks who says each line; whole-film context, subtitles as hints, 3 candidates per line at different lengths | Claude (or a local model through Ollama) | Claude |
| 4. Voice | Clone each character from their cleanest speech; a sample in the new language first, so the accent stays behind. Takes that came out unclear are recorded again | VoxCPM2 (or Chatterbox on a smaller card) | ElevenLabs dialogue: whole scenes played as one conversation by stock voices, then given the characters' own voices on this computer (needs Chatterbox); only text is sent |
| 5. Fit | Pick the candidate that fits; if a line still runs long, ask for a shorter one, then speed up at most ~20 % (formant-preserving) | | |
| 6. Mix | Mute the original voice under each line, place the dub at the original level and stereo position, keep songs and other sounds, match the original loudness, mux | ffmpeg | |

In the app you pick the service for each step yourself. It starts with the ones on your computer, and
remembers what you chose. On the command line `--engine STAGE=NAME` does the same, and
`--quality premium` picks the paid service for every step that has one.

Everything a step makes is saved in a job folder (`~/.revoice/jobs/...`), including
`script.json`: every line with speaker, timings, source text, subtitle hint, candidates, chosen
translation, render and flags. Ctrl+C pauses; running the same command resumes. Rendered lines are
cached by their inputs, so changing one line re-renders only that line.

When a paid service runs out of credits, the dub pauses and says which one. It never goes on with another
service. Add credits and continue: what was already paid for is kept and not asked for again.

After a power cut or a crash, start the app again (`revoice ui`): the dub is listed as paused under Dubs, and
Continue goes on from the last finished line. Only what was being made at that moment is made again.

Lines that may need a listen get flags in `script.json`: `rushed` (sped up past the natural
range), `overrun` (runs past the original line), `untranslated`.

## Install

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) on the PATH (Windows:
`winget install ffmpeg`, macOS: `brew install ffmpeg`, Linux: your package manager).

**With an NVIDIA GPU:**

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install "revoice[local] @ git+https://github.com/SeeDoubleYou/revoice"
revoice setup voxcpm            # voice engine, in its own environment (graphics card with 6 GB)
revoice setup chatterbox        # instead, for a smaller card
```

pyannote's model is gated: accept its terms at
<https://huggingface.co/pyannote/speaker-diarization-community-1> and set `HF_TOKEN` to a Read
token from <https://huggingface.co/settings/tokens>. Without it,
everyone in the film gets one voice.

**Without a GPU (paid services only):**

```bash
pip install "revoice[premium] @ git+https://github.com/SeeDoubleYou/revoice"
export ELEVENLABS_API_KEY=...   # voices and transcription
export AUDIOSHAKE_API_KEY=...   # separation (optional but much better)
revoice movie.mkv --to nl --quality premium
```

**Translation** uses Claude: run `ant auth login`, or set `ANTHROPIC_API_KEY`. Without it ReVoice
tries a local model through [Ollama](https://ollama.com) (`REVOICE_OLLAMA_MODEL`, default
`qwen3:32b`), and as a last resort uses the existing subtitles word for word.

`revoice doctor` shows which engines are ready on this computer and what each needs.

## Usage

```bash
revoice FILE [FILE or FOLDER ...] [--to nl] [options]

  --to LANG             language to dub into: nl, Dutch, Nederlands ... (default nl)
  --from LANG           spoken language of the original (default: detect)
  --subs FILE.srt       extra subtitles as translation hints
  --start 1:02:30       dub only a part: where it starts (1:02:30, 2:00 or seconds) ...
  --length 2:00         ... and how long it is (default: to the end)
  --continue            dub the next part, from where the last one stopped, and join them
  --quality premium     use paid APIs where keys are set
  -o FILE               output file
  --loudness PRESET     match (default: same as the original), ebu, atsc, home, web
  --engine STAGE=NAME   force an engine: separator, transcriber, diarizer, translator, voice
  --redo STEP           redo a step and everything after it
  --estimate            show the plan without dubbing
  --json                progress as JSON lines (for scripts)

revoice ui              the app; --port, --no-browser, --engine STAGE=NAME
revoice doctor          what this computer can run
revoice jobs            finished and paused jobs
```

A film can be dubbed in parts: first `--length 15:00`, then `--continue` for the rest (in the app: "Dub the
next part" on a finished part). The next part starts between two lines, keeps the characters' voices and
makes nothing again. Its file holds all parts so far; after the last part, that is the whole film with its
picture untouched. Removing an earlier part is only possible after the later ones.

With `--start` or `--length` (in the app: "Dub only a part") the new file holds only that part, named
`Movie 1.02.30-1.04.30.nl.mkv`. The film's own subtitles are cut to match. The picture of a part is
encoded again; a whole film keeps its picture untouched.

Without Claude or a local model, the subtitles in the new language are the translation, so ReVoice
needs those and says so before it starts.

Subtitles are found automatically: text subtitle tracks inside the file, and `Movie.*.srt` files
next to it (`Movie.nl.srt`, `Movie.Dutch.srt`, `Movie.en.sdh.srt`). A file you pick yourself (or give
with `--subs`) may have any name: ReVoice recognises its language from the lines.

Dutch and English are tuned; other languages work where the engines cover them.

## From Python

```python
from revoice import dub

job = dub("Home Alone.mkv", "nl", quality="premium", on_event=print)
result = job.run()
print(result.output, result.flagged)
script = job.script()          # every line, editable
```

The app runs the same jobs in a worker process and shows the same progress events.

## Scoring a dub

Each job writes a [revoice-bench](benchmark/README.md) clip manifest to `<job>/bench/manifest.yaml`
with the dub mix and dub dialogue stem, so `revoice-bench run <job>/bench/manifest.yaml` scores
timing, speaker similarity, intelligibility and loudness.

## Development

```bash
pip install -e '.[test]'
pytest -q tests
```

The tests run the whole pipeline on a generated clip with offline stand-in engines (no models, no
network), plus request-shape tests for the Claude, ElevenLabs, VoxCPM2 and Chatterbox engines.

## Personal use

ReVoice clones the voices in the films you give it. Use it on your own copies, for yourself. The
output file is tagged as containing an AI-generated dub.
