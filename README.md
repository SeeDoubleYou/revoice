# ReVoice

Dub videos, from clips to full movies, into a new language with the original actors' cloned voices.

```bash
revoice "Home Alone (1990).mkv" --to nl
```

writes `Home Alone (1990).nl.mkv` next to the original: the picture untouched, a Dutch dub as the
default audio track, the original audio kept as a second track, and the Dutch dub script as
subtitles (also saved as `Home Alone (1990).nl.srt`). Songs stay in the original language.

This is the first milestone: the core library and the command line. The browser app (`revoice ui`)
and per-line review come next, on the same core. The quality benchmark lives in
[`benchmark/`](benchmark/README.md).

## How it works

| Step | What happens | Standard (your computer) | Premium (paid APIs) |
|---|---|---|---|
| 1. Separate | Split voices from music and effects | Demucs `htdemucs_ft` | AudioShake dialogue / music+FX |
| 2. Listen | Transcribe with word timings; tell voices apart | Whisper large-v3 (faster-whisper) + pyannote community-1 | ElevenLabs Scribe (speakers included) |
| 3. Translate | Whole-film context, subtitles as hints, 3 candidates per line at different lengths | Claude (or a local model through Ollama) | Claude |
| 4. Voice | Clone each character from their cleanest 20 to 90 s; the original line sets the emotion | Chatterbox Multilingual | ElevenLabs |
| 5. Fit | Pick the candidate that fits; if a line still runs long, ask for a shorter one, then speed up at most ~12 % (formant-preserving) | | |
| 6. Mix | Mute the original voice under each line, place the dub at the original level and stereo position, keep songs and other sounds, match the original loudness, mux | ffmpeg | |

Everything a step makes is saved in a job folder (`~/.revoice/jobs/...`), including
`script.json`: every line with speaker, timings, source text, subtitle hint, candidates, chosen
translation, render and flags. Ctrl+C pauses; running the same command resumes. Rendered lines are
cached by their inputs, so changing one line re-renders only that line.

Lines that may need a listen get flags in `script.json`: `rushed` (sped up past the natural
range), `overrun` (runs past the original line), `untranslated`.

## Install

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) on the PATH (Windows:
`winget install ffmpeg`, macOS: `brew install ffmpeg`, Linux: your package manager).

**With an NVIDIA GPU (the standard setup):**

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install "revoice[local] @ git+https://github.com/SeeDoubleYou/revoice"
revoice setup chatterbox        # Dutch voice engine, in its own environment
```

pyannote's model is gated: accept its terms at
<https://huggingface.co/pyannote/speaker-diarization-community-1> and set `HF_TOKEN`. Without it,
everyone in the film gets one voice.

**Without a GPU (premium engines only):**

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
  --subs FILE.srt       extra subtitles as translation hints (name them Movie.nl.srt)
  --quality premium     use paid APIs where keys are set
  -o FILE               output file
  --loudness PRESET     match (default: same as the original), ebu, atsc, home, web
  --engine STAGE=NAME   force an engine: separator, transcriber, diarizer, translator, voice
  --redo STEP           redo a step and everything after it
  --estimate            show the plan without dubbing
  --json                progress as JSON lines (for scripts and the coming UI)

revoice doctor          what this computer can run
revoice jobs            finished and paused jobs
```

Subtitles are found automatically: text subtitle tracks inside the file, and `Movie.*.srt` files
next to it (`Movie.nl.srt`, `Movie.Dutch.srt`, `Movie.en.sdh.srt`).

Dutch and English are tuned; other languages work where the engines cover them.

## From Python

```python
from revoice import dub

job = dub("Home Alone.mkv", "nl", quality="premium", on_event=print)
result = job.run()
print(result.output, result.flagged)
script = job.script()          # every line, editable
```

The browser app will call the same `dub()` and stream the same progress events.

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
network), plus request-shape tests for the Claude, ElevenLabs and Chatterbox engines.

## Personal use

ReVoice clones the voices in the films you give it. Use it on your own copies, for yourself. The
output file is tagged as containing an AI-generated dub.
