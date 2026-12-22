# ReVoice dubbing benchmark

`revoice-bench` scores a dub against the original clip on five things a viewer notices, and comes with a
listening-test kit to check the numbers against real ears.

| metric | what it answers | how | default backend |
|---|---|---|---|
| **speaker** | Does the dub still sound like the same actor? | cosine similarity of speaker embeddings, original lines vs dubbed lines, per speaker; plus the margin over the most similar *other* speaker | Resemblyzer d-vectors (weights ship in the wheel) |
| **intelligibility** | Can you understand the dub? | ASR on each dubbed line, WER and CER against the dub script | faster-whisper; pocketsphinx (English only) as an offline fallback |
| **timing** | Does each line start and stop where the actor's line does on screen? | VAD on the dub dialogue, matched to the original line timings: start offset, overrun, ending early, collisions with the next line, characters per second | built-in energy VAD |
| **loudness** | Is the mix deliverable, and does the voice sit like the original? | BS.1770 integrated loudness, true peak and loudness range against a delivery profile; dub dialogue level vs original dialogue level | ffmpeg `ebur128` |
| **lipsync** | Do the lips move with the new voice? | per-frame lip gap from face landmarks, correlated with the voice envelope over the on-screen lines: correlation at 0 ms, best audio delay, confidence, lip/voice mismatch rate | MediaPipe Face Landmarker |

Every metric reports a pass or fail against `src/revoice_bench/thresholds.yaml`. Those thresholds are
starting points: the loudness profiles are real delivery specs, the rest should be tuned with the MOS
tests in [`mos/`](mos/PROTOCOL.md).

## Quick start

```bash
cd benchmark
pip install -e '.[all]'          # or pick extras: speaker, asr, asr-offline, lipsync
revoice-bench run samples/synth_nl_en/manifest.yaml --out bench-results/
```

It prints a Markdown report and writes `bench-results/<clip>.md` and `<clip>.json`. The report for the
bundled sample is in [`samples/synth_nl_en/results/synth_nl_en.md`](samples/synth_nl_en/results/synth_nl_en.md).
Useful flags: `--only timing loudness`, `--asr pocketsphinx|faster-whisper|none`,
`--whisper-model large-v3`, `--profile netflix`, `--thresholds my_overrides.yaml`.

System requirements: Python 3.10+, ffmpeg on PATH. MediaPipe needs `libegl1` and `libgles2` on headless
Linux. The first lip-sync run downloads the 3.7 MB face landmark model (set `REVOICE_FACE_LANDMARKER` to a
local copy to skip that); the first faster-whisper run downloads the Whisper model from Hugging Face.
A metric whose backend is missing is reported as `skipped` with the reason; the others still run.

## Clip manifests

One YAML per clip. Paths are relative to the manifest.

```yaml
id: tos_breakup
source_lang: en
target_lang: nl
video: original.mp4
original_audio: original_mix.flac
original_dialogue: original_dialogue.flac   # optional but strongly recommended
segments:                                   # the original lines as they appear on screen
  - {id: "1", speaker: celia, start: 0.5, end: 2.0,
     source_text: "You're a jerk, Thom.",
     hint: "Je bent een eikel, Thom.",       # existing target-language subtitle, if any
     target_text: "Je bent een klootzak, Thom."}  # the dub script: ASR reference
  - {id: "2", speaker: thom, on_screen: false, ...}   # off-screen lines are left out of lip-sync
dubs:                                       # one entry per system or setting to compare
  - name: revoice-v0.3
    audio: dubs/revoice-v0.3/mix.flac
    dialogue: dubs/revoice-v0.3/dialogue.flac  # dub dialogue stem
    video: dubs/revoice-v0.3/lipsync.mp4       # only if the system edits the mouth
```

Give the dialogue stems whenever you have them. Without them, VAD, speaker embeddings and lip-sync run on
the full mix and music or effects pull every score down. ReVoice separates dialogue anyway, so it should
write its stems next to the mix.

## Reference clips

[`reference/reference_set.yaml`](reference/reference_set.yaml) lists four scenes from Blender open movies
(CC-BY), each chosen to stress something different:

| clip | from | stresses |
|---|---|---|
| `tos_breakup` | Tears of Steel 0:22–0:46 | live-action close-ups, fast two-person argument: lip-sync, timing, speaker |
| `tos_launch` | Tears of Steel 3:10–3:38 | shouting over loud effects: loudness, VAD without stems |
| `tos_direction` | Tears of Steel 3:42–4:09 | very short lines with pauses: timing, speaker on little audio |
| `sintel_shaman` | Sintel 2:16–3:06 | animated faces, old man and young woman: lip tracker on CG, voice age and gender |

```bash
python reference/fetch_reference.py --out clips/ [--separate]   # --separate: dialogue stem with Demucs
```

This downloads the films from download.blender.org once, cuts the clips and writes a manifest per clip
with the English subtitle lines filled in and `dubs: []`. Line timings come from the official subtitles
and still need checking against the picture on the first fetch; two clips also still need speaker labels.

## Sample clip

`samples/synth_nl_en/` is a 9.5-second synthetic clip made by
[`samples/make_synthetic_sample.py`](samples/make_synthetic_sample.py): a drawn face speaks Dutch
(MBROLA diphone voices), and there are three English dubs:

- `fitted_lipsync`: matching voices, time-fitted lines, mouth re-animated to the dub, mixed to -23 LUFS
- `fitted_no_lipsync`: the same audio on the original picture
- `naive`: wrong-gender voices, late and overrunning lines, mixed 11 LU too loud and clipping

It exists so the harness can be run and tested anywhere, and to check that each metric separates good
from bad. It says nothing about real voice quality. Note that speaker similarity fails even for the
good dub: the Dutch and English MBROLA voices are recordings of different people.

## MOS listening tests

[`mos/PROTOCOL.md`](mos/PROTOCOL.md) describes the test (four 5-point ACR questions: naturalness, speaker
similarity, sync, overall; hidden reference, low anchor, repeats for rater screening).
`mos/make_test.py` turns manifests into a blinded, self-contained `test.html` that raters open in a
browser, and `mos/aggregate.py` turns their CSVs into MOS with 95% confidence intervals.

## Tests

```bash
pip install -e '.[test]' && pytest tests
```

The tests need only ffmpeg: they check the VAD, timing scorer, loudness calibration (a -20 dBFS 997 Hz
sine must read -23.0 LUFS), delay recovery in the lip-sync scorer, and a timing + loudness run on the
sample clip.

## Known limits and next steps

- **Lip-sync** is a landmark-correlation proxy, not SyncNet. It assumes the largest face is the speaker
  and needs the face visible. Adding SyncNet LSE-C/LSE-D as a second backend would make the numbers
  comparable with published work; the weights are not freely redistributable, so it would be opt-in.
- **Speaker similarity** across languages runs lower than within a language. Compare systems with each
  other; an ECAPA-TDNN (SpeechBrain/WeSpeaker) backend would be a good second opinion.
- **VAD** is energy-based and only reliable on a dialogue stem.
- Not yet measured: emotion and prosody transfer, translation adequacy against the subtitle hints,
  and artefacts at the edges of re-rendered mouths.
