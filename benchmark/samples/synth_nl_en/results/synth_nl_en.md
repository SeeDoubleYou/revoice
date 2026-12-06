# ReVoice benchmark: `synth_nl_en`

nl → en · 3 lines · speakers A, B · revoice-bench 0.1.0

Source licence: Generated for this repository; same licence as the repository.

## Scores

| metric | `fitted_lipsync` | `fitted_no_lipsync` | `naive` |
|---|---|---|---|
| speaker similarity (min) | 0.658 ❌ | 0.658 ❌ | 0.503 ❌ |
| margin over other speakers | 0.104 ✅ | 0.104 ✅ | -0.115 ❌ |
| ASR WER | 0.211 ❌ | 0.211 ❌ | 0.158 ❌ |
| ASR CER | 0.084 ✅ | 0.084 ✅ | 0.095 ✅ |
| lines that fit | 1 ✅ | 1 ✅ | 0 ❌ |
| mean start offset (s) | 0.04 | 0.04 | 0.317 |
| max overrun (s) | 0 ✅ | 0 ✅ | 0.55 ❌ |
| max chars/s | 12.5 ✅ | 12.5 ✅ | 14.8 ✅ |
| integrated loudness (LUFS) | -23 ✅ | -23 ✅ | -12.2 ❌ |
| true peak (dBTP) | -7.1 ✅ | -7.1 ✅ | 0.1 ❌ |
| loudness range (LU) | 2.2 | 2.2 | 3.6 |
| dialogue vs original (LU) | 0 ✅ | 0 ✅ | 8 ❌ |
| lip-sync corr at 0 ms | 0.961 ✅ | 0.26 ❌ | 0.284 ❌ |
| best audio delay (ms) | 0 ✅ | -120 ❌ | -40 ✅ |
| sync confidence | 0.749 | 0.139 | 0.077 |
| lip/voice mismatch rate | 0.108 ✅ | 0.166 ✅ | 0.268 ❌ |
| **metrics passed** | 3/5 pass (fails: speaker, intelligibility) | 2/5 pass (fails: speaker, intelligibility, lipsync) | 0/5 pass (fails: timing, speaker, intelligibility, loudness, lipsync) |

Lip-sync ceiling (original voice on original picture): corr at 0 ms 0.935, best delay 0 ms, mismatch 0.166.

## `fitted_lipsync`

**timing** (ok · energy-vad, 0.07 s)

| line | speaker | original | dub | start Δ | end Δ | chars/s | fit |
|---|---|---|---|---|---|---|---|
| 1 | A | 0.60–3.00 | 0.58–2.90 | -0.02 | -0.10 | 12.5 | ✅ |
| 2 | B | 3.60–5.30 | 3.68–5.29 | +0.08 | -0.01 | 11.8 | ✅ |
| 3 | A | 5.90–8.60 | 5.88–8.42 | -0.02 | -0.18 | 12.2 | ✅ |

**speaker** (ok · resemblyzer-d-vector, 2.82 s)

| speaker | similarity | best other | margin |
|---|---|---|---|
| A | 0.671 | 0.565 | 0.106 |
| B | 0.658 | 0.554 | 0.104 |

**intelligibility** (ok · pocketsphinx (en-us), 2.79 s)
- Fell back from: faster-whisper: ProxyError: 403 Forbidden (agent proxy: no rule or network setting allows this host)

| line | script | ASR heard | WER |
|---|---|---|---|
| 1 | I waited all night for your message. | i waited all night for your message | 0 |
| 2 | Sorry, my phone was dead. | sorry my phone was bad | 0.2 |
| 3 | You could have called me this morning. | you could've helped me this morning | 0.429 |

**loudness** (ok · ffmpeg-ebur128 (ebu_r128), 0.37 s)

**lipsync** (ok · mediapipe-lip-gap x voice-envelope, 4.04 s)

## `fitted_no_lipsync`

**timing** (ok · energy-vad, 0.01 s)

| line | speaker | original | dub | start Δ | end Δ | chars/s | fit |
|---|---|---|---|---|---|---|---|
| 1 | A | 0.60–3.00 | 0.58–2.90 | -0.02 | -0.10 | 12.5 | ✅ |
| 2 | B | 3.60–5.30 | 3.68–5.29 | +0.08 | -0.01 | 11.8 | ✅ |
| 3 | A | 5.90–8.60 | 5.88–8.42 | -0.02 | -0.18 | 12.2 | ✅ |

**speaker** (ok · resemblyzer-d-vector, 0.25 s)

| speaker | similarity | best other | margin |
|---|---|---|---|
| A | 0.671 | 0.565 | 0.106 |
| B | 0.658 | 0.554 | 0.104 |

**intelligibility** (ok · pocketsphinx (en-us), 2.73 s)
- Fell back from: faster-whisper: ProxyError: 403 Forbidden (agent proxy: no rule or network setting allows this host)

| line | script | ASR heard | WER |
|---|---|---|---|
| 1 | I waited all night for your message. | i waited all night for your message | 0 |
| 2 | Sorry, my phone was dead. | sorry my phone was bad | 0.2 |
| 3 | You could have called me this morning. | you could've helped me this morning | 0.429 |

**loudness** (ok · ffmpeg-ebur128 (ebu_r128), 0.39 s)

**lipsync** (ok · mediapipe-lip-gap x voice-envelope, 0.02 s)
- No lip-synced video for this dub: scored against the original picture.

## `naive`

**timing** (ok · energy-vad, 0.09 s)

| line | speaker | original | dub | start Δ | end Δ | chars/s | fit |
|---|---|---|---|---|---|---|---|
| 1 | A | 0.60–3.00 | 0.91–2.89 | +0.31 | -0.11 | 14.6 | ❌ start offset |
| 2 | B | 3.60–5.30 | 3.93–5.85 | +0.33 | +0.55 | 9.9 | ❌ start offset, overrun |
| 3 | A | 5.90–8.60 | 6.21–8.31 | +0.31 | -0.29 | 14.8 | ❌ start offset |

**speaker** (ok · resemblyzer-d-vector, 0.26 s)

| speaker | similarity | best other | margin |
|---|---|---|---|
| A | 0.569 | 0.626 | -0.057 |
| B | 0.503 | 0.618 | -0.115 |

**intelligibility** (ok · pocketsphinx (en-us), 2.88 s)
- Fell back from: faster-whisper: ProxyError: 403 Forbidden (agent proxy: no rule or network setting allows this host)

| line | script | ASR heard | WER |
|---|---|---|---|
| 1 | I waited all night for your message. | i waited all night for your message | 0 |
| 2 | Sorry, my phone was dead. | sorry my phone was dead | 0 |
| 3 | You could have called me this morning. | you could've come to me this morning | 0.429 |

**loudness** (ok · ffmpeg-ebur128 (ebu_r128), 0.44 s)

**lipsync** (ok · mediapipe-lip-gap x voice-envelope, 0.03 s)
- No lip-synced video for this dub: scored against the original picture.
