# MOS listening test protocol

The automatic metrics tell us *where* a dub goes wrong. Only listeners tell us whether it is good enough.
Run this test whenever a pipeline change moves the automatic scores, and use the results to tune
`thresholds.yaml` (for example: at what lip-sync correlation do listeners stop noticing?).

## What raters judge

Every stimulus is a short clip with the dub audio on the picture the dubbing system produced.
The original clip is shown next to it as a reference. Raters answer four questions, each on a
5-point Absolute Category Rating scale (ITU-T P.800):

| question | asks | scale |
|---|---|---|
| `naturalness` | How natural does the voice sound? | 1 bad · 2 poor · 3 fair · 4 good · 5 excellent |
| `similarity` | Does this sound like the same actor as in the reference? (ignore language) | 1 definitely different · 3 not sure · 5 definitely the same |
| `sync` | How well do the voice and the lips and timing on screen go together? | 1 very distracting · 3 noticeable · 5 not noticeable |
| `overall` | How acceptable is this as a professional dub? | 1 bad · 5 excellent |

## Stimuli and anchors

- Every dub in every clip manifest you pass in.
- **Hidden reference**: the original clip itself (original language) as a stimulus. Expected
  scores: naturalness, similarity and sync near 5. Raters who score it below 4 on similarity or sync
  are flagged.
- **Low anchor**: include a deliberately bad dub (like `naive` in the sample clip) so the scale
  is used fully.
- **Repeats**: one stimulus per clip is played twice, for a consistency check. Raters whose two
  answers differ by more than 2 points on any question are flagged.

## Raters and setting

- At least 15 raters who are native speakers of the dub language; 20 or more if you want to tell
  apart systems that differ by less than 0.3 MOS.
- Headphones, quiet room, volume set once on a calibration clip and then left alone.
- Each rater sees every stimulus once (plus repeats), in their own random order. Stimulus names
  are random so raters cannot tell which system made what.
- Keep a session under 20 minutes; split into sessions if the set is larger.

## Running it

```bash
# 1. Build a test package from one or more clip manifests
python mos/make_test.py samples/synth_nl_en/manifest.yaml --out mos-test/

# 2. Send raters the mos-test/ folder (or host it anywhere static). Keep key.csv to yourself.
#    Each rater opens test.html, enters an ID, rates, and downloads their ratings CSV.

# 3. Collect the CSVs into one folder and aggregate
python mos/aggregate.py mos-test/key.csv ratings/*.csv
```

`aggregate.py` reports MOS per system and question with a 95% confidence interval (Student t over
raters' per-system means), lists flagged raters and leaves them out unless `--keep-flagged` is given.
Systems whose confidence intervals overlap should be treated as tied.
