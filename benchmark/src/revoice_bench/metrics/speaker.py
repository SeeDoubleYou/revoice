"""Speaker similarity: does the dubbed voice still sound like the original actor?

For every speaker we embed all of their original lines and all of their dubbed lines (Resemblyzer
d-vectors, weights bundled in the pip wheel) and take the cosine similarity. With two or more speakers we
also report the margin over the most similar *other* original speaker: a dub that sounds generic scores
a high similarity against everyone, so the margin is the more telling number.

Caveat: cross-lingual similarity is lower than same-language similarity for the same person, because
speaker encoders pick up some language cues. Compare systems against each other, not against 1.0.
"""

from __future__ import annotations

import numpy as np

from ..audio import SR, slice_seconds
from ..manifest import Clip, Dub
from . import Check, MetricResult, r, skipped

_ENCODER = None


def _encoder():
    global _ENCODER
    if _ENCODER is None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from resemblyzer import VoiceEncoder  # type: ignore

        _ENCODER = VoiceEncoder("cpu", verbose=False)
    return _ENCODER


def _embed(x: np.ndarray) -> np.ndarray:
    v = _encoder().embed_utterance(x.astype(np.float32))
    return v / (np.linalg.norm(v) + 1e-9)


def _speaker_audio(x: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    parts = [slice_seconds(x, a, b) for a, b in spans]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def evaluate(clip: Clip, dub: Dub, ctx: dict) -> MetricResult:
    th = ctx["thresholds"]["speaker"]
    try:
        _encoder()
    except Exception as e:  # noqa: BLE001
        return skipped("speaker", f"Resemblyzer not available ({e}). pip install 'revoice-bench[speaker]'")

    res = MetricResult(name="speaker", backend="resemblyzer-d-vector")
    orig = ctx["load"](clip.original_dialogue or clip.original_audio)
    dubx = ctx["load"](dub.dialogue or dub.audio)
    if not clip.original_dialogue or not dub.dialogue:
        res.notes.append("Using a full mix for at least one side: music and effects lower the similarity.")

    # Dubbed lines may start or end a little off: use the dub's own speech span when timing found one.
    dub_spans = {row["id"]: (row["dub_start"], row["dub_end"])
                 for row in ctx.get("timing_rows", []) if row.get("dub_start") is not None}

    spk = clip.speakers()
    e_org, e_dub = {}, {}
    for s in spk:
        segs = [g for g in clip.segments if g.speaker == s]
        a = _speaker_audio(orig, [(g.start, g.end) for g in segs])
        b = _speaker_audio(dubx, [dub_spans.get(g.id, (g.start, g.end)) for g in segs])
        if len(a) < SR * 0.5 or len(b) < SR * 0.5:
            res.notes.append(f"Speaker {s}: under 0.5 s of audio on one side, skipped.")
            continue
        e_org[s], e_dub[s] = _embed(a), _embed(b)

    if not e_dub:
        return skipped("speaker", "No speaker had enough audio to embed.")

    rows = []
    for s in e_dub:
        same = float(e_dub[s] @ e_org[s])
        others = [float(e_dub[s] @ e_org[o]) for o in e_org if o != s]
        rows.append({
            "speaker": s,
            "similarity": r(same),
            "best_other_similarity": r(max(others)) if others else None,
            "margin": r(same - max(others)) if others else None,
        })
    res.per_segment = rows
    sims = [x["similarity"] for x in rows]
    margins = [x["margin"] for x in rows if x["margin"] is not None]
    res.summary = {
        "mean_similarity": r(np.mean(sims)),
        "min_similarity": r(min(sims)),
        "min_margin": r(min(margins)) if margins else None,
    }
    res.checks = {"min_similarity": Check(res.summary["min_similarity"], th["min_similarity"], ">=")}
    if margins:
        res.checks["min_margin"] = Check(res.summary["min_margin"], th["min_margin"], ">=")
    return res
