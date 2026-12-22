"""Runs every metric on every dub in a clip manifest and collects the results."""

from __future__ import annotations

import time
import traceback
from functools import lru_cache
from pathlib import Path

from . import __version__
from .audio import load_audio
from .manifest import Clip
from .metrics import MetricResult
from .metrics import intelligibility, lipsync, loudness, speaker, timing

# timing runs first: the other metrics reuse the dub speech spans it finds
METRICS = {
    "timing": timing.evaluate,
    "speaker": speaker.evaluate,
    "intelligibility": intelligibility.evaluate,
    "loudness": loudness.evaluate,
    "lipsync": lipsync.evaluate,
}


def run_clip(clip: Clip, options: dict) -> dict:
    @lru_cache(maxsize=32)
    def _load(p: str):
        return load_audio(p)

    only = options.get("only") or list(METRICS)
    base_ctx = {**options, "load": lambda p: _load(str(p))}
    out = {
        "clip": clip.id,
        "source_lang": clip.source_lang,
        "target_lang": clip.target_lang,
        "license": clip.license,
        "lines": len(clip.segments),
        "speakers": clip.speakers(),
        "revoice_bench": __version__,
        "dubs": {},
    }
    if "lipsync" in only:
        try:
            out["lipsync_reference"] = lipsync.reference(clip, base_ctx)
        except Exception:  # noqa: BLE001
            out["lipsync_reference"] = None

    for dub in clip.dubs:
        missing = [str(p) for p in (dub.audio, dub.dialogue, dub.video) if p is not None and not Path(p).exists()]
        if missing:
            out["dubs"][dub.name] = {"error": f"missing files: {', '.join(missing)}"}
            continue
        ctx = dict(base_ctx)
        results: dict[str, dict] = {}
        for name in METRICS:
            if name not in only and not (name == "timing" and {"speaker", "intelligibility"} & set(only)):
                continue
            t0 = time.time()
            try:
                res: MetricResult = METRICS[name](clip, dub, ctx)
            except Exception as e:  # noqa: BLE001
                res = MetricResult(name=name, status="error", notes=[f"{type(e).__name__}: {e}"])
                if options.get("verbose"):
                    traceback.print_exc()
            if name == "timing" and res.status == "ok":
                ctx["timing_rows"] = res.per_segment
            if name in only:
                d = res.to_dict()
                d["seconds"] = round(time.time() - t0, 2)
                results[name] = d
        out["dubs"][dub.name] = results
    return out
