"""Loudness compliance (ITU-R BS.1770-4 / EBU R128) using ffmpeg's ebur128 filter at the file's native rate."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from ..audio import require_ffmpeg
from ..manifest import Clip, Dub
from . import Check, MetricResult, r


def measure(path: str | Path) -> dict:
    """Integrated loudness (LUFS), loudness range (LU) and true peak (dBTP)."""
    cmd = [require_ffmpeg(), "-v", "info", "-nostdin", "-nostats", "-i", str(path), "-vn",
           "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg ebur128 failed on {path}: {out.stderr[-500:]}")
    text = out.stderr[out.stderr.rfind("Summary:"):]

    def grab(label: str) -> float | None:
        m = re.search(label + r":\s+(-?inf|-?\d+(?:\.\d+)?)", text)
        if not m:
            return None
        v = m.group(1)
        return float("-inf") if v == "-inf" else float(v)

    return {"integrated_lufs": grab("I"), "lra_lu": grab("LRA"), "true_peak_dbtp": grab("Peak")}


def evaluate(clip: Clip, dub: Dub, ctx: dict) -> MetricResult:
    th = ctx["thresholds"]["loudness"]
    name = ctx.get("profile") or th["profile"]
    prof = ctx["thresholds"]["loudness_profiles"][name]
    res = MetricResult(name="loudness", backend=f"ffmpeg-ebur128 ({name})")

    mix = measure(dub.audio)
    gated_on = mix
    if prof.get("dialogue_gated"):
        if dub.dialogue:
            gated_on = measure(dub.dialogue)
            res.notes.append("Profile is dialogue-gated: programme loudness measured on the dialogue stem.")
        else:
            res.notes.append("Profile is dialogue-gated but no dialogue stem was given: measured on the full mix.")

    res.summary = {
        "profile": name,
        "integrated_lufs": r(gated_on["integrated_lufs"], 1),
        "mix_integrated_lufs": r(mix["integrated_lufs"], 1),
        "lra_lu": r(mix["lra_lu"], 1),
        "true_peak_dbtp": r(mix["true_peak_dbtp"], 1),
        "target_lufs": prof["target_lufs"],
    }
    dev = None if gated_on["integrated_lufs"] is None else abs(gated_on["integrated_lufs"] - prof["target_lufs"])
    res.summary["deviation_lu"] = r(dev, 1)
    res.checks = {
        "deviation_lu": Check(r(dev, 1), prof["tolerance_lu"], "<="),
        "true_peak_dbtp": Check(r(mix["true_peak_dbtp"], 1), prof["max_true_peak_dbtp"], "<="),
    }

    # The dub voice should sit in the mix like the original voice did.
    if dub.dialogue and clip.original_dialogue:
        d_dub = measure(dub.dialogue)["integrated_lufs"]
        d_org = measure(clip.original_dialogue)["integrated_lufs"]
        if d_dub is not None and d_org is not None:
            delta = d_dub - d_org
            res.summary["dialogue_delta_lu"] = r(delta, 1)
            res.checks["abs_dialogue_delta_lu"] = Check(r(abs(delta), 1), th["max_dialogue_delta_lu"], "<=")
    else:
        res.notes.append("Dialogue level vs original not checked: needs both dialogue stems.")
    return res
