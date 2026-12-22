"""Markdown report for humans; the JSON next to it is the machine-readable result."""

from __future__ import annotations

HEADLINE = {
    "speaker": [("min_similarity", "speaker similarity (min)"), ("min_margin", "margin over other speakers")],
    "intelligibility": [("wer", "ASR WER"), ("cer", "ASR CER")],
    "timing": [("fit_rate", "lines that fit"), ("mean_abs_start_offset_s", "mean start offset (s)"),
               ("max_overrun_s", "max overrun (s)"), ("max_chars_per_s", "max chars/s")],
    "loudness": [("integrated_lufs", "integrated loudness (LUFS)"), ("true_peak_dbtp", "true peak (dBTP)"),
                 ("lra_lu", "loudness range (LU)"), ("dialogue_delta_lu", "dialogue vs original (LU)")],
    "lipsync": [("corr_at_zero", "lip-sync corr at 0 ms"), ("audio_delay_ms", "best audio delay (ms)"),
                ("confidence", "sync confidence"), ("mismatch_rate", "lip/voice mismatch rate")],
}

CHECK_FOR = {  # which check decides the mark next to a headline value
    "min_similarity": "min_similarity", "min_margin": "min_margin", "wer": "wer", "cer": "cer",
    "fit_rate": "fit_rate", "max_overrun_s": "max_overrun_s", "max_chars_per_s": "max_chars_per_s",
    "integrated_lufs": "deviation_lu", "true_peak_dbtp": "true_peak_dbtp",
    "dialogue_delta_lu": "abs_dialogue_delta_lu", "corr_at_zero": "corr_at_zero",
    "audio_delay_ms": "abs_audio_delay_ms", "mismatch_rate": "mismatch_rate",
}


def _mark(p):
    return {True: " ✅", False: " ❌"}.get(p, "")


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def _cell(m: dict | None, key: str) -> str:
    if not m:
        return "–"
    if m["status"] != "ok":
        return m["status"]
    v = m["summary"].get(key)
    chk = m["checks"].get(CHECK_FOR.get(key, ""), {})
    return _fmt(v) + _mark(chk.get("pass"))


def render(result: dict) -> str:
    dubs = result["dubs"]
    names = list(dubs)
    L = [f"# ReVoice benchmark: `{result['clip']}`", "",
         f"{result['source_lang']} → {result['target_lang']} · {result['lines']} lines · "
         f"speakers {', '.join(result['speakers'])} · revoice-bench {result['revoice_bench']}", ""]
    if result.get("license"):
        L += [f"Source licence: {result['license']}", ""]

    L += ["## Scores", "", "| metric | " + " | ".join(f"`{n}`" for n in names) + " |",
          "|---|" + "---|" * len(names)]
    for metric, rows in HEADLINE.items():
        for key, label in rows:
            cells = [_cell(dubs[n].get(metric) if isinstance(dubs[n], dict) else None, key) for n in names]
            if all(c in ("–",) for c in cells):
                continue
            L.append(f"| {label} | " + " | ".join(cells) + " |")
    verdict = []
    for n in names:
        d = dubs[n]
        if "error" in d:
            verdict.append("error")
            continue
        ps = [m["pass"] for m in d.values() if m.get("pass") is not None]
        failed = [k for k, m in d.items() if m.get("pass") is False]
        verdict.append(f"{len(ps) - len(failed)}/{len(ps)} pass" + (f" (fails: {', '.join(failed)})" if failed else ""))
    L += ["| **metrics passed** | " + " | ".join(verdict) + " |", ""]

    ref = result.get("lipsync_reference")
    if ref and "corr_at_zero" in ref:
        L += [f"Lip-sync ceiling (original voice on original picture): corr at 0 ms {_fmt(ref['corr_at_zero'])}, "
              f"best delay {_fmt(ref['audio_delay_ms'])} ms, mismatch {_fmt(ref['mismatch_rate'])}.", ""]

    for n in names:
        d = dubs[n]
        L += [f"## `{n}`", ""]
        if "error" in d:
            L += [d["error"], ""]
            continue
        for metric, m in d.items():
            back = f" · {m['backend']}" if m.get("backend") else ""
            L.append(f"**{metric}** ({m['status']}{back}, {m.get('seconds', 0)} s)")
            for note in m.get("notes", []):
                L.append(f"- {note}")
            L.append("")
            if metric == "timing" and m["per_segment"]:
                L += ["| line | speaker | original | dub | start Δ | end Δ | chars/s | fit |",
                      "|---|---|---|---|---|---|---|---|"]
                for s in m["per_segment"]:
                    if s["dub_start"] is None:
                        L.append(f"| {s['id']} | {s['speaker']} | {s['orig_start']:.2f}–{s['orig_end']:.2f} | – | – | – | – | ❌ {s['reason']} |")
                        continue
                    L.append(f"| {s['id']} | {s['speaker']} | {s['orig_start']:.2f}–{s['orig_end']:.2f} | "
                             f"{s['dub_start']:.2f}–{s['dub_end']:.2f} | {s['start_offset_s']:+.2f} | "
                             f"{s['end_offset_s']:+.2f} | {_fmt(s['chars_per_s'])} | "
                             f"{'✅' if s['fit'] else '❌ ' + s['reason']} |")
                L.append("")
            if metric == "intelligibility" and m["per_segment"]:
                L += ["| line | script | ASR heard | WER |", "|---|---|---|---|"]
                for s in m["per_segment"]:
                    L.append(f"| {s['id']} | {s['reference']} | {s['hypothesis']} | {_fmt(s['wer'])} |")
                L.append("")
            if metric == "speaker" and m["per_segment"]:
                L += ["| speaker | similarity | best other | margin |", "|---|---|---|---|"]
                for s in m["per_segment"]:
                    L.append(f"| {s['speaker']} | {_fmt(s['similarity'])} | {_fmt(s['best_other_similarity'])} | {_fmt(s['margin'])} |")
                L.append("")
    return "\n".join(L).rstrip() + "\n"
