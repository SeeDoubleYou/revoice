"""Intelligibility: run ASR on the dub and compare with the dub script (WER and CER).

Backends:
  faster-whisper  multilingual, the default. Downloads the model on first use (needs Hugging Face access).
  pocketsphinx    offline, English only, much weaker. Its WER is only comparable with itself.
Each line is transcribed on its own (the dub's detected span plus a little padding), so the per-line
table shows which lines are hard to understand. The headline WER/CER is corpus-level over all lines.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from ..audio import SR, slice_seconds
from ..manifest import Clip, Dub
from . import Check, MetricResult, r, skipped

PAD = 0.25
_WHISPER: dict = {}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


class WhisperASR:
    name = "faster-whisper"

    def __init__(self, model: str, lang: str):
        from faster_whisper import WhisperModel  # type: ignore

        key = model
        if key not in _WHISPER:
            _WHISPER[key] = WhisperModel(model, device="auto", compute_type="int8")
        self.model = _WHISPER[key]
        self.lang = lang.split("-")[0]
        self.name = f"faster-whisper ({model})"

    def __call__(self, x: np.ndarray) -> str:
        segs, _ = self.model.transcribe(x.astype(np.float32), language=self.lang, beam_size=5,
                                        condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segs)


class SphinxASR:
    name = "pocketsphinx (en-us)"

    def __init__(self, lang: str):
        if not lang.lower().startswith("en"):
            raise RuntimeError(f"pocketsphinx backend only covers English, not {lang}")
        from pocketsphinx import Decoder  # type: ignore

        self.decoder = Decoder(samprate=SR, loglevel="FATAL")

    def __call__(self, x: np.ndarray) -> str:
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        d = self.decoder
        d.start_utt()
        d.process_raw(pcm, full_utt=True)
        d.end_utt()
        h = d.hyp()
        return h.hypstr if h else ""


def make_asr(choice: str, lang: str, whisper_model: str):
    errors = []
    order = ["faster-whisper", "pocketsphinx"] if choice == "auto" else [choice]
    for b in order:
        try:
            return (WhisperASR(whisper_model, lang) if b == "faster-whisper" else SphinxASR(lang)), errors
        except Exception as e:  # noqa: BLE001
            errors.append(f"{b}: {type(e).__name__}: {str(e)[:160]}")
    return None, errors


def evaluate(clip: Clip, dub: Dub, ctx: dict) -> MetricResult:
    import jiwer

    th = ctx["thresholds"]["intelligibility"]
    if ctx.get("asr", "auto") == "none":
        return skipped("intelligibility", "ASR disabled with --asr none.")
    asr, errors = make_asr(ctx.get("asr", "auto"), clip.target_lang, ctx.get("whisper_model", "small"))
    if asr is None:
        return skipped("intelligibility", "No ASR backend could load: " + "; ".join(errors))

    res = MetricResult(name="intelligibility", backend=asr.name)
    if errors:
        res.notes.append("Fell back from: " + "; ".join(errors))
    x = ctx["load"](dub.dialogue or dub.audio)
    spans = {row["id"]: (row["dub_start"], row["dub_end"])
             for row in ctx.get("timing_rows", []) if row.get("dub_start") is not None}
    refs, hyps = [], []
    for s in clip.segments:
        if not s.target_text:
            continue
        a, b = spans.get(s.id, (s.start, s.end))
        hyp = asr(slice_seconds(x, a - PAD, b + PAD))
        ref_n, hyp_n = normalize(s.target_text), normalize(hyp)
        refs.append(ref_n)
        hyps.append(hyp_n)
        res.per_segment.append({
            "id": s.id, "reference": s.target_text, "hypothesis": hyp,
            "wer": r(jiwer.wer(ref_n, hyp_n) if ref_n else 0.0),
        })
    if not refs:
        return skipped("intelligibility", "No target_text in the manifest to compare with.")
    wer = jiwer.wer(refs, hyps)
    cer = jiwer.cer(refs, hyps)
    res.summary = {"wer": r(wer), "cer": r(cer), "lines": len(refs)}
    res.checks = {"wer": Check(r(wer), th["max_wer"], "<="), "cer": Check(r(cer), th["max_cer"], "<=")}
    return res
