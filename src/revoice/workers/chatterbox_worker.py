"""Chatterbox Multilingual worker, run in its own Python environment.

Chatterbox pins torch 2.6 and transformers 5.2, which clash with pyannote 4 (torch >= 2.8), so it
lives in a separate venv (`revoice setup chatterbox`) and ReVoice talks to it over stdin/stdout:
one JSON request per line in, one JSON reply per line out. Standard library + chatterbox only.

Request:  {"text": "...", "lang": "nl", "prompt": "/path/ref.wav" | null,
           "exaggeration": 0.5, "cfg_weight": 0.5, "out": "/path/out.wav"}
Reply:    {"ok": true, "sr": 24000, "seconds": 2.31, "text_end": 1.2 | null}  or  {"ok": false, "error": "..."}
"""

import json
import os
import sys
import wave

FRAMES = 25         # speech tokens per second


def stop_after_text(analyzer_class) -> None:
    """End a take soon after its words. Left alone, Chatterbox often goes on for seconds with noise
    or says the line again, most of all when the line is short."""
    import torch
    step = analyzer_class.step

    def step_and_stop(self, logits, next_token=None):
        logits = step(self, logits, next_token)
        done = self.completed_at        # it is then at the last few letters
        if done is not None and self.alignment.shape[0] > done + FRAMES:
            logits = torch.full_like(logits, -(2 ** 15))
            logits[..., self.eos_idx] = 2 ** 15
        return logits

    analyzer_class.step = step_and_stop


def main() -> None:
    # Keep library prints off the reply channel. They start while the model loads.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer
    stop_after_text(AlignmentStreamAnalyzer)
    out.write(json.dumps({"ok": True, "ready": True, "device": device}) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            for layer in model.t3.tfmr.layers:      # every take adds hooks and leaves them behind
                layer.self_attn._forward_hooks.clear()
            wav = model.generate(req["text"], language_id=req["lang"],
                                 audio_prompt_path=req.get("prompt"),
                                 exaggeration=float(req.get("exaggeration", 0.5)),
                                 cfg_weight=float(req.get("cfg_weight", 0.5)))
            pcm = (wav.squeeze(0).clamp(-1, 1).cpu().numpy() * 32767).astype("<i2").tobytes()
            with wave.open(req["out"], "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(model.sr)
                w.writeframes(pcm)
            done = model.t3.patched_model.alignment_stream_analyzer.completed_at
            reply = {"ok": True, "sr": model.sr, "seconds": len(pcm) / 2 / model.sr,
                     "text_end": None if done is None else done / FRAMES}
        except Exception as e:  # report and keep serving
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
