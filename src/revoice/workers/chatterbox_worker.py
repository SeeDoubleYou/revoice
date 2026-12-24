"""Chatterbox Multilingual worker, run in its own Python environment.

Chatterbox pins torch 2.6 and transformers 5.2, which clash with pyannote 4 (torch >= 2.8), so it
lives in a separate venv (`revoice setup chatterbox`) and ReVoice talks to it over stdin/stdout:
one JSON request per line in, one JSON reply per line out. Standard library + chatterbox only.

Request:  {"text": "...", "lang": "nl", "prompt": "/path/ref.wav" | null,
           "exaggeration": 0.5, "cfg_weight": 0.5, "out": "/path/out.wav"}
Reply:    {"ok": true, "sr": 24000, "seconds": 2.31}  or  {"ok": false, "error": "..."}
"""

import json
import os
import sys
import wave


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
    out.write(json.dumps({"ok": True, "ready": True, "device": device}) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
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
            reply = {"ok": True, "sr": model.sr, "seconds": len(pcm) / 2 / model.sr}
        except Exception as e:  # report and keep serving
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
