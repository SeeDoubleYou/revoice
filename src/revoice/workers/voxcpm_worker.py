"""VoxCPM2 worker, run in its own Python environment (`revoice setup voxcpm`).

One JSON request per line in, one JSON reply per line out. Standard library, numpy + voxcpm only.

Request:  {"text": "...", "reference": "/path/voice.wav" | null, "prompt": "/path/said.wav" | null,
           "prompt_text": "what is said in prompt" | null, "seed": 0, "out": "/path/out.wav"}
Reply:    {"ok": true, "sr": 48000, "seconds": 2.31}  or  {"ok": false, "error": "..."}
"""

import json
import os
import sys
import wave

# The room the model reserves for one take, voice samples included. Its own 8192 needs 8 GB of
# graphics memory; this fits in 6 GB and still leaves minutes of speech.
MAX_TOKENS = 1536


def reserve_less(model_class) -> None:
    setup_cache = model_class.setup_cache

    def smaller(self, batch_size, max_length, *args, **kw):
        return setup_cache(self, batch_size, min(max_length, MAX_TOKENS), *args, **kw)

    model_class.setup_cache = smaller


def main() -> None:
    # Keep library prints off the reply channel. They start while the model loads.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = os.fdopen(os.dup(0), encoding="utf-8")

    import numpy as np
    import torch
    from voxcpm import VoxCPM
    from voxcpm.modules.minicpm4.model import MiniCPMModel

    device, model_path = sys.argv[1], sys.argv[2]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    reserve_less(MiniCPMModel)
    model = VoxCPM(model_path, enable_denoiser=False, optimize=False, device=device)
    rate = model.tts_model.sample_rate
    out.write(json.dumps({"ok": True, "ready": True, "device": device}) + "\n")
    out.flush()
    for line in requests:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            torch.manual_seed(req.get("seed", 0))
            np.random.seed(req.get("seed", 0))
            wav = model.generate(text=req["text"], reference_wav_path=req.get("reference"),
                                 prompt_wav_path=req.get("prompt"),
                                 prompt_text=req.get("prompt_text"),
                                 cfg_value=2.0, inference_timesteps=10, max_len=MAX_TOKENS // 2)
            pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
            with wave.open(req["out"], "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(pcm)
            reply = {"ok": True, "sr": rate, "seconds": len(pcm) / 2 / rate}
        except Exception as e:  # report and keep serving
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
