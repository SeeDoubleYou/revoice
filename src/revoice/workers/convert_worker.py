"""Voice conversion worker, run in the Chatterbox environment: the same performance in another voice.

One JSON request per line in, one JSON reply per line out. Standard library + chatterbox only.

Request:  {"audio": "/path/performance.wav", "voice": "/path/reference.wav", "out": "/path/out.wav"}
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
    requests = os.fdopen(os.dup(0), encoding="utf-8")

    import torch
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.vc import ChatterboxVC
    from huggingface_hub import hf_hub_download

    device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = S3Gen()     # the .pt file is the one the text-to-speech model downloads too
    model.load_state_dict(torch.load(hf_hub_download("ResembleAI/chatterbox", "s3gen.pt"),
                                     map_location="cpu", weights_only=True), strict=False)
    vc = ChatterboxVC(model.to(device).eval(), device)
    voice = None
    out.write(json.dumps({"ok": True, "ready": True, "device": device}) + "\n")
    out.flush()
    for line in requests:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req["voice"] != voice:
                vc.set_target_voice(req["voice"])
                voice = req["voice"]
            wav = vc.generate(req["audio"])
            pcm = (wav.squeeze(0).clamp(-1, 1).cpu().numpy() * 32767).astype("<i2").tobytes()
            with wave.open(req["out"], "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(vc.sr)
                w.writeframes(pcm)
            reply = {"ok": True, "sr": vc.sr, "seconds": len(pcm) / 2 / vc.sr}
        except Exception as e:  # report and keep serving
            voice = None
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
