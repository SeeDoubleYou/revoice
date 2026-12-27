"""Stage 1: split the soundtrack into voices (dialogue and singing) and the music-and-effects bed."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import dsp, media
from ..atomic import write_text
from .base import OutOfCredits, Separator, Stems, env, module_missing
from .rest import HTTPError, download, request_json, used_up


class DemucsSeparator(Separator):
    """Hybrid Transformer Demucs (htdemucs_ft), run locally. Splits vocals from everything else.

    Demucs is trained on music, so it treats dialogue as vocals well but leaves a little room tone
    and reverb tail in the background; the AudioShake dialogue model is cleaner (premium)."""

    name = "demucs"
    tier = "standard"
    description = "Demucs htdemucs_ft on this computer (GPU recommended)"
    model = "htdemucs_ft"

    @classmethod
    def check(cls, ctx=None):
        return module_missing("demucs", "local")

    def separate(self, mix: Path, out_dir: Path) -> Stems:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = get_model(self.model)
        model.eval()
        device = self.ctx.device if self.ctx.device in ("cuda", "mps") else "cpu"
        model.to(device)
        audio = media.load_audio(mix, channels=2, sr=model.samplerate)
        wav = torch.from_numpy(audio.T.copy())
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        # In 10-minute blocks, so that a feature film fits in memory.
        block = model.samplerate * 600
        voc_parts, rest_parts = [], []
        n_blocks = max(1, -(-wav.shape[1] // block))
        vocals_idx = model.sources.index("vocals")
        for b in range(n_blocks):
            # The sound stays in the computer's memory: `apply_model` brings over a few seconds at a
            # time. All of it on a 6 GB card overfills that, and then it takes many times as long.
            chunk = ((wav[:, b * block:(b + 1) * block] - mean) / std)[None]
            with torch.no_grad():
                est = apply_model(model, chunk, shifts=1, split=True, overlap=0.25,
                                  progress=False, device=device)[0]
            est = est * std + mean
            voc = est[vocals_idx]
            rest = est.sum(0) - voc
            voc_parts.append(voc.cpu().numpy().T)
            rest_parts.append(rest.cpu().numpy().T)
            self.ctx.progress.emit("separate", (b + 1) / n_blocks)
        vocals = np.concatenate(voc_parts)
        rest = np.concatenate(rest_parts)
        if model.samplerate != media.SR:
            vocals = _resample(vocals, model.samplerate, media.SR)
            rest = _resample(rest, model.samplerate, media.SR)
        return Stems(dialogue=media.save_audio(out_dir / "dialogue.wav", vocals),
                     background=media.save_audio(out_dir / "background.wav", rest))


def _resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    import torch
    import torchaudio.functional as F
    t = torch.from_numpy(audio.T.copy())
    return F.resample(t, sr_from, sr_to).numpy().T


class AudioShakeSeparator(Separator):
    """AudioShake dialogue / music-and-effects separation API, built for dubbing."""

    name = "audioshake"
    tier = "premium"
    description = "AudioShake dialogue + music/effects API (paid, needs AUDIOSHAKE_API_KEY)"
    base = "https://api.audioshake.ai"

    @classmethod
    def check(cls, ctx=None):
        return None if env("AUDIOSHAKE_API_KEY") else "set AUDIOSHAKE_API_KEY"

    def separate(self, mix: Path, out_dir: Path) -> Stems:
        headers = {"x-api-key": env("AUDIOSHAKE_API_KEY") or ""}
        # A task is paid when it starts. Its number is kept, so that a dub that was stopped while
        # waiting picks up the same task instead of paying for another.
        note = out_dir / "audioshake.json"
        try:
            task = json.loads(note.read_text(encoding="utf-8"))
            request_json("GET", f"{self.base}/tasks/{task['id']}", headers=headers)
        except (OSError, ValueError, KeyError):
            task = self._start(mix, out_dir, headers)
        except HTTPError as e:
            if e.status != 404:
                raise
            task = self._start(mix, out_dir, headers)
        write_text(note, json.dumps({"id": task["id"]}))
        targets = self._wait(task["id"], headers)
        failed = [x for x in targets if x.get("status") != "completed" or not x.get("output")]
        if failed:
            note.unlink(missing_ok=True)        # this one is lost: the next try starts another
            why = str(failed[0].get("error"))
            if used_up(why):
                raise OutOfCredits("AudioShake", why)
            raise RuntimeError(f"AudioShake {failed[0].get('model')} failed: {why}")
        out: dict[str, Path] = {}
        for x in targets:
            raw = download(x["output"][0]["link"], out_dir / f"as_{x['model']}.wav")
            out[x["model"]] = media.save_audio(out_dir / f"{x['model']}.wav",
                                               media.load_audio(raw, channels=2))
        note.unlink(missing_ok=True)
        return Stems(dialogue=out["dialogue"], background=out["music_fx"])

    def _start(self, mix: Path, out_dir: Path, headers: dict) -> dict:
        upload = out_dir / "upload.flac"
        media.save_audio(upload, media.load_audio(mix, channels=2))
        asset = request_json("POST", f"{self.base}/assets", headers=headers,
                             files={"file": upload}, timeout=3600)
        upload.unlink(missing_ok=True)
        return request_json("POST", f"{self.base}/tasks", headers=headers, json_body={
            "assetId": asset["id"],
            "targets": [{"model": "dialogue", "formats": ["wav"]},
                        {"model": "music_fx", "formats": ["wav"]}],
        })

    def _wait(self, task: str, headers: dict) -> list[dict]:
        started = time.monotonic()
        while True:
            t = request_json("GET", f"{self.base}/tasks/{task}", headers=headers)
            targets = t.get("targets", [])
            done = [x for x in targets if x.get("status") in ("completed", "error")]
            self.ctx.progress.emit("separate", 0.1 + 0.8 * len(done) / max(1, len(targets)))
            if targets and len(done) == len(targets):
                return targets
            if time.monotonic() - started > 4 * 3600:
                raise RuntimeError("AudioShake task did not finish within 4 hours")
            time.sleep(10)


class MixedSeparator(Separator):
    """Demucs for the whole film, AudioShake for the scenes where that goes wrong.

    Demucs takes bangs, crashes and crowds for voices, and they then disappear with the original
    line. In quiet scenes the two are as good as each other. So Demucs goes first, the scenes with
    the most noise among its voices go to AudioShake in one piece, and the results are joined."""

    name = "mixed"
    tier = "premium"
    description = "Demucs, and AudioShake for the loudest scenes only (paid, needs AUDIOSHAKE_API_KEY)"
    FADE = 0.05             # seconds in which one goes over into the other

    @classmethod
    def check(cls, ctx=None):
        return DemucsSeparator.check(ctx) or AudioShakeSeparator.check(ctx)

    def separate(self, mix: Path, out_dir: Path) -> Stems:
        whole, note = self._free(mix, out_dir / "free"), out_dir / "mixed.json"
        scenes = dsp.noisy_scenes(media.load_audio(whole.dialogue, channels=1, sr=16_000)[:, 0],
                                  16_000, self.ctx.options.audioshake_minutes * 60)
        if not scenes:
            self.ctx.progress.info("separate", "no loud scenes, so nothing went to AudioShake")
            return Stems(*(media.save_audio(out_dir / p.name, media.load_audio(p, channels=2))
                           for p in (whole.dialogue, whole.background)))
        seconds = sum(b - a for a, b in scenes)
        self.ctx.progress.info("separate", f"{len(scenes)} loud scenes go to AudioShake, "
                                           f"{seconds / 60:.1f} minutes together")
        paid = self._paid(mix, scenes, out_dir / "paid", note)
        spans = [(int(a * media.SR), int(b * media.SR)) for a, b in scenes]
        out = []
        for free, better in ((whole.dialogue, paid.dialogue), (whole.background, paid.background)):
            sound, piece = media.load_audio(free, channels=2), media.load_audio(better, channels=2)
            out.append(media.save_audio(out_dir / free.name,
                                        dsp.put_back(sound, piece, spans, int(self.FADE * media.SR))))
        return Stems(*out)

    def _free(self, mix: Path, folder: Path) -> Stems:
        """Demucs for all of it, unless a run that was stopped while waiting has it already."""
        done = Stems(folder / "dialogue.wav", folder / "background.wav")
        if all(p.exists() and p.stat().st_mtime >= mix.stat().st_mtime
               for p in (done.dialogue, done.background)):
            return done
        return DemucsSeparator(self.ctx).separate(mix, folder)

    def _paid(self, mix: Path, scenes: list[tuple[float, float]], folder: Path, note: Path) -> Stems:
        """AudioShake for these scenes, once: a task that was paid for is never started again."""
        asked = json.dumps({"scenes": scenes, "of": mix.stat().st_mtime})
        done = Stems(folder / "dialogue.wav", folder / "music_fx.wav")
        try:
            same = note.read_text(encoding="utf-8") == asked
        except OSError:
            same = False
        if not same:
            for p in (folder / "audioshake.json", done.dialogue, done.background):
                p.unlink(missing_ok=True)
            write_text(note, asked)
        elif done.dialogue.exists() and done.background.exists():
            return done
        folder.mkdir(parents=True, exist_ok=True)
        joined = media.save_audio(folder / "scenes.wav", np.concatenate(
            [media.load_audio(mix, channels=2, start=a, end=b) for a, b in scenes]))
        return AudioShakeSeparator(self.ctx).separate(joined, folder)


class NoSeparation(Separator):
    """No separation: the whole soundtrack counts as dialogue and the background is silent, so music
    and effects drop out under every dubbed line. Only for tests and quick previews."""

    name = "none"
    tier = "fallback"
    description = "no separation (music drops out under dubbed lines; previews only)"

    def separate(self, mix: Path, out_dir: Path) -> Stems:
        audio = media.load_audio(mix, channels=2)
        return Stems(dialogue=media.save_audio(out_dir / "dialogue.wav", audio),
                     background=media.save_audio(out_dir / "background.wav",
                                                 np.zeros_like(audio)))
