"""End-to-end runs on a generated clip, with offline engines (no models, no network)."""

import json
import subprocess

import pytest

from revoice import dub, engines
from revoice.cli import main
from revoice.media import load_audio, probe


class FakeTranslator(engines.Translator):
    """Long first candidate, so the fit loop has to shorten; records what it was asked."""

    name = "fake"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.shortened = []

    def name_speakers(self, script):
        return {"S1": "Kevin"}

    def translate(self, script, lines):
        return {ln.id: [ln.hint or ln.source, "Short line."] for ln in lines}

    def shorten(self, script, line, current, ratio):
        self.shortened.append(line.id)
        return ["Tiny."]


def _run(clip, ext_engines=None, **kw):
    job = dub(clip, "en", source_lang="nl", **kw)
    job.engine_overrides = {
        "separator": engines.NoSeparation(job.ctx),
        "transcriber": engines.SubtitleTranscriber(job.ctx, clip.with_name("clip.nl.srt")),
        "diarizer": engines.SingleSpeaker(job.ctx),
        "translator": FakeTranslator(job.ctx),
        "voice": engines.PlaceholderVoice(job.ctx),
        **(ext_engines or {}),
    }
    return job, job.run()


def test_dub_end_to_end_mp4(clip):
    events = []
    job, res = _run(clip)
    out = res.output
    assert out == clip.with_name("clip.en.mp4") and out.exists()
    info = probe(out)
    audio = info.of("audio")
    assert len(audio) == 2
    assert audio[0].language == "eng" and audio[0].default
    assert not audio[1].default
    assert info.of("subtitle")
    assert abs(info.duration - probe(clip).duration) < 0.2
    assert out.with_suffix(".srt").exists()

    script = job.script()
    kinds = [u.kind for u in script.utterances]
    assert kinds == ["speech", "speech", "nonverbal"]       # the laugh keeps the original voice
    assert script.speakers["S1"].name == "Kevin"
    assert script.utterances[0].hint == "Where did everyone go?"
    for u in script.speech():
        assert u.render and u.render.duration <= u.duration + 0.6
    assert res.dubbed == 2

    manifest = json.loads((job.dir / "bench" / "manifest.yaml").read_text())
    assert manifest["dubs"][0]["dialogue"].endswith("dub_dialogue.flac")
    assert len(manifest["segments"]) == 2
    del events


def test_resume_skips_finished_steps_and_reuses_renders(clip):
    job, _ = _run(clip)
    renders = {u.id: u.render.key for u in job.script().speech()}
    seen = []
    job2 = dub(clip, "en", source_lang="nl", on_event=lambda e: seen.append(e.message))
    job2.run()
    assert job2.dir == job.dir
    assert seen.count("already done (resumed)") == 6
    # Redo only the voice step: same text, same voice -> same cache keys, nothing re-synthesized.
    job3 = dub(clip, "en", source_lang="nl")
    job3.engine_overrides = {"voice": engines.PlaceholderVoice(job3.ctx)}
    job3.reset_from("voice")
    job3.run()
    assert {u.id: u.render.key for u in job3.script().speech()} == renders


def test_dub_into_mkv_keeps_subtitles(tmp_path):
    from conftest import make_clip
    src = make_clip(tmp_path, ".mp4")
    mkv = tmp_path / "clip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i",
                    str(tmp_path / "clip.nl.srt"), "-map", "0", "-map", "1", "-c", "copy",
                    "-metadata:s:s:0", "language=dut", str(mkv)], check=True)
    src.unlink()
    job, res = _run(mkv)
    info = probe(res.output)
    assert res.output.suffix == ".mkv"
    langs = [s.language for s in info.of("subtitle")]
    assert langs[0] == "eng" and "dut" in langs
    assert [s.title for s in info.of("audio")][0].endswith("(ReVoice AI dub)")


def test_original_voice_is_muted_under_dubbed_lines(clip):
    job, res = _run(clip)
    dub_track = load_audio(res.output, stream=1, channels=1, sr=16000)[:, 0]
    orig_dialogue = load_audio(job.dir / "out" / "original_dialogue.flac", channels=1,
                               sr=16000)[:, 0]
    dub_voice = load_audio(job.dir / "out" / "dub_dialogue.flac", channels=1, sr=16000)[:, 0]
    import numpy as np
    # During line 2 the output should follow the dub voice, not the original voice.
    a, b = int(3.2 * 16000), int(4.5 * 16000)
    out = dub_track[a:b]
    def corr(x, y):
        n = min(len(x), len(y))
        return abs(np.corrcoef(x[:n], y[:n])[0, 1])
    assert corr(out, dub_voice[a:b]) > corr(out, orig_dialogue[a:b])


def test_fit_loop_asks_translator_for_shorter_lines(clip):
    tr_holder = {}

    def make(job):
        tr = FakeTranslator(job.ctx)
        tr_holder["tr"] = tr
        return tr

    job = dub(clip, "en", source_lang="nl")
    tr = make(job)
    job.engine_overrides = {
        "separator": engines.NoSeparation(job.ctx),
        "transcriber": engines.SubtitleTranscriber(job.ctx, clip.with_name("clip.nl.srt")),
        "diarizer": engines.SingleSpeaker(job.ctx),
        "translator": tr,
        "voice": engines.PlaceholderVoice(job.ctx),
    }
    # Make every first candidate absurdly long so it cannot fit.
    tr.translate = lambda script, lines: {
        ln.id: [" ".join(["word"] * 30), "Short line."] for ln in lines}
    job.run()
    texts = [u.translation for u in job.script().speech()]
    assert all(len(t.split()) <= 3 for t in texts), texts


def test_cli_estimate_and_doctor(clip, capsys):
    assert main([str(clip), "--to", "en", "--from", "nl", "--estimate"]) == 0
    out = capsys.readouterr().out
    assert "clip.en.mp4" in out and "voice" in out
    assert main(["doctor", "--to", "nl"]) == 0
    assert "chatterbox" in capsys.readouterr().out


def test_cli_full_run_with_engine_flags(clip, capsys):
    code = main([str(clip), "--to", "English", "--from", "nl",
                 "--engine", "voice=placeholder", "--engine", "translator=hints",
                 "--engine", "separator=none", "--engine", "transcriber=subtitles",
                 "--engine", "diarizer=single"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Done in" in out and clip.with_name("clip.en.mp4").exists()


def test_part_of_a_film(clip):
    job, res = _run(clip, start="0:02.8", length=3)
    assert res.output == clip.with_name("clip 0.02-0.05.en.mp4")
    info = probe(res.output)
    assert abs(info.duration - 3) < 0.2 and len(info.of("audio")) == 2
    # Subtitles are cut with the film and timed from the start of the part.
    assert "00:00:00,200 --> 00:00:02,700" in (job.dir / "subs" / "part.nl.srt").read_text()
    assert dub(clip, "en", source_lang="nl").dir != job.dir     # the whole film is another job
    with pytest.raises(ValueError, match="only 0:0"):
        dub(clip, "en", start=60).run()
    with pytest.raises(ValueError, match="not a time"):
        dub(clip, "en", start="soon")


def _offline(clip, **kw):
    return dub(clip, "en", source_lang="nl", voice="placeholder", translator="hints",
               separator="none", transcriber="subtitles", diarizer="single", **kw)


def test_says_first_when_nothing_can_be_translated(clip):
    hint = clip.with_name("clip.en.srt")
    text = hint.read_text(encoding="utf-8")
    hint.unlink()
    job = _offline(clip)
    with pytest.raises(engines.EngineUnavailable, match="no English subtitles"):
        job.run()
    assert job.state["done"] == []              # before any slow step
    hint.write_text(text, encoding="utf-8")
    with pytest.raises(engines.EngineUnavailable, match="no lines in this part"):
        _offline(clip, start=6).run()
    assert _offline(clip).run().dubbed == 2


def test_a_dub_that_got_no_translation_tries_again(clip):
    """An earlier version finished translating with nothing, then failed on empty subtitles."""
    job = _offline(clip)
    job.run()
    script = job.script()
    for u in script.utterances:
        u.translation = u.render = None
    script.save(job.script_path)
    job.state["done"].remove("mix")
    job._save_state()
    assert _offline(clip).run().dubbed == 2


def test_a_clip_without_speech_is_still_written(clip):
    clip.with_name("clip.nl.srt").write_text(
        "1\n00:00:06,000 --> 00:00:08,000\nHahaha!\n", encoding="utf-8")
    res = _offline(clip).run()
    assert res.dubbed == 0 and not probe(res.output).of("subtitle")


def test_cli_rejects_same_language(clip, capsys):
    code = main([str(clip), "--to", "nl", "--from", "nl", "--engine", "voice=placeholder",
                 "--engine", "separator=none", "--engine", "transcriber=subtitles",
                 "--engine", "diarizer=single", "--engine", "translator=hints"])
    assert code == 1
    assert "already in Dutch" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["Klingon"])
def test_cli_unknown_language(clip, bad, capsys):
    assert main([str(clip), "--to", bad]) == 2


FAKE_TORCH = """
class _cuda:
    @staticmethod
    def is_available():
        return False
cuda = _cuda()
"""

FAKE_CHATTERBOX = """
import numpy as np

class _T:
    def __init__(self, a): self.a = a
    def squeeze(self, i): return self
    def clamp(self, lo, hi): return _T(np.clip(self.a, lo, hi))
    def cpu(self): return self
    def numpy(self): return self.a

class _Any:
    def __init__(self, **kw): self.__dict__.update(kw)

class ChatterboxMultilingualTTS:
    sr = 24000
    t3 = _Any(tfmr=_Any(layers=[]),
              patched_model=_Any(alignment_stream_analyzer=_Any(completed_at=None)))
    @classmethod
    def from_pretrained(cls, device):
        return cls()
    def generate(self, text, language_id, audio_prompt_path=None, exaggeration=0.5,
                 cfg_weight=0.5):
        assert language_id == "en" and 0.3 <= exaggeration <= 0.8
        n = int(0.25 * len(text.split()) * self.sr)
        t = np.arange(n) / self.sr
        return _T(0.2 * np.sin(2 * np.pi * 150 * t))
"""


@pytest.mark.skipif(__import__("os").name == "nt", reason="uses a shell wrapper")
def test_chatterbox_engine_talks_to_worker(clip, tmp_path, monkeypatch):
    """The real worker script, with stand-ins for torch and chatterbox."""
    import sys
    fake = tmp_path / "fake_site"
    (fake / "chatterbox").mkdir(parents=True)
    (fake / "torch").mkdir()
    (fake / "torch" / "__init__.py").write_text(FAKE_TORCH)
    (fake / "chatterbox" / "__init__.py").write_text("")
    (fake / "chatterbox" / "mtl_tts.py").write_text(FAKE_CHATTERBOX)
    inside = fake / "chatterbox" / "models" / "t3" / "inference"
    inside.mkdir(parents=True)
    (inside / "alignment_stream_analyzer.py").write_text(
        "class AlignmentStreamAnalyzer:\n    def step(self, logits, next_token=None):\n"
        "        return logits\n")
    wrapper = tmp_path / "py.sh"
    wrapper.write_text(f"#!/bin/sh\nPYTHONPATH={fake} exec {sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setenv("REVOICE_CHATTERBOX_PYTHON", str(wrapper))
    assert engines.ChatterboxVoice.check() is None
    job = dub(clip, "en", source_lang="nl")
    voice = engines.ChatterboxVoice(job.ctx)
    _, res = _run(clip, {"voice": voice})
    assert res.dubbed == 2
    assert voice._proc is None      # cleaned up after the voice step
    assert all(u.render.engine == "chatterbox" for u in job.script().speech())


FAKE_VOXCPM = """
import json, os
import numpy as np

class VoxCPM:
    def __init__(self, path, enable_denoiser, optimize, device):
        self.tts_model = type("M", (), {"sample_rate": 48000})()
    def generate(self, text, reference_wav_path=None, prompt_wav_path=None, prompt_text=None, **kw):
        assert os.path.exists(reference_wav_path)
        assert (prompt_wav_path is None) == (prompt_text is None)
        with open(os.environ["VOX_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps([text, prompt_wav_path and os.path.basename(prompt_wav_path)]) + "\\n")
        n = int(0.25 * len(text.split()) * 48000)
        return 0.2 * np.sin(2 * np.pi * 150 * np.arange(n) / 48000)
"""


@pytest.fixture
def vox(clip, tmp_path, monkeypatch):
    """The real worker script, with stand-ins for torch and voxcpm."""
    import sys

    from revoice import setup
    from revoice.workers import voxcpm_worker
    fake = tmp_path / "fake_site"
    model = fake / "voxcpm" / "modules" / "minicpm4"
    model.mkdir(parents=True)
    (fake / "torch.py").write_text(FAKE_TORCH + "manual_seed = lambda n: None\n")
    (fake / "voxcpm" / "__init__.py").write_text(FAKE_VOXCPM)
    for d in (model.parent, model):
        (d / "__init__.py").write_text("")
    (model / "model.py").write_text("class MiniCPMModel:\n    def setup_cache(self, b, n): pass\n")
    log = tmp_path / "vox.log"
    monkeypatch.setattr(setup, "voxcpm_ready", lambda: True)
    monkeypatch.setattr(setup, "voxcpm_command", lambda device: (
        [sys.executable, voxcpm_worker.__file__, device, "model"],
        {"PYTHONPATH": str(fake), "VOX_LOG": str(log)}))
    said = lambda: [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]  # noqa: E731
    return engines.VoxCPMVoice(dub(clip, "en", source_lang="nl").ctx), said


def test_voxcpm_speaks_every_line_from_a_sample_in_the_new_language(clip, vox):
    voice, said = vox
    job, res = _run(clip, {"voice": voice})
    assert res.dubbed == 2 and voice._proc is None
    samples = [t for t, prompt in said() if prompt is None]
    lines = [(t, prompt) for t, prompt in said() if prompt]
    assert samples and all(t.startswith("I was going to leave early") for t in samples)
    assert len(lines) >= 2 and all(prompt.endswith(".en.wav") for _, prompt in lines)


def test_unclear_takes_are_recorded_again_and_the_clearest_is_kept(clip, vox, monkeypatch):
    voice, _ = vox
    rounds = iter([[0.5, 1.0], [0.7], [0.6]])      # line 1: better the second time, worse the third
    asked = []

    def clarity(self, takes, lang):
        asked.append([str(p) for p, _ in takes])
        return next(rounds)
    monkeypatch.setattr(engines.TakeListener, "check", lambda self: None)
    monkeypatch.setattr(engines.TakeListener, "clarity", clarity)
    job, res = _run(clip, {"voice": voice})
    first, second = job.script().speech()
    assert [len(a) for a in asked] == [2, 1, 1]
    assert asked[1] != asked[2] and str(job.dir / first.render.path) == asked[1][0]
    assert any(f.startswith("unclear") for f in first.flags) and not second.flags


def test_a_paid_voice_records_only_what_was_unclear_when_it_was_played(clip, vox, monkeypatch):
    """The first line lost its words on the way to their own voice, the second was played badly."""
    voice, _ = vox
    played, reused, heard = [], [], []
    monkeypatch.setattr(voice, "recording", lambda u: clip, raising=False)
    monkeypatch.setattr(voice, "same_recording", lambda u, take: reused.append((u.id, take)),
                        raising=False)
    rounds = iter([[0.5, 0.4], [1.0, 0.4], [1.0, 1.0]])

    def clarity(self, takes, lang):
        heard.append(len(takes))
        played.append(all(p == clip for p, _ in takes))
        return next(rounds)
    monkeypatch.setattr(engines.TakeListener, "check", lambda self: None)
    monkeypatch.setattr(engines.TakeListener, "clarity", clarity)
    job, _ = _run(clip, {"voice": voice})
    first, second = job.script().speech()
    assert reused == [(first.id, 0)] and heard == [2, 2, 2] and played == [False, True, False]
    assert first.take and second.take and not first.flags and not second.flags


class _Msg:
    def __init__(self, payload):
        self.stop_reason = "end_turn"
        self.usage = type("U", (), {"input_tokens": 10, "output_tokens": 5})()
        self.content = [type("B", (), {"type": "text", "text": json.dumps(payload)})()]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def get_final_message(self):
        return self


class _FakeClaude:
    def __init__(self):
        self.calls = []
        self.beta = type("Beta", (), {})()
        self.beta.messages = self

    def stream(self, **kw):
        self.calls.append(kw)
        task = kw["messages"][0]["content"]
        schema = kw["output_config"]["format"]["schema"]
        if "glossary" in schema["properties"]:
            return _Msg({"glossary": [{"term": "Parijs", "translation": "Paris"}],
                         "address": [], "speaker_names": [{"speaker": "S1", "name": "Kevin"}]})
        if "splits" in schema["properties"]:
            return _Msg({"people": [{"name": "Kate", "kind": "woman"}],
                         "lines": [{"id": "1", "who": "Kate"}], "splits": []})
        if "lines" in schema["properties"]:
            import re
            ids = re.findall(r"- id (\S+) \|", task)
            return _Msg({"lines": [{"id": i, "candidates": [f"Line {i} long version here",
                                                            f"Line {i}"]} for i in ids]})
        return _Msg({"candidates": ["Short."]})


def test_claude_translator_request_shape(clip, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    job = dub(clip, "en", source_lang="nl")
    tr = engines.ClaudeTranslator(job.ctx)
    fake = _FakeClaude()
    tr.client = fake
    _, res = _run(clip, {"translator": tr})
    first = fake.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["fallbacks"] == "default"
    assert first["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert "Waar is iedereen gebleven?" in first["system"][1]["text"]
    chunk = fake.calls[2]["messages"][0]["content"]     # after who says what, and the names
    assert "subtitle hint: Where did everyone go?" in chunk
    assert "Parijs -> Paris" in fake.calls[2]["system"][1]["text"]
    script = job.script()
    assert script.speaker(script.utterances[0].speaker).name == "Kate"
    used = json.loads((job.dir / "usage.json").read_text())["claude"]
    assert used["requests"] == len(fake.calls) and used["input_tokens"] == 10 * len(fake.calls)
    assert all(u.translation for u in script.speech())


def test_claude_is_asked_through_the_real_sdk(clip, monkeypatch):
    """The SDK itself refuses some requests before sending them, which a stand-in client hides."""
    import anthropic
    import httpx2
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    job = dub(clip, "en", source_lang="nl")
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        usage = {"input_tokens": 1, "output_tokens": 1}
        text = json.dumps({"candidates": ["Short."]})
        events = [
            {"type": "message_start", "message": {
                "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": usage},
            {"type": "message_stop"}]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    tr = engines.ClaudeTranslator(job.ctx)
    tr.client = anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(answer)))
    from revoice.engines.base import LineRequest
    from revoice.script import Script
    line = LineRequest(id="1", speaker="S1", source="Waar is iedereen?", seconds=1.0)
    assert tr.shorten(Script(source_lang="nl", target_lang="en"), line, "Where is everybody?", 1.4) \
        == ["Short."]
    assert sent[0]["stream"] is True and sent[0]["fallbacks"] == "default"


def test_elevenlabs_voice_flow(clip, monkeypatch, tmp_path):
    """Clone per speaker, synthesize per line, delete the clones afterwards (HTTP mocked)."""
    import subprocess
    from revoice.engines import voice as voice_mod
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=200:duration=0.8", str(mp3)], check=True)
    calls = []

    def fake_request_json(method, url, **kw):
        calls.append((method, url))
        return {"voice_id": "v123"}

    bodies = []

    def fake_request(method, url, **kw):
        calls.append((method, url))
        if method == "POST":
            bodies.append(kw["json_body"])
        return mp3.read_bytes() if method == "POST" else b""

    monkeypatch.setattr(voice_mod, "request_json", fake_request_json)
    monkeypatch.setattr(voice_mod, "request", fake_request)
    job = dub(clip, "en", source_lang="nl")
    _, res = _run(clip, {"voice": engines.ElevenLabsVoice(job.ctx)})
    assert res.dubbed == 2
    assert ("POST", "https://api.elevenlabs.io/v1/voices/add") in calls
    assert sum(1 for m, u in calls if "/text-to-speech/v123" in u) == 2
    assert all(b["model_id"] == "eleven_v4" and "style" not in b["voice_settings"]
               and b["language_code"] == "en" for b in bodies)
    assert ("DELETE", "https://api.elevenlabs.io/v1/voices/v123") in calls


FAKE_CONVERTER = """
import json, shutil, sys
print(json.dumps({"ok": True}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    shutil.copy(r["audio"], r["out"])
    print(json.dumps({"ok": True}), flush=True)
"""


def test_dialogue_voices_play_the_scene_together_and_send_only_text(clip, monkeypatch, tmp_path):
    import base64
    import subprocess
    import sys

    from revoice.engines import voice as voice_mod
    mp3 = tmp_path / "scene.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=200:duration=6", str(mp3)], check=True)
    worker = tmp_path / "convert.py"
    worker.write_text(FAKE_CONVERTER)
    played = []

    def fake_json(method, url, **kw):
        if "/shared-voices" in url:
            return {"voices": [{"voice_id": f"stock{i}", "free_users_allowed": True}
                               for i in range(3)]}
        assert url.endswith("/text-to-dialogue/with-timestamps?output_format=mp3_44100_128")
        assert "files" not in kw
        played.append([x["text"] for x in kw["json_body"]["inputs"]])
        return {"audio_base64": base64.b64encode(mp3.read_bytes()).decode(), "voice_segments": [
            {"dialogue_input_index": i, "start_time_seconds": 0.9 * i,
             "end_time_seconds": 0.9 * i + 0.8} for i in range(len(played[-1]))]}

    monkeypatch.setattr(engines.TakeListener, "check", lambda self: "a tone has no words")
    monkeypatch.setattr(voice_mod, "request_json", fake_json)
    monkeypatch.setattr(voice_mod.DialogueVoice, "_command",
                        lambda self, device: ([sys.executable, str(worker)], {}))
    voice = engines.DialogueVoice(dub(clip, "en", source_lang="nl").ctx)
    job, res = _run(clip, {"voice": voice})
    assert res.dubbed == 2 and voice._proc is None
    assert len(played) == 1 and len(played[0]) == 2         # one conversation, not two lines
    # Other words for the first line: played again with the line after it.
    script = job.script()
    first, second = script.speech()
    first.translation = "Everybody left"
    script.save(job.script_path)
    line, _ = job.rerender_line(first.id)
    job.close_review()
    assert [x.split("] ")[-1] for x in played[1]] == ["Everybody left", second.translation]
    assert line.render.key != first.render.key


def test_long_films_are_played_scene_by_scene(clip, monkeypatch):
    from revoice.script import Utterance
    voice = engines.DialogueVoice(dub(clip, "en", source_lang="nl").ctx)
    voice._cast = {f"S{i}": f"v{i}" for i in range(12)}
    lines, t = [], 0.0
    for i in range(120):
        t += 30.0 if i % 25 == 0 else 2.0
        lines.append(Utterance(str(i), t, t + 1.5, f"S{i % 3}", "", translation="x" * 60))
    scenes = []
    monkeypatch.setattr(voice, "_perform", lambda pairs, only: scenes.append([u.id for u, _ in pairs]))
    voice.perform(lines)
    assert [i for s in scenes for i in s] == [u.id for u in lines]
    assert all(60 * len(s) <= voice.LETTERS for s in scenes)
    assert all(int(s[0]) % 25 == 0 for s in scenes)         # cut at the long silences
    scenes.clear()
    voice.perform([Utterance(str(i), i, i + 1, f"S{i}", "", translation="Hi") for i in range(12)])
    assert [len(s) for s in scenes] == [10, 2]


def _next(job, clip, length=None):
    """The part after `job`, with the same offline engines."""
    from revoice import parts
    opts = parts.carry_on(job.dir, length)
    new = dub(clip, "en", options=opts)
    new.engine_overrides = {
        "separator": engines.NoSeparation(new.ctx),
        "transcriber": engines.SubtitleTranscriber(new.ctx, new.dir / "subs" / "part.nl.srt"),
        "diarizer": engines.SingleSpeaker(new.ctx),
        "translator": FakeTranslator(new.ctx),
        "voice": engines.PlaceholderVoice(new.ctx)}
    return new


def test_a_film_in_parts_becomes_one_film(clip):
    import numpy as np
    job = dub(clip, "en", source_lang="nl", length=4.0)      # ends halfway the second line
    first, res = _run(clip, {"transcriber": engines.SubtitleTranscriber(
        job.ctx, job.dir / "subs" / "part.nl.srt")}, length=4.0)
    made = {p: p.stat().st_mtime_ns for p in first.dir.rglob("*.wav")}
    second = _next(first, clip)
    assert 2.5 < second.options.start < 3.0 and second.options.length is None
    out = second.run().output
    assert out == clip.with_name("clip.en.mp4") and res.output.exists()
    assert abs(probe(out).duration - probe(clip).duration) < 0.2
    assert {p: p.stat().st_mtime_ns for p in made} == made      # nothing was made again
    # The line that was cut in two is in there once, whole, and in its place.
    from revoice.subtitles import read_srt
    cues = read_srt(second.state["sidecar"])
    assert len(cues) == 2 and abs(cues[1].start - 3.0) < 0.05
    # The sound under the voices runs on without a jump or a shift.
    a = load_audio(clip, channels=1)[:, 0]
    b = load_audio(out, stream=2, channels=1)[:, 0]
    n = min(len(a), len(b))
    assert np.corrcoef(a[:n], b[:n])[0, 1] > 0.99
    dubbed = load_audio(out, stream=1, channels=1)[:, 0]
    s = int(8.2 * 48_000)
    assert np.corrcoef(a[s:s + 24_000], dubbed[s:s + 24_000])[0, 1] > 0.95
    # The character is the same one, with the voice from the first part.
    one, two = first.script().speakers["S1"], second.script().speakers["S1"]
    assert two.known and two.name == one.name == "Kevin"
    with pytest.raises(ValueError, match="to the end"):
        _next(second, clip)


def test_lines_go_to_the_person_who_says_them(clip):
    class Timed(engines.SubtitleTranscriber):
        def transcribe(self, dialogue, language):
            heard = super().transcribe(dialogue, language)
            for s in heard.segments:
                words = s.text.split()
                step = (s.end - s.start) / len(words)
                s.words = [(w, s.start + i * step, s.start + (i + 1) * step)
                           for i, w in enumerate(words)]
            return heard

    class Casting(FakeTranslator):
        def who_speaks(self, script):
            assert [u.id for u in script.utterances] == ["1", "2", "3"]
            return {"people": [{"name": "Kate", "kind": "woman"}, {"name": "Peter", "kind": "man"}],
                    "lines": [{"id": "1", "who": "Kate"}, {"id": "2", "who": "Kate"},
                              {"id": "3", "who": "Kate"}],
                    "splits": [{"id": "2", "parts": [{"who": "Peter", "text": "Ik denk dat"},
                                                     {"who": "Kate", "text": "ze naar Parijs zijn."}]},
                               {"id": "1", "parts": [{"who": "Peter", "text": "Iets"},
                                                     {"who": "Kate", "text": "heel anders."}]}]}

    job = dub(clip, "en", source_lang="nl")
    job, _ = _run(clip, {"translator": Casting(job.ctx), "transcriber": Timed(
        job.ctx, clip.with_name("clip.nl.srt"))})
    s = job.script()
    who = {u.id: s.speakers[u.speaker].name for u in s.utterances}
    assert who == {"1": "Kate", "2": "Peter", "2b": "Kate", "3": "Kate"}
    a, b = s.utterances[1:3]
    assert a.end <= b.start and b.end == 5.5
    assert {x.name: x.kind for x in s.speakers.values()}.items() <= {"Kate": "woman",
                                                                     "Peter": "man"}.items()
    assert all(x.voice_ref for x in s.speakers.values())


def test_songs_that_sounded_like_speech_are_kept(clip):
    class Casting(FakeTranslator):
        def who_speaks(self, script):
            return {"people": [{"name": "Kate", "kind": "woman"},
                               {"name": "White Christmas", "kind": "singer"}],
                    "lines": [{"id": "1", "who": "Kate"}, {"id": "2", "who": "White Christmas"}],
                    "splits": []}

    job = dub(clip, "en", source_lang="nl")
    job, res = _run(clip, {"translator": Casting(job.ctx)})
    first, second = job.script().utterances[:2]
    assert second.kind == "song" and not second.render and first.render and res.dubbed == 1


def test_a_shared_line_is_cut_at_the_words():
    from revoice.pipeline import _cut_line
    from revoice.script import Utterance, Word
    u = Utterance("7", 1.0, 3.0, "s", "Adapter thing? No, I didn't.",
                  [Word(w, 1 + i * 0.4, 1.3 + i * 0.4) for i, w in enumerate(
                      "Adapter thing? No, I didn't.".split())])
    cut = _cut_line(u, [{"who": "Peter", "text": "Adapter thing?"}, {"who": "Kate", "text": "No, I didn't."}])
    assert [(x.id, x.text, x.start, x.end, n) for x, n in cut] == [
        ("7", "Adapter thing?", 1.0, 1.7, "Peter"), ("7b", "No, I didn't.", 1.8, 3.0, "Kate")]
    assert _cut_line(u, [{"who": "Peter", "text": "Adapter?"}, {"who": "Kate", "text": "No."}]) == []


def test_known_characters_are_recognised_by_their_sample():
    from revoice.parts import recognise
    intro = [(0.0, 10.0, "speaker_0"), (11.5, 20.0, "speaker_1")]
    heard = [(0.2, 9.8, "speaker_1"), (11.6, 19.0, "speaker_0"), (30.0, 32.0, "speaker_1"),
             (33.0, 34.0, "speaker_2"), (35.0, 36.0, "speaker_0")]
    assert recognise(heard, intro, {"speaker_0", "speaker_1", "speaker_2"}) == {
        "speaker_1": "speaker_0", "speaker_0": "speaker_1", "speaker_2": "speaker_2_2"}


def test_never_overwrites_files_it_did_not_write(clip):
    """clip.en.srt is the person's subtitle (our hint) and clip.en.mp4 may be their own film."""
    own_srt = clip.with_name("clip.en.srt").read_bytes()
    clip.with_name("clip.en.mp4").write_bytes(b"mine")
    job, res = _run(clip)
    assert clip.with_name("clip.en.srt").read_bytes() == own_srt
    assert clip.with_name("clip.en.mp4").read_bytes() == b"mine"
    assert res.output == clip.with_name("clip.2.en.mp4")
    # A second run replaces our own files instead of numbering on, and keeps using the real hint.
    job.reset_from("prepare")
    assert job.run().output == res.output
    assert job.state["subtitles"]["en"] == str(clip.with_name("clip.en.srt"))


def test_locked_lines_keep_the_reviewers_words(clip):
    job, _ = _run(clip)
    script = job.script()
    u = script.utterances[0]
    u.translation, u.candidates = " ".join(["word"] * 30), ["Short."]
    script.save(job.script_path)
    line, _ = job.rerender_line(u.id)
    job.close_review()
    assert line.translation == u.translation and any(f.startswith("rushed") for f in line.flags)


# ---- a service without credits -----------------------------------------------------------------


def _answers(monkeypatch, answer):
    """Stand in for the internet: `answer(method, url, body)` gives a status and a body."""
    import io
    import urllib.error
    import urllib.request

    class Reply(io.BytesIO):
        status = 200

    def urlopen(req, timeout=None):
        status, body = answer(req.get_method(), req.full_url, req.data)
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        if status >= 400:
            raise urllib.error.HTTPError(req.full_url, status, "", {}, io.BytesIO(body))
        return Reply(body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


@pytest.mark.parametrize("status, body, empty", [
    (402, {"detail": {"code": "insufficient_credits", "type": "payment_required"}}, True),
    (401, {"detail": {"status": "quota_exceeded", "message": "This request exceeds your quota."}}, True),
    (400, {"error": "Insufficient credits"}, True),
    (429, {"error": "Not enough credits"}, True),
    (401, {"detail": {"status": "invalid_api_key", "message": "Invalid API key"}}, False),
    (400, {"detail": {"message": "The text is too long"}}, False)])
def test_no_credits_is_told_from_other_errors(monkeypatch, status, body, empty):
    from revoice.engines.rest import HTTPError, request
    _answers(monkeypatch, lambda *a: (status, body))
    with pytest.raises(engines.OutOfCredits if empty else HTTPError) as e:
        request("POST", "https://api.elevenlabs.io/v1/x", json_body={})
    assert not empty or (e.value.service == "ElevenLabs" and "elevenlabs.io" in e.value.url)


def _wav(tmp_path, seconds=2.0):
    import numpy as np
    from revoice.media import save_audio
    x = 0.1 * np.sin(np.arange(int(seconds * 48_000)) / 20)
    return save_audio(tmp_path / "sound.wav", np.stack([x, x], axis=1).astype(np.float32))


def test_audioshake_waits_for_credits_and_never_pays_twice(clip, monkeypatch, tmp_path):
    sound, started, credits, stop = _wav(tmp_path), [], [False], [False]

    def answer(method, url, body):
        if method == "POST" and url.endswith("/assets"):
            return 200, {"id": "a1"}
        if method == "POST":
            if not credits[0]:
                return 402, {"error": "Insufficient credits"}
            started.append(url)
            return 200, {"id": "t1"}
        if "/tasks/" in url:
            if stop[0]:
                raise KeyboardInterrupt
            return 200, {"targets": [{"model": m, "status": "completed", "output": [
                {"link": "https://files.example/x.wav"}]} for m in ("dialogue", "music_fx")]}
        return 200, sound.read_bytes()

    _answers(monkeypatch, answer)
    monkeypatch.setenv("AUDIOSHAKE_API_KEY", "k")
    job = dub(clip, "en", source_lang="nl")
    sep = engines.AudioShakeSeparator(job.ctx)
    (job.dir / "stems").mkdir(exist_ok=True)
    with pytest.raises(engines.OutOfCredits, match="AudioShake"):
        sep.separate(sound, job.dir / "stems")
    credits[0] = stop[0] = True
    with pytest.raises(KeyboardInterrupt):      # paused while the task runs
        sep.separate(sound, job.dir / "stems")
    stop[0] = False
    assert sep.separate(sound, job.dir / "stems").dialogue.exists()
    assert len(started) == 1
    assert not (job.dir / "stems" / "audioshake.json").exists()


def test_scribe_waits_for_credits_and_its_answer_is_kept(clip, monkeypatch, tmp_path):
    sound, asked, credits = _wav(tmp_path), [], [False]

    def answer(method, url, body):
        if not credits[0]:
            return 401, {"detail": {"status": "quota_exceeded", "message": "exceeds your quota"}}
        asked.append(url)
        return 200, {"language_code": "nl", "words": [
            {"type": "word", "text": "Hoi", "start": 0.1, "end": 0.5, "speaker_id": "speaker_0"}]}

    _answers(monkeypatch, answer)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    scribe = engines.ElevenLabsScribe(dub(clip, "en", source_lang="nl").ctx)
    with pytest.raises(engines.OutOfCredits):
        scribe.transcribe(sound, "nl")
    credits[0] = True
    first, again = scribe.transcribe(sound, "nl"), scribe.transcribe(sound, "nl")
    assert len(asked) == 1 and first.segments[0].text == again.segments[0].text == "Hoi"


@pytest.mark.parametrize("status, error", [
    (400, {"type": "invalid_request_error", "message": "Your credit balance is too low to access"}),
    (400, {"type": "invalid_request_error",
           "message": "You have reached your specified API usage limits. You will regain access on"}),
    (402, {"type": "billing_error", "message": "There is a problem with your payment"}),
    (429, {"type": "rate_limit_error", "message": "You have reached your API usage limits: x",
           "details": {"error_code": "enforced_spend_limit_reached"}})])
def test_claude_waits_for_credits_and_repeats_no_question(clip, monkeypatch, status, error):
    """The credits run out at any question; what was answered before is not asked again."""
    import anthropic
    import httpx2
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    refuse = anthropic.Anthropic(api_key="test", max_retries=0, http_client=httpx2.Client(
        transport=httpx2.MockTransport(lambda r: httpx2.Response(
            status, json={"type": "error", "error": error}))))
    whole = _FakeClaude()
    tr = engines.ClaudeTranslator(dub(clip, "en", source_lang="nl").ctx)
    tr.client = whole
    _run(clip, {"translator": tr})
    needed = len(whole.calls)
    assert needed >= 3
    for at in range(needed):
        job = dub(clip, "en", source_lang="nl")
        job.reset_from("prepare")
        job = dub(clip, "en", source_lang="nl")
        tr = engines.ClaudeTranslator(job.ctx)
        fake = _FakeClaude()
        real, left = tr._send, [at]

        def send(*a, tr=tr, fake=fake, real=real, left=left):
            tr.client = fake if left[0] else refuse
            left[0] -= 1
            return real(*a)

        tr._send = send
        with pytest.raises(engines.OutOfCredits, match="Claude"):
            _run(clip, {"translator": tr})
        tr = engines.ClaudeTranslator(job.ctx)
        tr.client = fake
        _, res = _run(clip, {"translator": tr})
        assert res.dubbed == 2 and len(fake.calls) == needed
        assert res.engines["translator"] == "claude"


def test_dialogue_waits_for_credits_and_plays_no_scene_twice(clip, monkeypatch):
    from revoice.script import Utterance
    voice = engines.DialogueVoice(dub(clip, "en", source_lang="nl").ctx)
    voice._cast = {"S1": "v1"}
    lines = [Utterance(str(i), 2.0 * i, 2.0 * i + 1.5, "S1", "", translation="x" * 60)
             for i in range(60)]
    asked, credits = [], [1]

    def perform(pairs, only=None):
        if not credits[0]:
            raise engines.OutOfCredits("ElevenLabs")
        credits[0] -= 1
        asked.append([u.id for u, _ in pairs])
        for i, (u, t) in enumerate(pairs):
            if only is None or i in only:
                voice._path(u, t).write_bytes(b"")

    monkeypatch.setattr(voice, "_perform", perform)
    with pytest.raises(engines.OutOfCredits):
        voice.perform(lines)
    lines[3].translation = "Shorter"        # and this one was still to be played on its own
    credits[0] = 99
    voice.perform(lines)
    played = [i for scene in asked for i in scene]
    assert len(played) == len(set(played)) and "3" in asked[0]
    assert set(played) == {u.id for u in lines}


def test_out_of_credits_while_recording_pauses_and_goes_on(clip):
    """Whichever recording it happens at, the dub stops there and later finishes in the same voice."""
    class Voice(engines.PlaceholderVoice):
        left = 1

        def synthesize(self, *a):
            if not self.left:
                raise engines.OutOfCredits("ElevenLabs")
            type(self).left -= 1
            return super().synthesize(*a)

    job = dub(clip, "en", source_lang="nl")
    with pytest.raises(engines.OutOfCredits):
        _run(clip, {"voice": Voice(job.ctx)})
    state = json.loads((job.dir / "job.json").read_text())
    assert state["done"][-1] == "translate" and sum(bool(u.render) for u in job.script().speech()) == 1
    Voice.left = 99
    _, res = _run(clip, {"voice": Voice(job.ctx)})
    assert res.dubbed == 2


def test_shortening_without_credits_pauses_too(clip):
    class Empty(FakeTranslator):
        def translate(self, script, lines):
            return {ln.id: ["far too many words for a line this short " * 4] for ln in lines}

        def shorten(self, *a):
            raise engines.OutOfCredits("Claude")

    job = dub(clip, "en", source_lang="nl")
    with pytest.raises(engines.OutOfCredits):
        _run(clip, {"translator": Empty(job.ctx)})


def test_a_dub_never_goes_on_with_a_lesser_service(clip, monkeypatch):
    job = dub(clip, "en", source_lang="nl", quality="premium")
    monkeypatch.setattr(engines.AudioShakeSeparator, "check",
                        classmethod(lambda c, ctx=None: "set AUDIOSHAKE_API_KEY"))
    monkeypatch.setattr(engines.DemucsSeparator, "check", classmethod(lambda c, ctx=None: None))
    assert job._engine("separator", "separate").name == "demucs"    # nothing chosen before
    job.state["engines"]["separator"] = "audioshake"
    with pytest.raises(engines.EngineUnavailable, match="set AUDIOSHAKE_API_KEY"):
        job._engine("separator", "separate")
    job.reset_from("separate")          # someone chose to do this step over
    assert job._engine("separator", "separate").name == "demucs"


# ---- stopping half way, correcting lines, one worker at a time -----------------------------------


def test_stop_after_a_step_read_the_lines_and_go_on(clip, capsys):
    flags = [str(clip), "--to", "en", "--from", "nl", "--engine", "separator=none", "--engine",
             "transcriber=subtitles", "--engine", "diarizer=single", "--engine", "translator=hints",
             "--engine", "voice=placeholder", "--json"]
    assert main([*flags, "--until", "translate"]) == 0
    end = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert end["kind"] == "stopped" and not clip.with_name("clip.en.mp4").exists()
    assert main(["lines", end["job"], "--json"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0]["text"] == "Where did everyone go?" and lines[0]["recorded"] is None
    changes = clip.with_name("changes.json")
    changes.write_text(json.dumps({
        "lines": [{"id": lines[0]["id"], "text": "Where are they?", "speaker": "Kevin"}],
        "speakers": [{"id": lines[1]["speaker"], "name": "Kate", "kind": "woman"}]}), encoding="utf-8")
    assert main(["change", end["job"], str(changes)]) == 0
    assert main(flags) == 0
    assert "Where are they?" in clip.with_name("clip.en.srt").read_text() or \
        "Where are they?" in clip.with_name("clip.2.en.srt").read_text()
    capsys.readouterr()
    assert main(["lines", end["job"], "--json", "--ids", lines[0]["id"]]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["name"] == "Kevin" and line["locked"] and line["recorded"]


def test_a_changed_line_of_a_finished_dub_is_recorded_and_mixed_again(clip, monkeypatch):
    from revoice import cli
    job, res = _run(clip)
    first, second = job.script().speech()
    before = res.output.stat().st_mtime_ns
    monkeypatch.setattr(cli, "_open", lambda folder, *a: job)
    changes = clip.with_name("changes.json")
    changes.write_text(json.dumps([{"id": first.id, "text": "Gone."}]), encoding="utf-8")
    assert main(["change", job.dir.name, str(changes)]) == 0
    a, b = job.script().speech()
    assert a.translation == "Gone." and a.render.key != first.render.key
    assert b.render.key == second.render.key
    assert res.output.stat().st_mtime_ns > before
    # A line that is wrong: nothing changes, also not the good one next to it.
    changes.write_text(json.dumps([{"id": first.id, "text": "Other"}, {"id": "99", "text": "x"}]))
    assert main(["change", job.dir.name, str(changes)]) == 2
    assert job.script().speech()[0].translation == "Gone."


def test_two_workers_never_share_a_dub(clip, capsys):
    from revoice.lock import Busy, JobLock, is_busy
    job, _ = _run(clip)
    assert not is_busy(job.dir)
    with JobLock(job.dir):
        assert is_busy(job.dir)
        with pytest.raises(Busy):
            job.run()
        assert main(["jobs"]) == 0
        assert "working" in capsys.readouterr().out
    assert job.run().dubbed == 2


def test_refused_words_are_never_sent_twice(clip, monkeypatch):
    from revoice.engines import voice as voice_mod
    from revoice.engines.rest import HTTPError
    from revoice.script import Utterance
    voice = engines.DialogueVoice(dub(clip, "en", source_lang="nl").ctx)
    voice._cast = {"S1": "v1"}
    lines = [Utterance(str(i), i, i + 1, "S1", "", translation=f"Words {i}") for i in range(5)]
    sent = []

    def refuse(method, url, **kw):
        sent.append([x["text"] for x in kw["json_body"]["inputs"]])
        raise HTTPError(403, '{"detail": {"status": "content_against_policy"}}', url)

    monkeypatch.setattr(voice_mod, "request_json", refuse)
    with pytest.raises(engines.Refused, match="lines 0 to 4") as e:
        voice.perform(lines)
    assert e.value.lines == ["0", "1", "2", "3", "4"]
    with pytest.raises(engines.Refused):
        voice.perform(lines)
    assert len(sent) == 1
    lines[2].translation = "Milder words"
    with pytest.raises(engines.Refused):        # other words now, so it may try
        voice.perform(lines)
    assert len(sent) == 2


def test_only_new_takes_are_listened_back_to(clip, vox, monkeypatch):
    asked = []
    monkeypatch.setattr(engines.TakeListener, "check", lambda self: None)
    monkeypatch.setattr(engines.TakeListener, "clarity",
                        lambda self, takes, lang: asked.append(len(takes)) or [1.0] * len(takes))
    job, _ = _run(clip, {"voice": engines.VoxCPMVoice(dub(clip, "en", source_lang="nl").ctx)})
    assert asked == [2]
    script = job.script()
    script.speech()[0].translation = "Something else"
    script.save(job.script_path)
    job.reset_from("voice")
    job.run()
    assert asked == [2, 1]


def test_audioshake_gets_the_loud_scenes_only_and_is_paid_once(clip, monkeypatch, tmp_path):
    import numpy as np
    from revoice import dsp
    from revoice.engines import separation as sep_mod
    from revoice.engines.base import Stems
    from revoice.media import save_audio
    job = dub(clip, "en", source_lang="nl", separator="mixed", audioshake_minutes=1)
    mix = _wav(tmp_path, 40.0)
    ran, paid, credits = [], [], [False]

    def free(self, sound, folder):
        ran.append(sound)
        x = load_audio(sound, channels=2)
        return Stems(save_audio(folder / "dialogue.wav", x * 0),
                     save_audio(folder / "background.wav", x * 0))

    def better(self, sound, folder):
        if not credits[0]:
            raise engines.OutOfCredits("AudioShake")
        x = load_audio(sound, channels=2)
        paid.append(len(x) / 48_000)
        return Stems(save_audio(folder / "dialogue.wav", x * 0 + 0.5),
                     save_audio(folder / "music_fx.wav", x * 0 + 0.25))

    monkeypatch.setattr(sep_mod.DemucsSeparator, "separate", free)
    monkeypatch.setattr(sep_mod.AudioShakeSeparator, "separate", better)
    monkeypatch.setattr(dsp, "noisy_scenes", lambda x, sr, most: [(10.0, 20.0), (30.0, 40.0)])
    sep, out = engines.get("separator", "mixed")(job.ctx), job.dir / "stems"
    with pytest.raises(engines.OutOfCredits):
        sep.separate(mix, out)
    credits[0] = True
    for _ in range(2):
        stems = sep.separate(mix, out)
    assert len(ran) == 1 and paid == [20.0]
    voices, rest = load_audio(stems.dialogue, channels=2), load_audio(stems.background, channels=2)
    at = lambda x, s: round(float(x[int(s * 48_000), 0]), 2)  # noqa: E731
    assert [at(voices, s) for s in (5, 15, 25, 35)] == [0, 0.5, 0, 0.5]
    assert [at(rest, s) for s in (5, 15, 25, 35)] == [0, 0.25, 0, 0.25]
    assert np.abs(np.diff(voices[:, 0])).max() < 0.01       # no click where they meet
