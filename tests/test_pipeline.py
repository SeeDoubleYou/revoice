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

class ChatterboxMultilingualTTS:
    sr = 24000
    calls = []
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
    monkeypatch.setattr(voice, "_perform", lambda pairs: scenes.append([u.id for u, _ in pairs]))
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
