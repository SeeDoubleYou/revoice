import numpy as np
import pytest

from revoice import dsp, engines
from revoice.languages import resolve
from revoice.pipeline import _split_by_speaker
from revoice.script import Render, Script, Utterance, Word
from revoice.subtitles import overlapping_text, parse_srt, strip_sdh


def test_resolve_language_aliases():
    for v in ("nl", "NL", "Dutch", "Nederlands", "nld", "dut", "nl-BE"):
        assert resolve(v).code == "nl"
    assert resolve("English").iso3 == "eng"
    with pytest.raises(ValueError):
        resolve("Klingon")


def test_parse_srt_strips_tags_and_dialogue_dashes():
    cues = parse_srt("1\n00:00:01,000 --> 00:00:02,500\n<i>- Hello</i>\n- there\n\n"
                     "2\n00:00:03.000 --> 00:00:04.000\nKEVIN: [GASPS] Hi\n")
    assert [c.text for c in cues] == ["Hello there", "KEVIN: [GASPS] Hi"]
    assert cues[0].start == 1.0 and cues[0].end == 2.5
    assert strip_sdh(cues[1].text) == "Hi"


def test_overlapping_text_dedupes():
    cues = parse_srt("1\n00:00:01,000 --> 00:00:04,000\nA long cue\n")
    assert overlapping_text(cues, 1.0, 2.0) == "A long cue"
    assert overlapping_text(cues, 5.0, 6.0) == ""


def test_script_roundtrip(tmp_path):
    s = Script(source_lang="en", target_lang="nl", duration=10)
    s.speaker("A").name = "Kevin"
    s.utterances.append(Utterance("1", 1.0, 2.0, "A", "Hi", [Word("Hi", 1.0, 1.4)],
                                  translation="Hoi",
                                  render=Render("lines/1.wav", "k", 0.5, 0.5, 1.0, "x")))
    s.save(tmp_path / "s.json")
    t = Script.load(tmp_path / "s.json")
    assert t.speakers["A"].name == "Kevin"
    assert t.utterances[0].words[0].text == "Hi"
    assert t.utterances[0].render.engine == "x"


def test_gap_after():
    s = Script(duration=10)
    s.utterances = [Utterance("1", 0, 1, "A", "a"), Utterance("2", 1.5, 2, "B", "b")]
    assert s.gap_after(s.utterances[0]) == pytest.approx(0.5)
    assert s.gap_after(s.utterances[1]) == pytest.approx(8.0)


def test_split_by_speaker_splits_on_turn_change():
    seg = engines.Segment(0, 4, "hi there how are you",
                          [("hi", 0, .5), ("there", .5, 1), ("how", 2, 2.5), ("are", 2.5, 3),
                           ("you", 3, 3.5)])
    out = _split_by_speaker([seg], [(0, 1.5, "A"), (1.5, 4, "B")])
    assert [(o.speaker, o.text) for o in out] == [("A", "hi there"), ("B", "how are you")]


def test_trim_silence():
    sr = 48000
    x = np.zeros(sr, np.float32)
    x[sr // 4: sr // 2] = 0.5
    y = dsp.trim_silence(x, sr, pad=0)
    assert abs(len(y) - sr // 4) < sr * 0.02


def test_singing_detector_tells_held_notes_from_gliding_pitch():
    sr = 16000
    t = np.arange(int(sr * 2.0)) / sr
    held = 0.3 * np.sin(2 * np.pi * np.where(t < 1, 220, 247) * t)          # two held notes
    glide_f = 150 + 60 * np.sin(2 * np.pi * 3 * t)                          # speech-like glide
    glide = 0.3 * np.sin(2 * np.pi * np.cumsum(glide_f) / sr)
    silence = np.zeros_like(t)
    assert dsp.looks_sung(held, silence, sr)
    assert not dsp.looks_sung(glide, silence, sr)
    assert dsp.looks_sung(glide, silence, sr, text="♪ la la ♪")
    slide_f = 180 + 40 * np.sin(2 * np.pi * 0.7 * t)                        # slow spoken slide
    slide = 0.3 * np.sin(2 * np.pi * np.cumsum(slide_f) / sr)
    assert not dsp.looks_sung(slide, silence, sr)


def test_choose_explicit_unavailable_engine_explains_fix(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(engines.EngineUnavailable, match="ELEVENLABS_API_KEY"):
        engines.choose("voice", "elevenlabs", "standard", "nl")


def test_choose_never_autopicks_placeholder_voice(monkeypatch):
    for name in ("ELEVENLABS_API_KEY",):
        monkeypatch.delenv(name, raising=False)
    for local in (engines.VoxCPMVoice, engines.ChatterboxVoice):
        monkeypatch.setattr(local, "check", classmethod(lambda c, ctx=None: "x"))
    with pytest.raises(engines.EngineUnavailable):
        engines.choose("voice", "auto", "standard", "nl")


def test_premium_prefers_paid_engines(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    cls, _ = engines.choose("voice", "auto", "premium", "nl")
    assert cls.name == "elevenlabs"


def test_script_can_be_saved_while_the_app_reads_it(tmp_path):
    """On Windows, replacing or opening a file fails while another process is at it."""
    import threading
    import time
    path = tmp_path / "script.json"
    script = Script(utterances=[Utterance(str(i), i, i + 1, "S1", "text") for i in range(200)])
    script.save(path)
    stop, problems = threading.Event(), []

    def read():
        while not stop.is_set():
            try:
                assert len(Script.load(path).utterances) == 200
            except Exception as e:
                problems.append(e)
            time.sleep(0.005)       # the app reads about once a second per open page

    readers = [threading.Thread(target=read) for _ in range(3)]
    for t in readers:
        t.start()
    try:
        for _ in range(150):
            script.save(path)
    finally:
        stop.set()
        for t in readers:
            t.join()
    assert not problems


def test_a_take_is_cut_after_its_words():
    sr = 24_000
    rng = np.random.default_rng(1)

    def say(seconds, level=0.2):
        return (rng.standard_normal(int(seconds * sr)) * level).astype(np.float32)[:, None]

    text = "Waarom zouden ze?"
    words = np.concatenate([say(0.5), say(0.05, 1e-4), say(0.55)])      # a stop inside the last word
    noise = np.concatenate([say(0.3, 1e-4), say(1.5, 0.15)])
    take = np.concatenate([words, noise])
    assert abs(len(dsp.cut_after_words(take, sr, 0.9, text)) / sr - 1.1) < 0.1
    # The engine thought it was done far too early: a pause between the words does not end the take.
    early = np.concatenate([say(0.3), say(0.2, 1e-4), say(0.8), noise])
    assert abs(len(dsp.cut_after_words(early, sr, 0.0, text)) / sr - 1.3) < 0.1
    assert len(dsp.cut_after_words(words, sr, 0.9, text)) == len(words)  # nothing to cut


def test_the_playing_note_reaches_elevenlabs_but_is_never_read_by_older_models(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from revoice.engines import voice
    sent = []
    monkeypatch.setattr(voice, "request", lambda *a, **kw: sent.append(kw["json_body"]) or b"mp3")
    monkeypatch.setattr(voice.media, "load_audio", lambda *a, **kw: np.zeros((48_000, 1), np.float32))
    monkeypatch.setattr(voice.media, "save_audio", lambda *a, **kw: None)
    monkeypatch.setattr(voice, "arousal", lambda *a: 0.5)
    ctx = SimpleNamespace(options=SimpleNamespace(target_lang="nl"), job_dir=tmp_path)
    speaker = SimpleNamespace(engine_voice_ids={"elevenlabs": "v"}, voice_ref=None)
    line = Utterance("1", 0, 1, "s", "Out!", delivery="angry, loud")
    for model in ("eleven_v4", "eleven_multilingual_v2"):
        eng = voice.ElevenLabsVoice(ctx)
        eng.model_id = model
        eng.synthesize("Eruit!", speaker, line, None, tmp_path / "a.wav")
    assert [b["text"] for b in sent] == ["[angry, loud] Eruit!", "Eruit!"]


def test_clearness_ignores_spelling_but_not_words():
    from revoice.engines.transcription import clearness
    assert clearness("Mijn nieuwe vis haakjes", "Mijn nieuwe vishaakjes?") == 1.0
    assert clearness("En meneer Fisjakis.", "Mijn nieuwe vishaakjes?") < 0.8
    assert clearness("", "Hoi.") == 0.0


def test_takes_get_the_tone_of_the_film():
    import numpy as np
    from revoice import dsp
    noise = np.random.default_rng(0).standard_normal(96_000)
    dull = np.convolve(noise, np.ones(12) / 12, "same")
    h = dsp.tone_match(dull, noise, 48_000)
    out = dsp.convolve(noise, h)[len(h) // 2:][:len(noise)]

    def bright(x):
        p = np.abs(np.fft.rfft(x)) ** 2
        return 10 * np.log10(p[len(p) // 8:len(p) // 2].sum() / p[: len(p) // 24].sum())
    assert bright(noise) - bright(out) > 4
    delay = np.argmax(np.correlate(out[1000:5000], noise[1000:5000], "full")) - 3999
    assert abs(delay) <= 2          # a line keeps its place
    assert np.allclose((dsp.room(48_000) ** 2).sum(axis=0), 10 ** -1.3)


def test_a_line_always_lasts_a_moment():
    from revoice.engines import Segment
    from revoice.pipeline import _line_span
    assert _line_span(Segment(1.0, 2.0, "Hi", [("Hi", 1.0, 2.0)]), 60) == (1.0, 2.0)
    backwards = Segment(5.0, 4.8, "Oh no", [("Oh", 5.0, 5.4), ("no", 5.1, 4.8)])
    assert _line_span(backwards, 60) == (5.0, 5.4)
    for seg in (Segment(3.0, 3.0, "Hey", []), Segment(60.0, 60.0, "Hey", [])):
        a, b = _line_span(seg, 60)
        assert 0.19 < b - a and b <= 60.001


def test_both_halves_of_a_shared_line_last_a_moment():
    from revoice.pipeline import _cut_line
    from revoice.script import Utterance, Word
    u = Utterance(id="7", start=1.0, end=2.0, speaker="S1", text="You are so. I'm",
                  words=[Word("You", 1.0, 1.2), Word("are", 1.2, 1.4), Word("so.", 1.4, 2.0),
                         Word("I'm", 2.0, 2.0)])
    first, last = _cut_line(u, [{"who": "Harry", "text": "You are so."}, {"who": "Marv", "text": "I'm"}])
    assert (first[0].start, first[0].end) == (1.0, 2.0)
    assert last[0].start == 2.0 and last[0].end > 2.04


def test_lines_are_found_back_in_a_recording_of_a_scene():
    import numpy as np
    from revoice import dsp
    from revoice.engines.transcription import words_per_line
    lines = ["Hoezo?", "Schat?", "Dat is het.", "Kevin!", "Dat is het niet."]
    heard = [("Hoezo?", 0.1, 0.5), ("Schat,", 1.0, 1.4), ("dat", 2.0, 2.1), ("is", 2.1, 2.2),
             ("het.", 2.2, 2.4), ("Dat", 5.0, 5.1), ("is", 5.1, 5.2), ("het", 5.2, 5.3),
             ("niet.", 5.3, 5.6)]
    found = words_per_line(heard, lines)
    assert found == [(0.1, 0.5), (1.0, 1.4), (2.0, 2.4), None, (5.0, 5.6)]
    sr = 48_000
    x = np.zeros(6 * sr, np.float32)
    for a, b in [f for f in found if f] + [(3.0, 3.6)]:      # Kevin is said, but not recognised
        x[int(a * sr):int(b * sr)] = 0.1 * np.random.default_rng(1).standard_normal(
            int(b * sr) - int(a * sr))
    cuts = dsp.cuts_between(x, sr, found)
    assert len(cuts) == 6 and cuts[0] == 0 and cuts[-1] == 6
    for cut, (a, b) in zip(cuts[1:], [(0.5, 1.0), (1.4, 2.0), (2.4, 3.0), (3.6, 5.0)]):
        assert a <= cut <= b


def test_lines_are_cut_in_the_pause_between_them():
    import numpy as np
    from revoice import dsp
    sr = 48_000
    x = np.random.default_rng(1).standard_normal(4 * sr) * 0.1
    x[int(1.9 * sr):int(2.0 * sr)] = 0          # the pause; the service says 2.2
    assert 1.9 < dsp.quiet_spot(x, sr, 2.2) < 2.0
    assert dsp.quiet_spot(x[:100], sr, 0.0) == 0.0


def test_a_sound_file_is_whole_or_not_there(tmp_path, monkeypatch):
    """A power cut while it is written must not leave something that looks finished."""
    import os
    import numpy as np
    from revoice import atomic, media
    steps, sync, move = [], os.fsync, os.replace
    monkeypatch.setattr(atomic.os, "fsync", lambda fd: (steps.append("to disk"), sync(fd)))
    monkeypatch.setattr(atomic.os, "replace", lambda a, b: (steps.append("name"), move(a, b)))
    out = media.save_audio(tmp_path / "a.wav", np.zeros(4800, np.float32))
    assert steps == ["to disk", "name"] and media.duration_of(out) == 0.1

    def cut(cmd, **kw):
        open(cmd[-1], "wb").write(b"RIFF")
        raise KeyboardInterrupt

    monkeypatch.setattr(media, "run", cut)
    try:
        media.save_audio(tmp_path / "b.wav", np.zeros(4800, np.float32))
    except KeyboardInterrupt:
        pass
    assert not (tmp_path / "b.wav").exists()


def test_scenes_with_noise_among_the_voices_are_found():
    import numpy as np
    from revoice import dsp
    sr = 16_000
    t = np.arange(120 * sr) / sr
    voice = sum(0.05 * np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 8)).astype(np.float32)
    voice *= (np.sin(2 * np.pi * 0.4 * t) > 0)
    noise = np.random.default_rng(1).normal(0, 0.1, 30 * sr).astype(np.float32)
    voice[40 * sr:70 * sr] += noise
    assert dsp.noisy_scenes(voice, sr, 600) == [(40.0, 70.0)]
    assert sum(b - a for a, b in dsp.noisy_scenes(voice, sr, 20)) == 20     # never more than asked
    assert dsp.noisy_scenes(voice[: 40 * sr], sr, 600) == []


def test_scenes_are_put_back_where_they_were():
    import numpy as np
    from revoice import dsp
    out = dsp.put_back(np.zeros((1000, 2), np.float32), np.ones((300, 2), np.float32),
                       [(0, 100), (500, 700)], 10)
    assert out[50, 0] == out[600, 0] == 1 and not out[100:500].any() and not out[700:].any()
    assert out[0, 0] == 1 and out[500, 0] == 0 and np.abs(np.diff(out[500:700, 0])).max() <= 0.11


def test_the_amount_of_echo_is_heard():
    import numpy as np
    from revoice import dsp
    sr, rng = 16_000, np.random.default_rng(5)
    t = np.arange(20 * sr) / sr
    dry = (rng.normal(0, 0.1, len(t)) * (np.sin(2 * np.pi * 2.3 * t) > 0)).astype(np.float32)
    ir = dsp.room(sr, level_db=0.0)[:, 0]
    wet = lambda db: dry + dsp.convolve(dry, ir)[: len(dry)] * 10 ** (db / 20)  # noqa: E731
    takes = [dsp.falls(wet(db), sr) for db in dsp.ECHO_LEVELS]
    assert abs(dsp.echo_level(dsp.falls(wet(-22), sr), takes) + 22) < 0.5
    assert dsp.echo_level(dsp.falls(wet(-5), sr), takes) == -19       # never more than a little
    assert dsp.echo_level(dsp.falls(dry, sr), takes) is None


def test_a_line_that_was_missed_can_be_added():
    from revoice.pipeline import apply_changes
    from revoice.script import Script, Speaker, Utterance
    s = Script(duration=100, utterances=[Utterance("1", 5, 6, "a", "Hi"), Utterance("2", 20, 21, "a", "Bye")],
               speakers={"a": Speaker("a", "Kevin")})
    line = {"start": 612, "end": 613.5, "speaker": "kevin", "text": "Wacht!", "original": "Wait!"}
    new, = apply_changes(s, [line], [], offset=600)
    assert [u.id for u in s.utterances] == ["1", new.id, "2"]
    assert (new.start, new.end, new.speaker, new.text) == (12, 13.5, "a", "Wait!")
    assert new.dubbed and new.locked
    for bad in ({**line, "start": 5}, {**line, "text": ""}, {**line, "colour": 1}):
        with pytest.raises(ValueError):
            apply_changes(s, [bad], [], offset=600)
    assert len(s.utterances) == 3
