"""The browser app's server, over real HTTP, with offline engines."""

import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from revoice import keys
from revoice.media import probe
from revoice.ui import files
from revoice.ui.server import App, serve

ENGINES = {"voice": "placeholder", "translator": "hints", "separator": "none",
           "transcriber": "subtitles", "diarizer": "single"}


class Client:
    def __init__(self, server):
        self.port = server.server_address[1]
        self.app = server.RequestHandlerClass.app
        self.token = self.app.token

    def raw(self, method, path, body=None, headers=None, auth=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        h = {"Cookie": f"revoice_{self.port}={self.token}"} if auth else {}
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        c.request(method, path, body, {**h, **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    def __call__(self, method, path, body=None, status=200):
        r, data = self.raw(method, "/api/" + path, body)
        assert r.status == status, data
        return json.loads(data)

    def wait(self, job, *statuses, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            d = self("GET", f"jobs/{job}")
            if d["status"] in statuses:
                return d
            assert d["status"] in ("queued", "running", "pausing"), (d["status"], d["error"])
            time.sleep(0.1)
        raise AssertionError(f"still {d['status']}")


@pytest.fixture
def client(tmp_path):
    app = App("secret-token", dict(ENGINES))
    server = serve(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Client(server)
    app.jobs.close()
    server.shutdown()
    server.server_close()


def _dub(client, clip, **kw):
    return client("POST", "jobs", {"path": str(clip), "to": "en", **kw})["id"]


def test_only_the_opened_browser_gets_in(client):
    assert client.raw("GET", "/api/jobs", auth=False)[0].status == 403
    assert client.raw("GET", "/", auth=False)[0].status == 403
    assert client.raw("GET", "/?key=wrong", auth=False)[0].status == 403
    r, _ = client.raw("GET", "/?key=secret-token", auth=False)
    assert r.status == 303 and "HttpOnly; SameSite=Lax" in r.headers["Set-Cookie"]
    # A site that points its own name at this computer, or posts from its own page.
    assert client.raw("GET", "/api/jobs", headers={"Host": "evil.example"})[0].status == 403
    r, _ = client.raw("POST", "/api/keys", {}, headers={"Origin": "http://evil.example"})
    assert r.status == 403
    assert client.raw("GET", "/static/..%2fserver.py")[0].status == 404


def test_dub_review_and_update(client, clip):
    subs = {p: p.read_bytes() for p in clip.parent.glob("*.srt")}
    info = client("GET", f"probe?path={quote(str(clip))}&to=en")
    assert info["language"] == "Dutch" and info["hints"]

    job = _dub(client, clip)
    d = client.wait(job, "done")
    out = Path(d["output"])
    assert out == clip.with_name("clip.en.mp4") and probe(out).of("audio")[0].language == "eng"
    assert d["dubbed"] == 2 and d["seconds"] > 0 and not d["edited"]
    # The person's own subtitles, one of them our translation hint, are untouched.
    assert all(p.read_bytes() == data for p, data in subs.items())
    assert not list(clip.parent.glob("*.part*"))

    # Sound for a line, and film clips that support seeking.
    for track in ("dub", "original"):
        r, wav = client.raw("GET", f"/api/jobs/{job}/lines/1/{track}.wav")
        assert r.status == 200 and wav[:4] == b"RIFF"
        assert int.from_bytes(wav[4:8], "little") == len(wav) - 8
    r, part = client.raw("GET", f"/api/jobs/{job}/clip/0/dub.mp4", headers={"Range": "bytes=0-99"})
    assert r.status == 206 and len(part) == 100 and part[4:8] == b"ftyp"

    # Change one line: only that take changes, and the file follows on Update.
    before = {x["id"]: x for x in client("GET", f"jobs/{job}/lines")["lines"]}
    client("POST", f"jobs/{job}/voices", {"id": "S1", "name": "Kevin"})
    client("POST", f"jobs/{job}/lines/1/record",
           {"text": "Everybody left", "speaker": "S1", "emotion": "calmer"})
    after = client("GET", f"jobs/{job}/lines")
    lines = {x["id"]: x for x in after["lines"]}
    assert lines["1"]["translation"] == "Everybody left" and lines["1"]["edited"]
    assert lines["1"]["take"] != before["1"]["take"] and lines["2"]["take"] == before["2"]["take"]
    assert after["speakers"]["S1"] == "Kevin" and after["edited"]
    # The same words again give a new take.
    client("POST", f"jobs/{job}/lines/1/record",
           {"text": "Everybody left", "speaker": "S1", "emotion": "calmer"})
    again = {x["id"]: x for x in client("GET", f"jobs/{job}/lines")["lines"]}
    assert again["1"]["take"] != lines["1"]["take"]

    client("POST", f"jobs/{job}/update", {})
    d = client.wait(job, "done")
    assert d["output"] == str(out) and not d["edited"]
    assert "Everybody left" in (out.parent / "clip.2.en.srt").read_text(encoding="utf-8")

    # Starting the same file again asks first.
    e = client("POST", "jobs", {"path": str(clip), "to": "en"}, status=409)
    assert e["id"] == job and e["status"] == "done"
    client("DELETE", f"jobs/{job}")
    assert client("GET", "jobs")["jobs"] == [] and out.exists()


def test_a_line_shows_that_it_is_being_recorded(client, clip, monkeypatch):
    from revoice.ui import jobs as jobs_mod
    job = _dub(client, clip)
    client.wait(job, "done")
    going, go_on = threading.Event(), threading.Event()
    real = jobs_mod.Worker

    class Slow(real):
        def send(self, msg):
            if msg.get("cmd") == "render":
                going.set()
                go_on.wait(20)
            super().send(msg)

    monkeypatch.setattr(jobs_mod, "Worker", Slow)
    words = {"text": "New words", "speaker": "S1", "emotion": "original"}
    t = threading.Thread(target=client, args=("POST", f"jobs/{job}/lines/1/record", words))
    t.start()
    try:
        assert going.wait(20)
        lines = {x["id"]: x for x in client("GET", f"jobs/{job}/lines")["lines"]}
        assert lines["1"]["recording"] is not None and lines["2"]["recording"] is None
        # Not twice, and no film mixed with a line that is half changed.
        client("POST", f"jobs/{job}/lines/1/record", words, status=409)
        client("POST", f"jobs/{job}/update", {}, status=409)
    finally:
        go_on.set()
        t.join()
    lines = {x["id"]: x for x in client("GET", f"jobs/{job}/lines")["lines"]}
    assert lines["1"]["recording"] is None and lines["1"]["translation"] == "New words"


def test_recording_failure_leaves_the_line_as_it_was(client, clip, monkeypatch):
    job = _dub(client, clip)
    client.wait(job, "done")
    before = client("GET", f"jobs/{job}/lines")
    monkeypatch.setattr("revoice.ui.jobs.Worker.log_tail", lambda self: "")
    from revoice.ui import jobs as jobs_mod
    real = jobs_mod.Worker

    class Broken(real):
        def send(self, msg):
            super().send({**msg, "id": "999"} if msg.get("cmd") == "render" else msg)

    monkeypatch.setattr(jobs_mod, "Worker", Broken)
    e = client("POST", f"jobs/{job}/lines/1/record",
               {"text": "New words", "speaker": "S1", "emotion": "original"}, status=500)
    assert "failed" in e["error"]
    assert client("GET", f"jobs/{job}/lines") == before


def test_pause_continue_and_queue(client, tmp_path):
    from conftest import make_clip
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _dub(client, make_clip(tmp_path / "a"))
    second = _dub(client, make_clip(tmp_path / "b"))
    assert client("GET", f"jobs/{second}")["status"] == "queued"
    client("POST", f"jobs/{first}/pause", {})
    assert client.wait(first, "paused")["output"] is None
    client.wait(second, "done")             # the next in line takes over
    client("POST", f"jobs/{first}/resume", {})
    assert client.wait(first, "done")["dubbed"] == 2


def test_cancel_throws_the_work_away(client, clip):
    job = _dub(client, clip)
    client("DELETE", f"jobs/{job}")
    end = time.time() + 30
    while client("GET", "jobs")["jobs"] and time.time() < end:
        time.sleep(0.1)
    assert client("GET", "jobs")["jobs"] == [] and clip.exists()
    assert not clip.with_name("clip.en.mp4").exists()


def test_part_of_a_film(client, clip):
    info = client("GET", f"probe?path={quote(str(clip))}&to=en&start=0:03&length=3")
    assert info["dubbed"] == 3 and info["output"].endswith("clip 0.03-0.06.en.mp4")
    e = client("GET", f"probe?path={quote(str(clip))}&to=en&start=5:00", status=400)
    assert "only 0:0" in e["error"]
    job = _dub(client, clip, options={"start": "0:03", "length": "3"})
    d = client.wait(job, "done")
    assert d["name"] == "clip.mp4 (0:03\u20130:06)" and abs(d["duration"] - 3) < 0.2
    assert client.raw("GET", f"/api/jobs/{job}/clip/0/dub.mp4")[0].status == 200


def test_the_next_part_is_joined_to_the_first(client, clip):
    job = _dub(client, clip, options={"length": "0:04"})
    d = client.wait(job, "done")
    assert d["parts"] == 1 and 2.5 < d["next"]["start"] < 3
    later = client("POST", f"jobs/{job}/continue", {"length": ""})["id"]
    client("POST", f"jobs/{job}/continue", {}, status=409)
    d = client.wait(later, "done")
    assert d["parts"] == 2 and d["next"] == {}
    assert Path(d["output"]).name == "clip.en.mp4"
    assert client("GET", f"jobs/{job}")["next"] == {"id": later}
    client("DELETE", f"jobs/{job}", status=409)
    # A change in the first part reaches the joined film too.
    before = Path(d["output"]).stat().st_mtime_ns
    client("POST", f"jobs/{job}/update", {})
    client.wait(job, "done")
    client.wait(later, "done")
    assert Path(d["output"]).stat().st_mtime_ns > before
    client("DELETE", f"jobs/{later}")
    client("DELETE", f"jobs/{job}")


def test_a_step_that_runs_again_drops_its_old_warnings():
    from revoice.ui.jobs import Live
    live = Live({"id": "x"})

    def event(step, message, kind="progress"):
        live.on_event({"step": step, "message": message, "kind": kind, "overall": 0, "eta": None,
                       "fraction": 0.5, "data": {}})

    live.warnings = ["one voice", "no answer"]
    live.warned_in = {"one voice": "transcribe", "no answer": "translate"}
    event("transcribe", "already done (resumed)")
    event("translate", "using claude")
    assert live.warnings == ["one voice"]
    event("translate", "cut off", "warning")
    event("translate", "half way")
    assert live.warnings == ["one voice", "cut off"]


def test_picked_subtitles_are_recognised(client, tmp_path):
    def about(name, text, status=200):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return client("GET", f"subtitles?path={quote(str(p))}", status=status)

    cue = "1\n00:00:01,000 --> 00:00:03,000\n{}\n"
    d = about("Movie.srt", cue.format("Where did you put the suitcases? I think they are in the hall."))
    assert d["code"] == "en" and d["language"] == "English" and d["lines"] == 1
    d = about("It.2017.srt", cue.format("Waar heb je de koffers gelaten? Ik denk dat ze op het bed zijn."))
    assert d["code"] == "nl"
    assert about("Movie.de.srt", cue.format("Kevin!"))["code"] == "de"      # too little text: its name
    assert about("Movie.srt", cue.format("Kevin!"))["code"] is None
    assert "no subtitle lines" in about("empty.srt", "", status=400)["error"]


def test_problems_are_reported(client, clip):
    assert "not found" in client("POST", "jobs", {"path": "/nope.mkv"}, status=400)["error"]
    e = client("POST", "jobs", {"path": str(clip), "to": "en",
                                "options": {"output": str(clip)}}, status=400)
    assert "already exists" in e["error"]
    job = _dub(client, clip, to="nl")       # the film is already in Dutch
    d = client.wait(job, "failed")
    assert "already in Dutch" in d["error"]


def test_upload_and_download(client, clip):
    r, data = client.raw("POST", "/api/upload?name=" + quote("../My clip.mp4"), clip.read_bytes())
    path = Path(json.loads(data)["path"])
    assert path.name == "My clip.mp4" and path.read_bytes() == clip.read_bytes()
    assert (keys.home() / "uploads").resolve() in path.resolve().parents
    assert client.raw("POST", "/api/upload?name=x.exe", b"MZ")[0].status == 400


def test_keys_are_kept_private(client, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    r, data = client.raw("POST", "/api/keys", {"name": "ELEVENLABS_API_KEY", "value": " k-123 "})
    assert r.status == 200 and b"k-123" not in data
    s = {k["name"]: k for k in client("GET", "system?to=nl")["keys"]}
    assert s["ELEVENLABS_API_KEY"]["source"] == "app"
    assert s["HF_TOKEN"]["source"] == "environment"
    path = keys.home() / "keys.json"
    if __import__("os").name != "nt":
        assert path.stat().st_mode & 0o077 == 0
    client("POST", "keys", {"name": "ELEVENLABS_API_KEY", "value": ""})
    assert "k-123" not in path.read_text()
    assert client("POST", "keys", {"name": "PATH", "value": "x"}, status=400)


def test_dropped_file_is_found_where_it_lives(tmp_path):
    deep = tmp_path / "films" / "2019"
    deep.mkdir(parents=True)
    (deep / "Film.mkv").write_bytes(b"12345")
    assert files.locate("Film.mkv", 5, [tmp_path]) == deep / "Film.mkv"
    assert files.locate("Film.mkv", 6, [tmp_path]) is None


def test_a_dub_that_just_ended_never_looks_paused(client, clip, monkeypatch):
    """The dub ends while its status is being read: the answer must be from before or after."""
    from revoice.ui import jobs as jobs_mod
    manager = client.app.jobs
    job = _dub(client, clip)
    client.wait(job, "done")
    folder = manager.folder(job)
    ui = jobs_mod._read_json(folder / "ui.json")
    jobs_mod._write_json(folder / "ui.json", {**ui, "status": "queued"})
    st = jobs_mod._read_json(folder / "job.json")
    jobs_mod._write_json(folder / "job.json", {**st, "done": []})
    manager.current = jobs_mod.Live({"id": job, "redo": None})
    manager.current.status = "running"
    real, reads = jobs_mod._read_json, []

    def read(path):
        data = real(path)
        reads.append(path.name)
        if len(reads) == 4:             # _request() reads both files, then summary() does
            t = threading.Thread(target=end)
            t.start()
            t.join(0.3)                 # gets through only if the reader holds no lock
        return data

    def end():
        with manager.lock:
            jobs_mod._write_json(folder / "ui.json", {**ui, "status": "failed", "error": "x"})
            manager.current = None

    monkeypatch.setattr(jobs_mod, "_read_json", read)
    assert manager.summary(job)["status"] in ("running", "failed")


def test_each_step_has_its_own_choice_of_service(monkeypatch):
    from revoice import engines
    for k in ("ELEVENLABS_API_KEY", "AUDIOSHAKE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    ready = classmethod(lambda c, ctx=None: None)
    for cls in (engines.VoxCPMVoice, engines.ChatterboxVoice):
        monkeypatch.setattr(cls, "check", ready)
    app = App("t")
    steps = {s["stage"]: s for s in app.services("nl")}
    assert list(steps) == ["separator", "transcriber", "translator", "voice"]
    voice = {o["name"]: o for o in steps["voice"]["options"]}
    assert steps["voice"]["default"] == "voxcpm" and voice["voxcpm"]["problem"] is None
    assert voice["elevenlabs"]["problem"] == "Needs a key" and "placeholder" not in voice
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    steps = {s["stage"]: s for s in app.services("nl")}
    assert steps["voice"]["default"] == "voxcpm"        # a key alone sends no voices anywhere
    assert {o["name"]: o["problem"] for o in steps["voice"]["options"]}["elevenlabs"] is None
    app.jobs.close()


def test_the_picked_services_do_the_work(client, clip):
    steps = {s["stage"]: s for s in client("GET", "system?to=en")["services"]}
    assert [o["name"] for o in steps["voice"]["options"]] == ["placeholder"]    # fixed by --engine
    client.app.jobs.defaults["voice"] = "elevenlabs"
    job = _dub(client, clip, options={k: s["default"] for k, s in steps.items()})
    client.wait(job, "done")
    assert client.app.jobs.state(job)["engines"]["voice"] == "placeholder"


def test_a_dub_without_credits_is_paused_and_says_where_to_add_them(client, clip, monkeypatch):
    from revoice.ui import jobs as jobs_mod
    real = jobs_mod.Worker

    class Empty:
        def __init__(self, folder, spec):
            self.proc = self
            self.said = [{"kind": "paused", "message": "ElevenLabs has no credits left.",
                          "credits": {"service": "ElevenLabs", "url": "https://elevenlabs.io/x"}}]

        def read(self):
            return self.said.pop() if self.said else None

        def wait(self):
            pass

        def send(self, msg):
            pass

    monkeypatch.setattr(jobs_mod, "Worker", Empty)
    job = _dub(client, clip)
    d = client.wait(job, "paused")
    assert d["credits"]["service"] == "ElevenLabs" and "no credits" in d["error"]
    monkeypatch.setattr(jobs_mod, "Worker", real)
    client("POST", f"jobs/{job}/resume", {})
    d = client.wait(job, "done")
    assert d["credits"] is None and d["error"] is None


@pytest.mark.parametrize("step", ["prepare", "voice", "mix"])
def test_a_dub_goes_on_after_a_power_cut(client, clip, step):
    """Everything stops at once, without a chance to save. A new app finds the dub and goes on."""
    manager = client.app.jobs
    job = _dub(client, clip)
    folder = manager.folder(job)
    before = {"prepare": 0, "voice": 4, "mix": 5}[step]
    end = time.time() + 60
    while time.time() < end:
        try:
            if len(json.loads((folder / "job.json").read_text())["done"]) >= before:
                break
        except (OSError, ValueError):
            pass
        time.sleep(0.02)
    manager.closing = True
    if manager.current and manager.current.worker:
        manager.current.worker.proc.kill()
    end = time.time() + 20
    while manager.current and time.time() < end:
        time.sleep(0.05)
    # What a cut leaves behind: the app never heard how it ended, and there are half files.
    ui = json.loads((folder / "ui.json").read_text(encoding="utf-8"))
    (folder / "ui.json").write_text(json.dumps({**ui, "status": "queued", "error": None}))
    for sub in ("lines/raw", "audio"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
        (folder / sub / "half.part.wav").write_bytes(b"RIFF")
    done = json.loads((folder / "job.json").read_text())["done"] if \
        (folder / "job.json").exists() else []

    server = serve(App("secret-token", dict(ENGINES)), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        again = Client(server)
        d = again("GET", f"jobs/{job}")
        assert d["status"] == ("done" if "mix" in done else "paused") and d["error"] is None
        again("POST", f"jobs/{job}/resume", {})
        d = again.wait(job, "done")
        assert d["dubbed"] == 2 and probe(Path(d["output"])).of("audio")
    finally:
        again.app.jobs.close()
        server.shutdown()
        server.server_close()


def test_a_dub_an_agent_works_on_is_left_alone(client, clip):
    from revoice.lock import JobLock
    from revoice.pipeline import default_jobs_root
    job = _dub(client, clip)
    assert not client.wait(job, "done")["busy"]
    with JobLock(default_jobs_root() / job):
        assert client("GET", f"jobs/{job}")["busy"]
        for path in ("resume", "update"):
            assert "working on this dub" in client("POST", f"jobs/{job}/{path}", {}, status=409)["error"]
        client("DELETE", f"jobs/{job}", status=409)
    assert client("GET", f"jobs/{job}")["status"] == "done"


def test_read_and_correct_the_lines_before_they_are_recorded(client, clip):
    job = _dub(client, clip, check=True)
    d = client.wait(job, "paused")
    assert d["check"] and d["lines_ready"] and not clip.with_name("clip.en.mp4").exists()
    a, b, *_ = client("GET", f"jobs/{job}/lines")["lines"]
    assert a["take"] is None
    client("POST", f"jobs/{job}/correct", {"lines": [
        {"id": a["id"], "text": "Where are they?", "speaker": "Kevin", "delivery": "scared"},
        {"id": b["id"], "kind": "song"}], "speakers": [{"id": "S1", "name": "Kate", "kind": "woman"}]})
    e = client("POST", f"jobs/{job}/correct", {"lines": [{"id": "nope", "text": "x"}]}, status=400)
    assert "no line" in e["error"]
    client("POST", f"jobs/{job}/resume", {})
    assert client.wait(job, "done")["dubbed"] == 1
    data = client("GET", f"jobs/{job}/lines")
    line = data["lines"][0]
    assert data["speakers"][line["speaker"]] == "Kevin" and line["delivery"] == "scared"
    assert line["take"] and "Where are they?" in clip.with_name("clip.2.en.srt").read_text("utf-8")

    # Now that it is finished: a new character, and a line that keeps its original sound.
    client("POST", f"jobs/{job}/lines/{b['id']}/record",
           {"text": "Gone", "new_speaker": "Buzz", "emotion": "original", "delivery": "loud"})
    data = client("GET", f"jobs/{job}/lines")
    assert data["speakers"][data["lines"][1]["speaker"]] == "Buzz" and data["edited"]
    client("POST", f"jobs/{job}/correct", {"lines": [{"id": a["id"], "kind": "song"}]})
    client("POST", f"jobs/{job}/correct", {"lines": [{"id": a["id"], "text": "x"}]}, status=409)
    client("POST", f"jobs/{job}/update", {})
    assert client.wait(job, "done")["dubbed"] == 1

    # A step again: translating again stops at the lines when asked to.
    client("POST", f"jobs/{job}/redo", {"step": "translate", "check": True})
    assert client.wait(job, "paused")["check"]
    client("POST", f"jobs/{job}/redo", {"step": "nonsense"}, status=400)


def test_refused_lines_can_be_changed_in_the_app(client, clip):
    from revoice.pipeline import default_jobs_root
    job = _dub(client, clip, check=True)
    client.wait(job, "paused")
    ui = default_jobs_root() / job / "ui.json"
    ui.write_text(json.dumps({**json.loads(ui.read_text()), "status": "failed", "refused": ["1"],
                              "error": "ElevenLabs refuses to speak line 1."}))
    d = client("GET", f"jobs/{job}")
    assert d["refused"] == ["1"] and d["lines_ready"]
    client("POST", f"jobs/{job}/correct", {"lines": [{"id": "1", "text": "Milder"}]})
    client("POST", f"jobs/{job}/resume", {})
    assert client.wait(job, "done")["refused"] == []


def test_other_models_are_kept_with_the_keys(client, monkeypatch):
    monkeypatch.delenv("REVOICE_CLAUDE_EFFORT", raising=False)
    client("POST", "keys", {"name": "REVOICE_CLAUDE_EFFORT", "value": "extreme"}, status=400)
    client("POST", "keys", {"name": "REVOICE_CLAUDE_EFFORT", "value": "low"})
    get = lambda: {s["name"]: s["value"] for s in client("GET", "system?to=nl")["settings"]}  # noqa: E731
    assert get()["REVOICE_CLAUDE_EFFORT"] == "low"
    client("POST", "keys", {"name": "REVOICE_CLAUDE_EFFORT", "value": ""})
    assert get()["REVOICE_CLAUDE_EFFORT"] == ""
