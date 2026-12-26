"""The app's web server: static pages plus a small JSON API over `JobManager`.

Standard library only, so the app runs wherever Python does. It listens on this computer alone and
every request needs the key `revoice ui` puts in the link it opens (kept as a cookie afterwards):
without that, any website open in the same browser could reach into the person's files.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .. import __version__, engines, keys, media
from ..languages import LANGUAGES, from_container_tag, resolve
from ..options import LOUDNESS_PRESETS, Options
from ..pipeline import check_part, output_path
from ..setup import best_local_voice
from ..subtitles import find_subtitles, read_srt, subtitle_language
from . import files, preview
from .jobs import JobManager, UserError, uploads_root

STATIC = Path(__file__).parent / "static"
MAX_JSON = 1_000_000
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "media-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")

# What a missing engine means for the dub, in the app's words.
FALLBACKS = {
    "separator": "Music and effects will drop out under dubbed lines, because the sound "
                 "separation engine is not installed.",
    "transcriber": "Speech recognition is not installed, so ReVoice needs subtitles in the "
                   "film's own language.",
    "diarizer": "Everyone gets the same voice, because telling voices apart is not set up.",
    "translator": "Subtitles are used word for word, because no translator is set up.",
}


# The steps where the person picks who does the work. Telling voices apart comes with the listening.
SERVICES = {"separator": "Split voices from music", "transcriber": "Listen to the film",
            "translator": "Translate", "voice": "Speak the new lines"}
SERVICE_NAMES = {
    "demucs": ("Demucs", "On this computer"),
    "audioshake": ("AudioShake", "Paid, online"),
    "mixed": ("Demucs + AudioShake", "Paid for the loudest scenes only"),
    "none": ("No splitting", "Quieter original instead"),
    "faster-whisper": ("Whisper", "On this computer"),
    "scribe": ("ElevenLabs Scribe", "Paid, online"),
    "subtitles": ("Subtitles", "Read instead of listening"),
    "claude": ("Claude", "Your Claude account"),
    "ollama": ("Ollama", "On this computer"),
    "hints": ("Subtitles", "Used word for word"),
    "voxcpm": ("VoxCPM2", "On this computer"),
    "chatterbox": ("Chatterbox", "On this computer"),
    "dialogue": ("ElevenLabs dialogue", "Paid. Most natural; only text is sent"),
    "elevenlabs": ("ElevenLabs clones", "Paid. The actors' voices are sent"),
}
SERVICE_KEYS = {"audioshake": "AUDIOSHAKE_API_KEY", "mixed": "AUDIOSHAKE_API_KEY",
                "scribe": "ELEVENLABS_API_KEY",
                "claude": "ANTHROPIC_API_KEY", "dialogue": "ELEVENLABS_API_KEY",
                "elevenlabs": "ELEVENLABS_API_KEY"}


class App:
    """Shared state behind the request handlers."""

    def __init__(self, token: str, defaults: dict | None = None):
        self.token = token
        self.jobs = JobManager(defaults)
        self.defaults = defaults or {}
        self.device: str | None = None
        self.setup: dict = {"running": False, "log": "", "error": None}
        self._best_voice: str | None = None
        self._setup_lock = threading.Lock()
        threading.Thread(target=self._detect_device, daemon=True).start()

    def _detect_device(self) -> None:
        # In a separate process: loading PyTorch here would hold graphics memory the dub needs.
        proc = subprocess.run([sys.executable, "-c", "from revoice.pipeline import detect_device; "
                                                     "print(detect_device())"],
                              capture_output=True, text=True)
        self.device = (proc.stdout.strip().splitlines() or ["cpu"])[-1]

    def services(self, lang: str) -> list[dict]:
        """The steps with a choice, and for each the services that can do it. A step fixed with
        `revoice ui --engine` has that one only."""
        alone = self._default("diarizer", lang)
        out = []
        for stage, label in SERVICES.items():
            default, fixed = self._default(stage, lang), self.defaults.get(stage, "auto") != "auto"
            options = []
            for cls in engines.STAGES[stage]:
                # The makeshift ones are only shown when there is nothing better.
                if cls is not default and (fixed or cls.tier == "fallback"):
                    continue
                key = SERVICE_KEYS.get(cls.name)
                problem = cls.check(None)
                if problem and key and not os.environ.get(key):
                    problem = "Needs a key"
                elif problem:
                    problem = "Not installed"
                elif stage == "voice" and not cls.supports(lang):
                    problem = f"Does not speak {LANGUAGES[lang].name}"
                notes = [FALLBACKS[stage]] if cls.tier == "fallback" and not fixed else []
                if stage == "transcriber" and cls.name != "scribe" and alone and \
                        alone.tier == "fallback" and "diarizer" not in self.defaults:
                    notes.append(FALLBACKS["diarizer"])     # Scribe tells voices apart by itself
                title, about = SERVICE_NAMES.get(cls.name, (cls.name, cls.description))
                options.append({"name": cls.name, "title": title, "about": about,
                                "problem": problem, "notes": notes})
            out.append({"stage": stage, "label": label, "options": options,
                        "default": default.name if default else None})
        return out

    def _default(self, stage: str, lang: str) -> type[engines.Engine] | None:
        try:
            return engines.choose(stage, self.defaults.get(stage, "auto"), "standard",
                                  lang if stage == "voice" else None)[0]
        except engines.EngineUnavailable:
            return None

    def system(self, lang: str) -> dict:
        try:
            media.require_ffmpeg()
            ffmpeg = True
        except media.MediaError:
            ffmpeg = False
        return {"version": __version__, "ffmpeg": ffmpeg, "device": self.device,
                "services": self.services(lang), "paces": self.jobs.paces(),
                "keys": keys.status(), "settings": keys.settings(), "setup": self.setup,
                "voices": [e.title for e in (engines.VoxCPMVoice, engines.ChatterboxVoice)
                           if e.check() is None],
                "voice_offer": self.voice_offer(),
                "voice_engines": [{"name": e.name, "title": e.title, "ready": e.check() is None}
                                  for e in (engines.ChatterboxVoice, engines.VoxCPMVoice)],
                "languages": [{"code": x.code, "name": x.name, "native": x.native,
                               "ready": x.ready} for x in LANGUAGES.values()],
                "loudness": list(LOUDNESS_PRESETS)}

    def voice_offer(self) -> dict | None:
        """The voice engine Settings offers to install, None when the best one is here."""
        if self._best_voice is None:
            self._best_voice = best_local_voice()       # asks the graphics driver: once is enough
        cls = engines.get("voice", self._best_voice)
        if cls.check() is not None:
            return {"name": cls.name, "title": cls.title, "for": "voices"}
        if os.environ.get("ELEVENLABS_API_KEY") and engines.ChatterboxVoice.check() is not None:
            return {"name": "chatterbox", "title": "Chatterbox", "for": "dialogue"}
        return None

    def install_voice(self, name: str = "") -> None:
        name = name or (self.voice_offer() or {"name": best_local_voice()})["name"]
        if name not in ("voxcpm", "chatterbox"):
            raise UserError("Unknown voice engine.")
        with self._setup_lock:
            if self.setup["running"]:
                return
            self.setup = {"running": True, "log": "Starting", "error": None}
        threading.Thread(target=self._install, args=(name,), daemon=True).start()

    def _install(self, name: str) -> None:
        proc = subprocess.Popen([sys.executable, "-m", "revoice", "setup", name],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        last = ""
        for line in proc.stdout:
            if line.strip():
                last = line.strip()[:200]
                self.setup["log"] = last
        ok = proc.wait() == 0
        self.setup = {"running": False, "log": last, "error": None if ok else last or "It failed."}


def probe(path: str, target: str, start: str = "", length: str = "") -> dict:
    """The facts the Start screen shows about a picked file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise UserError("This file was not found.", 404)
    info = media.probe(p)
    opts = Options(target_lang=target, start=start, length=length)
    opts.validate()
    check_part(opts, info.duration)
    dubbed = info.duration - (opts.start or 0.0)
    if opts.length is not None:
        dubbed = min(dubbed, opts.length)
    audio = media.pick_audio_stream(info)
    lang = from_container_tag(audio.language)
    subs = {from_container_tag(s.language) for s in info.of("subtitle")
            if s.codec in media.TEXT_SUB_CODECS and not s.forced} - {None}
    # Files next to the film only: extracting the tracks inside it takes a while on a big film.
    sidecars = find_subtitles(p, media.MediaInfo(str(p), 0, ""), p.parent)
    found = {x.code for x in subs} | set(sidecars)
    return {"path": str(p), "name": p.name, "duration": info.duration, "dubbed": dubbed,
            "size": p.stat().st_size, "language": lang.name if lang else None,
            "language_code": lang.code if lang else None,
            "channels": audio.channels, "subtitles": [LANGUAGES[c].name for c in sorted(found)],
            "hints": target in found, "video": info.has_video,
            "output": str(output_path(p, opts, info.duration))}


def about_subtitles(path: str) -> dict:
    """What a picked subtitle file is, so the page can say whether it helps."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise UserError("This file was not found.", 404)
    lines = len(read_srt(p))
    if not lines:
        raise UserError(f"{p.name} has no subtitle lines in it.")
    code = subtitle_language(p)
    return {"path": str(p), "name": p.name, "lines": lines, "code": code,
            "language": LANGUAGES[code].name if code else None}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    app: App            # set on the subclass `serve` makes

    # ---- plumbing ------------------------------------------------------------------------------

    def log_message(self, *args) -> None:
        pass

    def _cookie_name(self) -> str:
        return f"revoice_{self.server.server_address[1]}"       # cookies ignore ports

    def _allowed(self) -> bool:
        try:
            jar = SimpleCookie(self.headers.get("Cookie", ""))
        except CookieError:
            return False
        got = jar.get(self._cookie_name())
        return got is not None and hmac.compare_digest(got.value.encode(), self.app.token.encode())

    def _local_host(self) -> bool:
        """The address must name this computer, or a hostile site could rebind its name to us."""
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _headers(self, code: int, ctype: str, length: int, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        extra = {"Cache-Control": "no-store", **(extra or {})}
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()

    def _bytes(self, data: bytes, ctype: str, code: int = 200, extra: dict | None = None) -> None:
        self._headers(code, ctype, len(data), extra)
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, data, code: int = 200) -> None:
        self._bytes(json.dumps(data).encode(), "application/json", code)

    def _file(self, path: Path, ctype: str | None = None, download: bool = False) -> None:
        """A file, with byte ranges: players seek with them, and Safari insists on them."""
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        extra = {"Accept-Ranges": "bytes"}
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m[1] or m[2]):
            if m[1]:
                start, end = int(m[1]), min(int(m[2] or size), size - 1)
            else:
                start = max(0, size - int(m[2]))
            if start > end:
                return self._bytes(b"", "text/plain", 416, {"Content-Range": f"bytes */{size}"})
            code = 206
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        if download:
            extra["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(path.name)}"
        ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._headers(code, ctype, end - start + 1, extra)
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0 and (chunk := f.read(min(left, 1 << 20))):
                self.wfile.write(chunk)
                left -= len(chunk)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_JSON:
            raise UserError("Request too large.", 413)
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise UserError("Expected JSON.", 415)
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise UserError("Expected JSON.") from None
        if not isinstance(data, dict):
            raise UserError("Expected a JSON object.")
        return data

    def _handle(self) -> None:
        url = urlsplit(self.path)
        self.query = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = unquote(url.path)
        try:
            if not self._local_host():
                self.close_connection = True
                return self._bytes(b"Not allowed", "text/plain", 403)
            key = self.query.get("key")
            if path == "/" and key and hmac.compare_digest(key.encode(), self.app.token.encode()):
                # Into a cookie and out of the address bar and history. Not SameSite=Strict: a browser
                # leaves that out when the link was clicked on another page, such as a chat.
                return self._bytes(b"", "text/plain", 303, {
                    "Location": "/", "Set-Cookie": f"{self._cookie_name()}={self.app.token}; "
                                                   "Path=/; HttpOnly; SameSite=Lax; "
                                                   "Max-Age=31536000"})
            if not self._allowed():
                self.close_connection = True        # a request body may still be waiting
                return self._bytes(b"Open ReVoice by running: revoice ui", "text/plain", 403)
            origin = self.headers.get("Origin")
            if self.command != "GET" and origin and \
                    origin != f"http://{self.headers.get('Host')}":
                self.close_connection = True
                return self._bytes(b"Not allowed", "text/plain", 403)
            for method, pattern, fn in ROUTES:
                m = re.fullmatch(pattern, path)
                if m and method == ("GET" if self.command == "HEAD" else self.command):
                    return fn(self, *m.groups())
            self.close_connection = self.command not in ("GET", "HEAD")
            self._json({"error": "Not found"}, 404)
        except UserError as e:
            self._fail(str(e), e.code, e.extra)
        except (ValueError, FileNotFoundError, media.MediaError) as e:
            self._fail(str(e), 400)
        except (ConnectionError, TimeoutError):
            self.close_connection = True        # the browser moved on, e.g. a seek
        except PermissionError:
            self._fail("ReVoice is not allowed to open this. Check the folder's permissions.", 403)
        except OSError as e:
            self._fail(str(e), 500)

    def _fail(self, message: str, code: int, extra: dict | None = None) -> None:
        self.close_connection = self.command != "GET"       # an unread body would garble the next
        try:
            self._json({"error": message, **(extra or {})}, code)
        except ConnectionError:
            self.close_connection = True

    do_GET = do_HEAD = do_POST = do_DELETE = _handle

    # ---- pages ---------------------------------------------------------------------------------

    def index(self) -> None:
        self._bytes((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")

    def static(self, name: str) -> None:
        types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".svg": "image/svg+xml"}
        path = STATIC / name
        if not path.is_file():
            raise UserError("Not found", 404)
        self._bytes(path.read_bytes(), types[path.suffix])

    # ---- this computer -------------------------------------------------------------------------

    def ping(self) -> None:
        self._json({"app": "revoice", "version": __version__})

    def system(self) -> None:
        self._json(self.app.system(resolve(self.query.get("to", "nl")).code))

    def browse(self) -> None:
        exts = {".srt"} if self.query.get("kind") == "subs" else files.VIDEO_EXT
        self._json(files.listing(self.query.get("path"), exts))

    def probe(self) -> None:
        self._json(probe(self.query.get("path", ""), resolve(self.query.get("to", "nl")).code,
                         self.query.get("start", ""), self.query.get("length", "")))

    def subtitles(self) -> None:
        self._json(about_subtitles(self.query.get("path", "")))

    def locate(self) -> None:
        b = self._body()
        recent = [Path(j["input"]).parent for j in self.app.jobs.list()[:20]]
        found = files.locate(str(b.get("name", "")), int(b.get("size", -1)), recent)
        self._json({"path": str(found) if found else None})

    def upload(self) -> None:
        """Copy in a dropped file that isn't in one of the usual folders."""
        name = Path(self.query.get("name", "").replace("\\", "/")).name
        if Path(name).suffix.lower() not in files.VIDEO_EXT:
            raise UserError("This is not a video file ReVoice knows.")
        name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name)
        left = int(self.headers.get("Content-Length") or 0)
        uploads_root().mkdir(parents=True, exist_ok=True)
        if left + (1 << 30) > shutil.disk_usage(uploads_root()).free:
            raise UserError("There is not enough free disk space to copy this file.", 507)
        folder = uploads_root() / secrets.token_hex(6)
        folder.mkdir()
        try:
            with open(folder / name, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ConnectionError("upload stopped")
                    f.write(chunk)
                    left -= len(chunk)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self._json({"path": str(folder / name)})

    def save_key(self) -> None:
        b = self._body()
        keys.save(str(b.get("name")), str(b.get("value", "")))
        self._json({"keys": keys.status()})

    def setup_voice(self) -> None:
        self.app.install_voice(str(self._body().get("name") or ""))
        self._json({"ok": True})

    # ---- dubs ----------------------------------------------------------------------------------

    def jobs(self) -> None:
        self._json({"jobs": self.app.jobs.list()})

    def job_start(self) -> None:
        b = self._body()
        options = b.get("options") or {}
        if not isinstance(options, dict):
            raise UserError("Expected options as an object.")
        self._json({"id": self.app.jobs.start(str(b.get("path", "")), str(b.get("to", "nl")),
                                              options, bool(b.get("fresh")),
                                              bool(b.get("check")))})

    def job(self, job: str) -> None:
        self._json(self.app.jobs.detail(job))

    def job_delete(self, job: str) -> None:
        self.app.jobs.delete(job)
        self._json({"ok": True})

    def job_action(self, job: str, action: str) -> None:
        self._body()
        jobs = self.app.jobs
        if action == "reveal":
            files.reveal(self._output(job))
        else:
            {"pause": jobs.pause, "resume": jobs.resume, "update": jobs.update_file}[action](job)
        self._json({"ok": True})

    def job_continue(self, job: str) -> None:
        b = self._body()
        self._json({"id": self.app.jobs.carry_on(job, str(b.get("length") or ""),
                                                 bool(b.get("check")))})

    def job_redo(self, job: str) -> None:
        b = self._body()
        self.app.jobs.redo(job, str(b.get("step")), bool(b.get("check")), str(b.get("echo") or ""))
        self._json({"ok": True})

    def job_correct(self, job: str) -> None:
        b = self._body()
        lines, speakers = b.get("lines") or [], b.get("speakers") or []
        if not all(isinstance(x, list) and all(isinstance(y, dict) for y in x)
                   for x in (lines, speakers)):
            raise UserError("Expected lists of lines and speakers.")
        self.app.jobs.correct(job, lines, speakers)
        self._json({"ok": True})

    def _output(self, job: str) -> Path:
        out = Path(self.app.jobs.state(job).get("output") or "missing")
        if not out.is_file():
            raise UserError("The new file is no longer where ReVoice saved it.", 404)
        return out

    def download(self, job: str) -> None:
        self._file(self._output(job), download=True)

    def lines(self, job: str) -> None:
        self._json(self.app.jobs.lines(job))

    def voice(self, job: str) -> None:
        b = self._body()
        self.app.jobs.rename_voice(job, str(b.get("id")), str(b.get("name", "")))
        self._json({"ok": True})

    def line_record(self, job: str, line: str) -> None:
        b = self._body()
        self.app.jobs.record(job, line, str(b.get("text", "")), str(b.get("speaker", "")),
                             str(b.get("emotion", "original")),
                             str(b["delivery"]) if "delivery" in b else None,
                             str(b.get("new_speaker") or ""))
        self._json({"ok": True})

    def line_approve(self, job: str, line: str) -> None:
        self._body()
        self.app.jobs.approve(job, line)
        self._json({"ok": True})

    def line_sound(self, job: str, line: str, track: str) -> None:
        folder, script = self.app.jobs.folder(job), self.app.jobs.script(job)
        u = next((x for x in script.utterances if x.id == line), None) if script else None
        if u is None or (track == "dub" and not u.render):
            raise UserError("This line has no recording yet.", 404)
        if track == "dub":
            data = preview.wav16(folder / u.render.path)
        else:
            data = preview.wav16(folder / "audio" / "original.wav", u.start, u.end)
        self._bytes(data, "audio/wav")

    def clip(self, job: str, index: str, track: str) -> None:
        folder = self.app.jobs.folder(job)
        state = self.app.jobs.state(job)
        video = Path(state.get("source") or state.get("input", ""))
        if not video.is_file():
            raise UserError("The original file has moved, so it can't be played here.", 404)
        sound = folder / ("out/dub_mix.wav" if track == "dub" else "audio/original.wav")
        self._file(preview.clip(folder, video, sound, int(index), track), "video/mp4")


_JOB = r"/api/jobs/([A-Za-z0-9-]+)"
ROUTES = [
    ("GET", r"/", Handler.index),
    ("GET", r"/static/([a-z]+\.(?:js|css|svg))", Handler.static),
    ("GET", r"/api/ping", Handler.ping),
    ("GET", r"/api/system", Handler.system),
    ("GET", r"/api/files", Handler.browse),
    ("GET", r"/api/probe", Handler.probe),
    ("GET", r"/api/subtitles", Handler.subtitles),
    ("POST", r"/api/locate", Handler.locate),
    ("POST", r"/api/upload", Handler.upload),
    ("POST", r"/api/keys", Handler.save_key),
    ("POST", r"/api/setup/voice", Handler.setup_voice),
    ("GET", r"/api/jobs", Handler.jobs),
    ("POST", r"/api/jobs", Handler.job_start),
    ("GET", _JOB, Handler.job),
    ("DELETE", _JOB, Handler.job_delete),
    ("POST", _JOB + r"/(pause|resume|update|reveal)", Handler.job_action),
    ("POST", _JOB + r"/continue", Handler.job_continue),
    ("POST", _JOB + r"/redo", Handler.job_redo),
    ("POST", _JOB + r"/correct", Handler.job_correct),
    ("GET", _JOB + r"/download", Handler.download),
    ("GET", _JOB + r"/lines", Handler.lines),
    ("POST", _JOB + r"/voices", Handler.voice),
    ("POST", _JOB + r"/lines/([^/]+)/record", Handler.line_record),
    ("POST", _JOB + r"/lines/([^/]+)/approve", Handler.line_approve),
    ("GET", _JOB + r"/lines/([^/]+)/(dub|original)\.wav", Handler.line_sound),
    ("GET", _JOB + r"/clip/(\d+)/(dub|original)\.mp4", Handler.clip),
]


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse lets two programs share a port; elsewhere it only skips TIME_WAIT.
    allow_reuse_address = sys.platform != "win32"

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def serve(app: App, port: int) -> Server:
    """A bound server on this computer only; the caller runs `serve_forever()`."""
    handler = type("BoundHandler", (Handler,), {"app": app})
    return Server(("127.0.0.1", port), handler)
