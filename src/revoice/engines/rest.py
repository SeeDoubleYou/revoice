"""Small HTTPS client on the standard library, so the API engines add no dependencies."""

from __future__ import annotations

import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .base import OutOfCredits


class HTTPError(RuntimeError):
    def __init__(self, status: int, body: str, url: str):
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")
        self.status = status
        self.body = body


_USED_UP = re.compile(r"quota_exceeded|payment_required|exceeds your quota|"
                      r"(insufficient|not enough|out of|no)[ _](remaining |available )?"
                      r"(credit|quota|balance|funds)", re.I)


def used_up(text: str) -> bool:
    """Whether a service's error says that the account has no credits left."""
    return bool(_USED_UP.search(text))


def refused(text: str) -> bool:
    """Whether a service's error says that it will not speak these words."""
    return "content_against_policy" in text or "may violate our Terms of Service" in text


def _service(url: str) -> str:
    host = urlsplit(url).hostname or url
    return {"api.elevenlabs.io": "ElevenLabs", "api.audioshake.ai": "AudioShake"}.get(host, host)


def _multipart(fields: dict[str, Any], files: dict[str, Path | list[Path]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        if v is None:
            continue
        if isinstance(v, bool):
            v = "true" if v else "false"
        if isinstance(v, (dict, list)):
            v = json.dumps(v)
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, paths in files.items():
        for p in paths if isinstance(paths, list) else [paths]:
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                    f"filename=\"{p.name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode()
            out += p.read_bytes() + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def _said(body: str) -> str:
    """The sentence in a service's error answer."""
    try:
        d = json.loads(body)
        d = d.get("detail") or d.get("error") or d
        return str(d.get("message") or "") if isinstance(d, dict) else str(d)
    except (ValueError, AttributeError):
        return ""


def request(method: str, url: str, *, headers: dict[str, str] | None = None,
            json_body: Any = None, fields: dict[str, Any] | None = None,
            files: dict[str, Path | list[Path]] | None = None, timeout: float = 600,
            retries: int = 3) -> bytes:
    headers = dict(headers or {})
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"
    elif fields is not None or files is not None:
        data, headers["Content-Type"] = _multipart(fields or {}, files or {})
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            # Services differ in the status they give this; ElevenLabs has used 401 and 402.
            if e.code == 402 or (e.code in (400, 401, 403, 429) and used_up(body)):
                raise OutOfCredits(_service(url), _said(body)) from None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(float(e.headers.get("retry-after") or 2 ** (attempt + 1)))
                continue
            raise HTTPError(e.code, body, url) from None
        except urllib.error.URLError:
            if attempt < retries:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise AssertionError("unreachable")


def request_json(method: str, url: str, **kw) -> Any:
    return json.loads(request(method, url, **kw) or b"null")


def download(url: str, dst: Path, timeout: float = 600) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(request("GET", url, timeout=timeout))
    return dst
