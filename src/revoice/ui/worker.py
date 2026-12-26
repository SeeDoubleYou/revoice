"""The process that does the heavy work for the browser app: `python -m revoice.ui.worker`.

One process per dub keeps the app responsive, returns all GPU memory when a dub ends, and means a
crashing model can't take the app down. It talks JSON lines: the first line on stdin is the job, then
`{"cmd": "pause"}` or, in review mode, `{"cmd": "render", "id": "12"}`. Events come back on stdout.
Closing stdin (the app quit) pauses, so a dub never runs on without the app.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import traceback
from dataclasses import asdict

from .. import engines
from ..events import Event
from ..options import Options
from ..pipeline import Job


def _interrupt_main() -> None:
    """The same as Ctrl+C on the command line, which the pipeline already treats as pause."""
    if os.name == "nt":
        import _thread
        _thread.interrupt_main()
    else:
        os.kill(os.getpid(), signal.SIGINT)


def _run(job: Job, send, redo: str | None, until: str) -> None:
    if redo:
        job.reset_from(redo)

    def listen() -> None:
        for line in sys.stdin:
            if json.loads(line).get("cmd") == "pause":
                break
        _interrupt_main()

    threading.Thread(target=listen, daemon=True).start()
    result = job.run(until)
    if result.output is None:       # stopped where the person wants to read the lines
        send({"kind": "check"})
        return
    send({"kind": "result", "output": str(result.output), "lines": result.lines,
          "dubbed": result.dubbed, "flagged": result.flagged})


def _review(job: Job, send) -> None:
    try:
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") != "render":
                break
            try:
                utt, spk = job.rerender_line(req["id"])
                send({"kind": "rendered", "line": asdict(utt), "speaker": asdict(spk)})
            except Exception as e:
                traceback.print_exc()
                send({"kind": "render_error", "id": req["id"], "message": str(e)})
    finally:
        job.close_review()


def main() -> int:
    # Libraries print to stdout; keep that channel for our events and send the rest to the log.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdin.reconfigure(encoding="utf-8")
    lock = threading.Lock()

    def send(msg: dict) -> None:
        with lock:
            channel.write(json.dumps(msg) + "\n")
            channel.flush()

    def on_event(ev: Event) -> None:
        send({"kind": ev.kind, "step": ev.step, "fraction": ev.fraction, "overall": ev.overall,
              "message": ev.message, "eta": ev.eta_seconds, "data": ev.data})

    code = 0
    try:
        spec = json.loads(sys.stdin.readline())
        job = Job(spec["input"], Options(**spec["options"]), [on_event])
        send({"kind": "device", "device": job.device})
        if spec["mode"] == "review":
            _review(job, send)
        else:
            _run(job, send, spec.get("redo"), spec.get("until") or "mix")
    except KeyboardInterrupt:
        send({"kind": "paused"})
    except engines.OutOfCredits as e:
        send({"kind": "paused", "message": str(e),
              "credits": {"service": e.service, "url": e.url}})
    except engines.Refused as e:
        send({"kind": "failed", "message": str(e), "refused": e.lines})
        code = 1
    except engines.EngineUnavailable as e:
        send({"kind": "failed", "message": str(e), "setup": True})
        code = 1
    except Exception as e:
        traceback.print_exc()
        send({"kind": "failed", "message": str(e) or type(e).__name__})
        code = 1
    sys.stderr.flush()
    # The stdin reader thread may still be blocked in a read, which a normal exit trips over.
    os._exit(code)


if __name__ == "__main__":
    main()
