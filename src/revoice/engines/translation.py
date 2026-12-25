"""Stage 3: translate each line so it means the same and takes the same time to say.

The translator gets the line, its speaker, the scene around it, the existing target-language
subtitle as a hint, and a time budget. It returns several candidates at different lengths; the
pipeline predicts how long each takes to speak and keeps the best one that fits.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
from pathlib import Path
from urllib.parse import urlsplit

from ..atomic import write_text
from ..languages import LANGUAGES
from .base import LineRequest, OutOfCredits, Translator, env, module_missing
from .rest import request_json

# ---- prompts (shared by the LLM engines) -------------------------------------------------------

SYSTEM = """You are the dialogue translator for a film dub. Your translations are spoken by voice \
actors over the original picture, so each line must say what the original says, in the voice of \
that character, in about the same time.

Rules:
- Natural spoken {target}, the way people really talk in a dubbed film. Not subtitle style.
- Keep meaning, intent, register, humour and emotion. Adapt idioms and jokes rather than translating \
them word for word.
- Keep character names. Use the glossary for names, terms and forms of address, consistently.
- Each line has a time budget in seconds and a rough word budget. A line that is too long cannot be \
spoken in time, so prefer a shorter phrasing over a literal one when they mean the same.
- The existing {target} subtitle, when given, is a hint: use its word choices and names where they \
fit, but subtitles are condensed for reading, so add back nuance when there is time.
- The original comes from speech recognition and can be misheard. Where a line makes no sense, work \
out from the scene and the subtitle what was really said, and translate that.
- Someone who only hears the dub must understand every line. Never cut a line down to a fragment \
that only makes sense beside the original.
- Output only the spoken words: no stage directions, speaker names, quotes or notes."""

GLOSSARY_TASK = """Read the whole script above. Return:
1. glossary: names, places, recurring terms and catchphrases, each with how it should appear in \
{target} (usually unchanged for names).
2. address: for {target}, which form of address each pair of characters uses (for Dutch: "je" or \
"u"), as short notes.
3. speaker_names: for each speaker id, the character's name if the dialogue makes it clear (someone \
addresses them by name, or they introduce themselves), else an empty name. Also what kind of person \
speaks: man, woman, boy or girl, or unclear when the dialogue leaves it open."""

WHO_TASK = """The speaker labels in the script above come from software that tells voices apart by \
sound. In busy scenes it goes wrong: people who sound alike share a label, one person has several, or \
a quick exchange between two people is one line. Work out who really says each line, from what is \
said, who is addressed, who answers, and what you know of this film if you recognise it. A label is \
evidence too: where the dialogue leaves it open, follow the person that label mostly belongs to.
Return:
1. people: everyone who speaks, by character name, or by a short description for someone without one \
("Pizza boy", "Van driver"). For people known from earlier parts, use exactly the same name. Say what \
kind of person each is. The words of a song on the soundtrack, on television or sung by someone \
belong to a "singer", named after the song; songs are not dubbed.
2. lines: for every line id, who says it: a name from people.
3. splits: only lines in which more than one person speaks: the line cut into parts, each with who \
says it. The parts together must be the exact words of the line, in the same order."""

CHUNK_TASK = """Translate these lines into {target}. For each line give 3 candidates: the most \
natural translation that fits the budget, a shorter one, and a still shorter one that keeps the \
essential meaning. All three must be complete, speakable lines.
Also give the delivery: two to five plain English words for how the actor plays the line in this \
scene, about the voice only, e.g. "annoyed, in a hurry" or "whispering, scared".

{lines}"""

SHORTEN_TASK = """This {target} line for {speaker} took {ratio:.0%} of the time available \
({seconds:.1f} s):
"{current}"
Original ({source_lang}): "{source}"
{hint}
Give 3 shorter {target} versions, each at most {words} words, that keep the essential meaning and \
still sound natural when spoken. Each must be something a person would really say, not a telegram: \
leave out a side detail rather than the small words that hold a sentence together."""


def _budget_words(seconds: float, lang: str) -> int:
    wps = LANGUAGES[lang].words_per_second if lang in LANGUAGES else 2.8
    return max(1, round(seconds * wps))


def _script_listing(script) -> str:
    out = []
    for u in script.speech():
        out.append(f"[{u.id}] {u.start:7.1f}s {u.speaker}: {u.text}")
    return "\n".join(out)


def _line_block(lines: list[LineRequest], target: str) -> str:
    out = []
    for ln in lines:
        s = (f"- id {ln.id} | {ln.speaker} | {ln.seconds:.1f} s, about "
             f"{_budget_words(ln.seconds, target)} words | {ln.source}")
        if ln.hint:
            s += f"\n  subtitle hint: {ln.hint}"
        out.append(s)
    return "\n".join(out)


_CANDIDATES_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "candidates": {"type": "array", "items": {"type": "string"}},
                    "delivery": {"type": "string"},
                },
                "required": ["id", "candidates", "delivery"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}

_GLOSSARY_SCHEMA = {
    "type": "object",
    "properties": {
        "glossary": {"type": "array", "items": {
            "type": "object",
            "properties": {"term": {"type": "string"}, "translation": {"type": "string"}},
            "required": ["term", "translation"], "additionalProperties": False}},
        "address": {"type": "array", "items": {"type": "string"}},
        "speaker_names": {"type": "array", "items": {
            "type": "object",
            "properties": {"speaker": {"type": "string"}, "name": {"type": "string"},
                           "kind": {"type": "string",
                                    "enum": ["man", "woman", "boy", "girl", "unclear"]}},
            "required": ["speaker", "name", "kind"], "additionalProperties": False}},
    },
    "required": ["glossary", "address", "speaker_names"],
    "additionalProperties": False,
}

def _object(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _list(item: dict) -> dict:
    return {"type": "array", "items": item}


_TEXT = {"type": "string"}
_WHO_SCHEMA = _object(
    people=_list(_object(name=_TEXT, kind={"type": "string", "enum": [
        "man", "woman", "boy", "girl", "singer", "unclear"]})),
    lines=_list(_object(id=_TEXT, who=_TEXT)),
    splits=_list(_object(id=_TEXT, parts=_list(_object(who=_TEXT, text=_TEXT)))))

_SHORTER_SCHEMA = {
    "type": "object",
    "properties": {"candidates": {"type": "array", "items": {"type": "string"}}},
    "required": ["candidates"],
    "additionalProperties": False,
}

CHUNK = 40


def _set_delivery(script, item: dict) -> None:
    note = re.sub(r"[^\w ,'-]", "", str(item.get("delivery") or "")).strip()[:80]
    for u in script.utterances:
        if u.id == str(item.get("id")):
            u.delivery = note


# No credits, or a spend limit: the tier's (a 429 with a code) or one's own (a 400).
_USED_UP = re.compile(r"credit balance is too low|enforced_spend_limit_reached|billing_error|"
                      r"reached your (specified )?(workspace )?API usage limits", re.I)


class ClaudeTranslator(Translator):
    """Claude via the Anthropic API. The whole film's script sits in a cached system prompt, so
    every chunk is translated with full-film context at little extra cost."""

    name = "claude"
    tier = "standard"
    description = "Claude (Anthropic API; needs ANTHROPIC_API_KEY or `ant auth login`)"
    model = env("REVOICE_CLAUDE_MODEL") or "claude-opus-5-5"
    effort = env("REVOICE_CLAUDE_EFFORT") or "high"

    @classmethod
    def check(cls, ctx=None):
        miss = module_missing("anthropic", "claude")
        if miss:
            return miss
        if env("ANTHROPIC_API_KEY") or env("ANTHROPIC_AUTH_TOKEN") or _has_ant_profile():
            return None
        return "run `ant auth login` or set ANTHROPIC_API_KEY"

    def __init__(self, ctx):
        super().__init__(ctx)
        import anthropic
        self.client = anthropic.Anthropic()
        self._system: list[dict] | None = None
        self._notes = ""

    def _ask(self, task: str, schema: dict, script) -> dict:
        """Claude's answer. Answers are kept in the dub's folder: after a pause the same questions
        come by again, up to the one that was not answered yet, and cost nothing."""
        key = json.dumps([self.model, self.effort, self._system_blocks(script), task, schema])
        kept = self.ctx.path("answers", hashlib.sha1(key.encode()).hexdigest()[:20] + ".json")
        if kept.exists():
            return json.loads(kept.read_text(encoding="utf-8"))
        import anthropic
        try:
            answer = self._send(task, schema, script)
        except anthropic.APIStatusError as e:
            if e.status_code == 402 or _USED_UP.search(str(e)):
                raise OutOfCredits("Claude", str(getattr(e, "message", e))) from None
            raise
        write_text(kept, json.dumps(answer))
        return answer

    def _send(self, task: str, schema: dict, script) -> dict:
        # Streamed: the SDK refuses a long answer in one piece, as it could time out.
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=128_000,         # who says what in a whole film is one long answer
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=self._system_blocks(script),
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": task}],
        ) as stream:
            resp = stream.get_final_message()
        self._count(resp.usage)
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude declined to translate this part of the script.")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("translation response was cut off; try a smaller chunk")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    def _count(self, usage) -> None:
        """Add up what this dub used, in `usage.json` in its folder."""
        path = self.ctx.path("usage.json")
        try:
            total = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            total = {}
        mine = total.setdefault("claude", {"requests": 0})
        mine["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                  "cache_read_input_tokens"):
            mine[k] = mine.get(k, 0) + (getattr(usage, k, None) or 0)
        write_text(path, json.dumps(total, indent=1))

    def _system_blocks(self, script) -> list[dict]:
        target = LANGUAGES[script.target_lang].name
        source = LANGUAGES[script.source_lang].name if script.source_lang in LANGUAGES else "source"
        listing = _script_listing(script)
        notes = f"\n\nGlossary and notes:\n{self._notes}" if self._notes else ""
        known = [f"{s.id} = {s.name}" for s in script.speakers.values() if s.known]
        if known:
            notes += "\n\nThis is a later part of the film. Speakers from the earlier parts:\n" \
                     + "\n".join(known)
        if script.before:
            notes += "\n\nThe last lines before this part, as they were dubbed:\n" \
                     + "\n".join(script.before)
        return [
            {"type": "text", "text": SYSTEM.format(target=target)},
            {"type": "text",
             "text": f"Full {source} script of the title (id, start time, speaker, line):\n{listing}"
                     + notes,
             "cache_control": {"type": "ephemeral"}},
        ]

    def who_speaks(self, script) -> dict:
        return self._ask(WHO_TASK, _WHO_SCHEMA, script)

    def name_speakers(self, script) -> dict[str, str]:
        target = LANGUAGES[script.target_lang].name
        data = self._ask(GLOSSARY_TASK.format(target=target), _GLOSSARY_SCHEMA, script)
        for g in data.get("glossary", []):
            script.glossary[g["term"]] = g["translation"]
        script.address = list(dict.fromkeys([*script.address, *data.get("address", [])]))
        self._notes = "\n".join([*(f"{k} -> {v}" for k, v in script.glossary.items()), *script.address])
        for d in data.get("speaker_names", []):
            spk = script.speakers.get(d["speaker"])
            if spk and not spk.kind and d.get("kind") != "unclear":
                spk.kind = d.get("kind", "")
        return {d["speaker"]: d["name"] for d in data.get("speaker_names", [])}

    def translate(self, script, lines: list[LineRequest]) -> dict[str, list[str]]:
        target = LANGUAGES[script.target_lang].name
        out: dict[str, list[str]] = {}
        for i in range(0, len(lines), CHUNK):
            chunk = lines[i:i + CHUNK]
            data = self._ask(CHUNK_TASK.format(target=target,
                                               lines=_line_block(chunk, script.target_lang)),
                             _CANDIDATES_SCHEMA, script)
            for item in data.get("lines", []):
                cands = [c.strip() for c in item.get("candidates", []) if c.strip()]
                if cands:
                    out[str(item["id"])] = cands
                    _set_delivery(script, item)
            self.ctx.progress.emit("translate", min(1.0, (i + len(chunk)) / len(lines)))
        missing = [ln for ln in lines if ln.id not in out]
        if missing and len(missing) < len(lines):
            out.update(self.translate(script, missing))
        return out

    def shorten(self, script, line: LineRequest, current: str, ratio: float) -> list[str]:
        lang = script.target_lang
        target = LANGUAGES[lang].name
        source = LANGUAGES[script.source_lang].name if script.source_lang in LANGUAGES else "source"
        task = SHORTEN_TASK.format(
            target=target, speaker=line.speaker, ratio=ratio, seconds=line.seconds,
            current=current, source_lang=source, source=line.source,
            hint=f'Subtitle hint: "{line.hint}"' if line.hint else "",
            words=max(1, int(_budget_words(line.seconds, lang) * 0.9)))
        data = self._ask(task, _SHORTER_SCHEMA, script)
        return [c.strip() for c in data.get("candidates", []) if c.strip()]


def _has_ant_profile() -> bool:
    return (Path.home() / ".config" / "anthropic").is_dir()


class OllamaTranslator(Translator):
    """A local open-weight model through Ollama (https://ollama.com). Free and offline; quality
    depends on the model (REVOICE_OLLAMA_MODEL, default qwen3:32b)."""

    name = "ollama"
    tier = "standard"
    description = "local LLM through Ollama (free, offline; quality depends on the model)"
    url = env("OLLAMA_HOST") or "http://127.0.0.1:11434"
    model = env("REVOICE_OLLAMA_MODEL") or "qwen3:32b"

    @classmethod
    def check(cls, ctx=None):
        try:
            # Windows takes 2 s to say that nothing listens on a port; the app asks this often.
            at = urlsplit(cls.url)
            local = at.hostname in ("127.0.0.1", "localhost")
            socket.create_connection((at.hostname, at.port or (443 if at.scheme == "https" else 80)),
                                     timeout=0.4 if local else 2).close()
            tags = request_json("GET", f"{cls.url}/api/tags", timeout=2, retries=0)
        except Exception:
            return "start Ollama (https://ollama.com) or set OLLAMA_HOST"
        names = {m.get("name") for m in tags.get("models", [])}
        if cls.model not in names:
            return f"run `ollama pull {cls.model}` (or set REVOICE_OLLAMA_MODEL)"
        return None

    def _chat(self, system: str, task: str, schema: dict) -> dict:
        data = request_json("POST", f"{self.url}/api/chat", json_body={
            "model": self.model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": task}],
            "options": {"temperature": 0.4},
        }, timeout=1800)
        return json.loads(data["message"]["content"])

    def translate(self, script, lines: list[LineRequest]) -> dict[str, list[str]]:
        target = LANGUAGES[script.target_lang].name
        system = SYSTEM.format(target=target)
        out: dict[str, list[str]] = {}
        by_id = {u.id: u for u in script.utterances}
        speech = script.speech()
        index = {u.id: i for i, u in enumerate(speech)}
        for i in range(0, len(lines), 15):
            chunk = lines[i:i + 15]
            # Local models have short context: give the scene around the chunk, not the film.
            lo = max(0, index.get(chunk[0].id, 0) - 15)
            hi = index.get(chunk[-1].id, len(speech) - 1) + 15
            scene = "\n".join(f"{u.speaker}: {u.text}" for u in speech[lo:hi])
            task = f"Scene:\n{scene}\n\n" + CHUNK_TASK.format(
                target=target, lines=_line_block(chunk, script.target_lang))
            data = self._chat(system, task, _CANDIDATES_SCHEMA)
            for item in data.get("lines", []):
                if str(item.get("id")) in by_id:
                    out[str(item["id"])] = [c.strip() for c in item.get("candidates", [])
                                            if c.strip()]
                    _set_delivery(script, item)
            self.ctx.progress.emit("translate", min(1.0, (i + len(chunk)) / len(lines)))
        return out

    def shorten(self, script, line, current, ratio):
        target = LANGUAGES[script.target_lang].name
        task = SHORTEN_TASK.format(
            target=target, speaker=line.speaker, ratio=ratio, seconds=line.seconds,
            current=current, source_lang="original", source=line.source,
            hint=f'Subtitle hint: "{line.hint}"' if line.hint else "",
            words=max(1, int(_budget_words(line.seconds, script.target_lang) * 0.9)))
        data = self._chat(SYSTEM.format(target=target), task, _SHORTER_SCHEMA)
        return [c.strip() for c in data.get("candidates", []) if c.strip()]


class SubtitleHintTranslator(Translator):
    """Uses the existing target-language subtitles as the translation, unchanged. No LLM, so it
    runs anywhere, but subtitles are condensed for reading and do not fit speech timing well.
    Lines without a subtitle are left undubbed (the original voice stays)."""

    name = "hints"
    tier = "fallback"
    description = "existing target-language subtitles as the translation (no LLM)"

    def translate(self, script, lines: list[LineRequest]) -> dict[str, list[str]]:
        out = {}
        for ln in lines:
            if ln.hint:
                out[ln.id] = [re.sub(r"\s+", " ", ln.hint).strip()]
        return out
