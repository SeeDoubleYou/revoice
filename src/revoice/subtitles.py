"""Subtitle files: reading, writing, finding them, and lining them up with the script.

Subtitles play two roles. Target-language subtitles are translation hints. Source-language subtitles
(captions, SDH) fix ASR mistakes on names and slang, and can stand in for ASR altogether.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

from .languages import from_container_tag, resolve
from .media import TEXT_SUB_CODECS, MediaInfo, extract_subtitle


@dataclass
class Cue:
    start: float
    end: float
    text: str


_TIME = r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
_CUE = re.compile(_TIME + r"\s*-->\s*" + _TIME)
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_SDH = re.compile(r"\[[^\]]*\]|\([A-Z][A-Z ]+\)|^[A-Z][A-Z .'-]+:\s*", re.M)  # [DOOR SLAMS], KEVIN:


def _secs(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_srt(text: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", "").strip())
    for block in blocks:
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = _CUE.search(line)
            if m:
                g = m.groups()
                body = " ".join(lines[i + 1:])
                body = html.unescape(_TAGS.sub("", body)).strip()
                body = re.sub(r"\s+", " ", body.replace(" - ", " ").lstrip("- "))
                if body:
                    cues.append(Cue(_secs(*g[:4]), _secs(*g[4:]), body))
                break
    return sorted(cues, key=lambda c: c.start)


def read_srt(path: str | Path) -> list[Cue]:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return parse_srt(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return []


def strip_sdh(text: str) -> str:
    """Remove sound descriptions and speaker labels from captions."""
    return re.sub(r"\s+", " ", _SDH.sub("", text)).strip()


def _fmt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: str | Path) -> Path:
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{_fmt(c.start)} --> {_fmt(c.end)}\n{c.text}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return Path(path)


def cut_cues(cues: list[Cue], start: float, end: float) -> list[Cue]:
    """The cues between start and end, timed from start."""
    return [Cue(max(c.start, start) - start, min(c.end, end) - start, c.text)
            for c in cues if c.end > start and c.start < end]


# ---- which language ----------------------------------------------------------------------------

# Words that are common in film dialogue and tell the languages apart.
_COMMON = {code: set(words.split()) for code, words in {
    "nl": "het een van ik niet dat je is en wat we zijn op voor met heb maar ze aan hij dit ben naar "
          "er hebben mijn nog geen wij jij kan goed waar hier",
    "en": "the you to and of is it that what this we have are your my not do don't i'm it's was for on "
          "with he they where here can know",
    "de": "ich sie das ist du nicht die und es der wir zu ein er mit mir wie haben auf dich dass eine "
          "wo hier kann auch",
    "fr": "je de est pas le vous la tu que un il et les ce une nous mais pour des qui dans c'est j'ai "
          "où ici avec",
    "es": "que de no la el es en lo un por qué una te los se con para mi está si bien pero yo su dónde "
          "aquí muy",
    "it": "che di non è la il un sono per mi ho una ma ti lo si con cosa hai se come questo della dove "
          "qui sei",
    "pt": "que não o de um é uma eu para se com por isso está mas você ele do da os em meu bem onde "
          "aqui muito",
    "da": "det er jeg ikke du at en og har vi til på hvad med mig for den så af dig hvor her noget "
          "være",
    "sv": "det är jag inte du att en och har vi på vad med mig för den så av dig var här något till "
          "vara",
    "no": "det er jeg ikke du å en og har vi til på hva med meg for den så av deg hvor her noe være",
    "fi": "on ei se en ja että hän mitä mutta olen oli niin minun sinun minä sinä nyt tämä kun ole "
          "missä täällä",
    "pl": "nie to się w na i że co jest do tak jak mnie za ale o ja z ty czy tu gdzie dla jestem",
    "tr": "bir bu ne ve için değil ben sen çok mi var evet hayır o da de ama gibi daha nerede "
          "burada",
}.items()}
_SCRIPTS = [("ja", "\u3040-\u30ff"), ("ko", "\uac00-\ud7af"), ("zh", "\u4e00-\u9fff"),
            ("ru", "\u0400-\u04ff"), ("el", "\u0370-\u03ff")]


def guess_language(cues: list[Cue]) -> str | None:
    """The language the lines are written in, or None when that is not clear."""
    text = " ".join(c.text for c in cues[:400]).casefold().replace("\u2019", "'")
    letters = sum(ch.isalpha() for ch in text)
    for code, chars in _SCRIPTS:        # Japanese before Chinese: it uses both scripts
        if letters and len(re.findall(f"[{chars}]", text)) > 0.3 * letters:
            return code
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text)
    hits = sorted(((sum(w in common for w in words), code) for code, common in _COMMON.items()),
                  reverse=True)
    (best, code), (second, _) = hits[:2]
    return code if best >= 3 and best >= 0.12 * len(words) and best >= 1.25 * second else None


def subtitle_language(path: Path) -> str | None:
    """The language of a subtitle file the person picked. What it says goes before its name, which
    may hold no language, or a word of the title that looks like one ("It.2017.srt")."""
    code = guess_language(read_srt(path))
    if code:
        return code
    for part in reversed(path.stem.split(".")):
        try:
            return resolve(part).code
        except ValueError:
            continue
    return None


# ---- finding subtitles -------------------------------------------------------------------------


def _lang_from_filename(path: Path, video: Path) -> str | None:
    """'Movie.nl.srt', 'Movie.Dutch.srt', 'Movie.en.sdh.srt' -> language code."""
    rest = path.name[len(video.stem):] if path.name.startswith(video.stem) else path.name
    for part in reversed([p for p in re.split(r"[._\- ]", rest) if p and p.lower() != "srt"]):
        try:
            return resolve(part).code
        except ValueError:
            continue
    return None


def find_subtitles(video: Path, info: MediaInfo, workdir: Path,
                   ignore: str | None = None) -> dict[str, Path]:
    """All text subtitles we can use, keyed by language code. Sidecar files win over embedded
    tracks; full subtitles win over forced-only tracks."""
    found: dict[str, Path] = {}
    for sidecar in sorted(video.parent.glob(f"{glob_escape(video.stem)}*.srt")):
        if str(sidecar) == ignore:
            continue
        lang = _lang_from_filename(sidecar, video)
        if lang and lang not in found:
            found[lang] = sidecar
    subs = sorted(info.of("subtitle"), key=lambda s: (s.forced, s.hearing_impaired))
    for s in subs:
        lang = from_container_tag(s.language)
        if not lang or lang.code in found or s.codec not in TEXT_SUB_CODECS or s.forced:
            continue
        dst = workdir / f"embedded.{s.index}.{lang.code}.srt"
        try:
            found[lang.code] = extract_subtitle(video, s.index, dst)
        except Exception:
            continue
    return found


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


# ---- alignment ---------------------------------------------------------------------------------


def overlapping_text(cues: list[Cue], start: float, end: float, min_overlap: float = 0.3) -> str:
    """Text of the cues that overlap [start, end] by at least min_overlap of the cue or the span."""
    parts = []
    for c in cues:
        ov = min(end, c.end) - max(start, c.start)
        if ov <= 0:
            continue
        if ov >= min_overlap * min(c.end - c.start, end - start):
            parts.append(c.text)
    # Subtitle cues often span two utterances; de-duplicate repeated text.
    seen: list[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return " ".join(seen)
