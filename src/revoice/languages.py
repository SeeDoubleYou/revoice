"""Language names and codes.

Users type whatever comes naturally ("nl", "Dutch", "Nederlands", "nld"). Internally ReVoice uses
ISO 639-1 codes ("nl"); the output file tags audio tracks with ISO 639-2/B codes ("dut") because
that is what Matroska and MP4 players read.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str          # ISO 639-1, used everywhere inside ReVoice
    iso3: str          # ISO 639-2/B, written into the output container
    name: str          # English name
    native: str        # Endonym, shown in the UI
    ready: bool        # Tuned and tested end to end; others work but are "coming next"
    words_per_second: float  # Typical conversational speech rate, used to predict spoken length


# Speech rates are rough conversational averages (words per second). They only seed the duration
# predictor; each voice's real rate is measured from its first rendered lines.
LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in [
        Language("nl", "dut", "Dutch", "Nederlands", True, 3.8),
        Language("en", "eng", "English", "English", True, 2.7),
        Language("de", "ger", "German", "Deutsch", False, 2.6),
        Language("fr", "fre", "French", "Français", False, 3.0),
        Language("es", "spa", "Spanish", "Español", False, 3.1),
        Language("it", "ita", "Italian", "Italiano", False, 3.0),
        Language("pt", "por", "Portuguese", "Português", False, 3.0),
        Language("da", "dan", "Danish", "Dansk", False, 2.8),
        Language("sv", "swe", "Swedish", "Svenska", False, 2.8),
        Language("no", "nor", "Norwegian", "Norsk", False, 2.8),
        Language("fi", "fin", "Finnish", "Suomi", False, 2.3),
        Language("pl", "pol", "Polish", "Polski", False, 2.5),
        Language("ru", "rus", "Russian", "Русский", False, 2.5),
        Language("tr", "tur", "Turkish", "Türkçe", False, 2.6),
        Language("el", "gre", "Greek", "Ελληνικά", False, 2.7),
        Language("ja", "jpn", "Japanese", "日本語", False, 3.0),
        Language("ko", "kor", "Korean", "한국어", False, 3.0),
        Language("zh", "chi", "Chinese", "中文", False, 3.0),
    ]
}

_ALIASES: dict[str, str] = {}
for _l in LANGUAGES.values():
    for _alias in (_l.code, _l.iso3, _l.name, _l.native):
        _ALIASES[_alias.casefold()] = _l.code
_ALIASES.update({"nld": "nl", "deu": "de", "fra": "fr", "zho": "zh", "ell": "el", "flemish": "nl",
                 "vlaams": "nl", "dutch/nederlands": "nl"})


def resolve(value: str) -> Language:
    """Turn user input like "Dutch", "nl", "Nederlands" or "nld" into a Language."""
    key = value.strip().casefold()
    code = _ALIASES.get(key)
    if code is None and "-" in key:          # "nl-NL", "en-US"
        code = _ALIASES.get(key.split("-")[0])
    if code is None:
        known = ", ".join(sorted(LANGUAGES))
        raise ValueError(f"Unknown language {value!r}. Known: {known}")
    return LANGUAGES[code]


def from_container_tag(tag: str | None) -> Language | None:
    """Language of a stream tag in a media file ("eng", "dut", "en"), or None if unknown."""
    if not tag or tag.lower() in ("und", "unk", "mis", "zxx"):
        return None
    try:
        return resolve(tag)
    except ValueError:
        return None
