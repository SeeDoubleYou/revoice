"""Signal helpers: levels, trimming, pitch, and the singing detector."""

from __future__ import annotations

import numpy as np


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


def active_rms_db(x: np.ndarray, sr: int, frame: float = 0.02, floor_db: float = -50.0) -> float:
    """RMS level over the frames that carry sound, so pauses inside a line don't pull it down."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n = max(1, int(sr * frame))
    k = len(mono) // n
    if k == 0:
        return rms_db(mono)
    frames = mono[: k * n].reshape(k, n)
    db = 20 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9)
    loud = db[db > max(floor_db, db.max() - 30)]
    if loud.size == 0:
        return rms_db(mono)
    return float(10 * np.log10(np.mean(10 ** (loud / 10))))


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -45.0,
                 pad: float = 0.03) -> np.ndarray:
    """Cut leading and trailing silence that TTS engines often add."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n = max(1, int(sr * 0.01))
    k = len(mono) // n
    if k == 0:
        return x
    frames = mono[: k * n].reshape(k, n)
    db = 20 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9)
    peak = db.max()
    on = np.where(db > max(threshold_db, peak - 40))[0]
    if on.size == 0:
        return x
    a = max(0, on[0] * n - int(pad * sr))
    b = min(len(mono), (on[-1] + 1) * n + int(pad * sr))
    return x[a:b]


def cut_after_words(x: np.ndarray, sr: int, text_end: float, text: str,
                    pause: float = 0.15) -> np.ndarray:
    """Cut a take at the first pause after its words. `text_end` is about when the voice engine got
    to the last letters; whatever follows the pause is noise or the line said again."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n = max(1, int(sr * 0.01))
    k = len(mono) // n
    if k == 0:
        return x
    db = 20 * np.log10(np.sqrt(np.mean(mono[: k * n].reshape(k, n).astype(np.float64) ** 2, axis=1))
                       + 1e-9)
    # Nobody says more than 25 letters a second: an earlier end is a mistake of the engine.
    end = int(100 * max(text_end, sum(c.isalnum() for c in text) / 25))
    quiet = db < np.percentile(db[: max(end, 0) + 30], 90) - 22
    sound = np.flatnonzero(~quiet)
    if not sound.size:
        return x
    run = 0
    for i in range(max(end, sound[0] + 5), k):
        run = run + 1 if quiet[i] else 0
        if run >= pause * 100:
            return fade(x[: (i - run + 4) * n].copy(), sr)
    return x


def fade(x: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n <= 1:
        return x
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    x = x.copy()
    if x.ndim == 2:
        ramp = ramp[:, None]
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def quiet_spot(x: np.ndarray, sr: int, at: float, reach: float = 0.4) -> float:
    """The quietest moment near `at` (seconds), the closest one if several are as quiet. To cut
    between two lines without taking a word along."""
    hop = sr // 100
    a, b = max(0, int((at - reach) * sr)), min(len(x), int((at + reach) * sr))
    if b - a < 12 * hop:
        return at
    power = np.convolve(x[a:b] ** 2, np.ones(6 * hop) / (6 * hop), "valid")[::hop]
    when = (a + 3 * hop + np.arange(len(power)) * hop) / sr
    level = np.maximum(10 * np.log10(power + 1e-12), -60.0)
    return float(when[np.argmin(level + 20 * np.abs(when - at))])


def cuts_between(x: np.ndarray, sr: int, spans: list) -> list[float]:
    """Where to cut a recording of several lines, given when each is heard (None: not recognised).
    One cut more than there are lines: the first at the start, the last at the end."""
    total = len(x) / sr
    cuts = [0.0]
    for i in range(1, len(spans)):
        before = next((k for k in range(i - 1, -1, -1) if spans[k]), None)
        after = next((k for k in range(i, len(spans)) if spans[k]), None)
        lo = max(cuts[-1], spans[before][1] if before is not None else 0.0)
        hi = max(lo, spans[after][0] if after is not None else total)
        # Unheard lines share the room between their neighbours, and leave those alone.
        first = -1 if before is None else before
        last = len(spans) if after is None else after
        share = (i - first - 1) / max(1, last - first - 1) if last - first > 1 else 0.5
        at = lo + share * (hi - lo)
        reach = max(0.15, (hi - lo) / 2) if last - first <= 1 else 0.15
        cuts.append(min(total, max(cuts[-1], quiet_spot(x, sr, at, reach))))
    return cuts + [total]


def _spectrum(x: np.ndarray, size: int = 4096) -> np.ndarray:
    x = np.pad(x, (0, size))
    starts = range(0, len(x) - size, size // 2)
    window = np.hanning(size)
    return np.mean([np.abs(np.fft.rfft(x[i:i + size] * window)) ** 2 for i in starts], axis=0)


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:n]


def tone_match(original: np.ndarray, takes: np.ndarray, sr: int, limit_db: float = 7.0,
               size: int = 4096) -> np.ndarray:
    """A filter that gives `takes` the tone colour of `original`: the microphone, the distance. Its
    delay is `size // 2` samples; it leaves the level alone."""
    f = np.fft.rfftfreq(size, 1 / sr)
    centres = np.geomspace(100, 16_000, 24)
    a, b = _spectrum(original, size), _spectrum(takes, size)
    bands = [(f > c / 1.26) & (f < c * 1.26) for c in centres]
    gain = np.array([10 * np.log10((a[z].mean() + 1e-14) / (b[z].mean() + 1e-14)) for z in bands])
    gain -= np.median(gain[(centres > 250) & (centres < 4000)])
    gain = np.convolve(np.pad(np.clip(gain, -limit_db, limit_db), 1, mode="edge"),
                       [0.25, 0.5, 0.25], "valid")
    h = np.fft.irfft(10 ** (np.interp(f, centres, gain) / 20))
    return np.roll(h, size // 2) * np.hanning(size)


def room(sr: int, seconds: float = 0.38, level_db: float = -13.0) -> np.ndarray:
    """The echo of an ordinary room, for left and right. A little of it, `echo_level` says how much,
    makes a dry take sound as if it was said in the scene instead of in a booth."""
    t = np.arange(int(sr * seconds * 1.05)) / sr
    noise = np.random.default_rng(3).standard_normal((len(t), 2))
    ir = noise * (np.exp(-6.9 * t / seconds) * (t > 0.012))[:, None]
    f = np.fft.rfftfreq(len(t), 1 / sr)
    shape = (f > 150) / np.sqrt(1 + (f / 4500) ** 4)
    ir = np.fft.irfft(np.fft.rfft(ir, axis=0) * shape[:, None], n=len(t), axis=0)
    return ir / np.sqrt((ir ** 2).sum(axis=0)) * 10 ** (level_db / 20)


ECHO_LEVELS = (-34.0, -28.0, -25.0, -22.0, -19.0)       # dB; the first is as good as none


def falls(x: np.ndarray, sr: int) -> np.ndarray:
    """How far the sound falls in a tenth of a second, in dB, at every moment that somebody speaks.
    In a dry recording it falls far between two syllables; an echo fills those gaps."""
    hop, reach = sr // 200, 20
    k = len(x) // hop
    if k < reach + 10:
        return np.zeros(0)
    power = np.convolve((x[: k * hop].reshape(k, hop) ** 2).mean(axis=1), np.ones(4) / 4, "same")
    db = 10 * np.log10(power + 1e-9)
    top = np.percentile(db, 95)
    db = np.maximum(db, top - 35)       # below that it is about noise, not about echo
    loud = db[:-reach] > top - 15
    return (db[:-reach] - db[reach:])[loud]


def is_clean(x: np.ndarray, sr: int) -> bool:
    """Whether a line has silence between its words. Noise under a line fills the gaps like an echo
    does, and says nothing about the room."""
    hop = sr // 50
    k = len(x) // hop
    if k < 40:
        return False
    db = 10 * np.log10((x[: k * hop].reshape(k, hop) ** 2).mean(axis=1) + 1e-9)
    return float(np.percentile(db, 95) - np.percentile(db, 8)) > 25


def echo_level(original: np.ndarray, takes: list[np.ndarray]) -> float | None:
    """How much `room` echo (dB) makes takes fall silent like the original does; None: they need no
    more. `original` holds its `falls`, `takes` those of the takes with each of ECHO_LEVELS."""
    if not len(original) or not all(len(t) for t in takes):
        return None
    want = np.percentile(original, 90)
    have = np.minimum.accumulate([np.percentile(t, 90) for t in takes])     # more echo, less fall
    if want >= have[0]:
        return None
    return float(np.interp(-want, -have, ECHO_LEVELS))


def pitch_track(x: np.ndarray, sr: int, frame: float = 0.04, hop: float = 0.01,
                fmin: float = 70.0, fmax: float = 1000.0) -> np.ndarray:
    """Per-frame f0 in Hz (0 where unvoiced), by normalized autocorrelation. Crude but enough to
    tell held sung notes from speech."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n, h = int(sr * frame), int(sr * hop)
    lag_min, lag_max = int(sr / fmax), min(int(sr / fmin), n - 1)
    out = []
    for start in range(0, max(0, len(mono) - n), h):
        f = mono[start:start + n].astype(np.float64)
        f = f - f.mean()
        energy = np.dot(f, f)
        if energy < 1e-6:
            out.append(0.0)
            continue
        ac = np.correlate(f, f, mode="full")[n - 1:]
        ac /= ac[0]
        seg = ac[lag_min:lag_max]
        if seg.size == 0:
            out.append(0.0)
            continue
        lag = int(np.argmax(seg)) + lag_min
        out.append(sr / lag if ac[lag] > 0.5 else 0.0)
    return np.array(out)


def sustained_fraction(f0: np.ndarray, hop: float = 0.01, min_note: float = 0.25,
                       tolerance_semitones: float = 0.7) -> float:
    """Share of voiced time spent in notes held for at least min_note seconds. A note stays near one
    pitch (vibrato included); a spoken vowel that slides slowly does not count."""
    voiced = f0 > 0
    if voiced.sum() < 5:
        return 0.0
    cents = np.where(voiced, 12 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    held = run = 0
    centre = 0.0        # average pitch of the note so far
    for c in cents:
        if run and abs(c - centre) < tolerance_semitones:       # False when c is unvoiced (nan)
            centre += (c - centre) / (run + 1)
            run += 1
            continue
        if run * hop >= min_note:
            held += run
        run, centre = (0, 0.0) if np.isnan(c) else (1, c)
    if run * hop >= min_note:
        held += run
    return held / max(1, int(voiced.sum()))


def looks_sung(voice: np.ndarray, background: np.ndarray, sr: int, text: str = "") -> bool:
    """Heuristic singing detector for one line: held notes over music.

    Speech glides through pitch; singing holds notes. Lines transcribed with music symbols count
    too. A wrong call is cheap to fix in review (set kind to speech or song)."""
    if "♪" in text or "♫" in text:
        return True
    if len(voice) < sr * 1.0:
        return False
    f0 = pitch_track(voice, sr)
    held = sustained_fraction(f0)
    music = rms_db(background) > -40 and rms_db(background) > rms_db(voice) - 18
    # A drawn-out word in a short line holds its pitch too: without music that is speech.
    return (held > 0.6 and (music or len(voice) >= sr * 2.0)) or (held > 0.4 and music)


def noisy_scenes(voices: np.ndarray, sr: int, at_most: float) -> list[tuple[float, float]]:
    """Where a voice track holds more than voices: bangs, crashes, crowds. Speech has a spectrum of
    peaks, noise a flat one. Returns stretches in seconds, together no longer than `at_most`.

    Set by comparing Demucs with AudioShake over one whole film."""
    half, block = sr // 2, 20               # judged per half second, chosen per 10 seconds
    n = -(-len(voices) // half)
    x = np.zeros(n * half, np.float32)
    x[: len(voices)] = voices
    window, score = np.hanning(half).astype(np.float32), np.zeros(n)
    freq = np.fft.rfftfreq(half, 1 / sr)
    band = (freq > 100) & (freq < 7000)
    for i in range(n):
        p = np.abs(np.fft.rfft(x[i * half:(i + 1) * half] * window)) ** 2 / (half * half * 0.1875)
        if 10 * np.log10(p.sum() + 1e-12) > NOISE_FLOOR:
            p = p[band] + 1e-14
            score[i] = 60 + 10 * (np.log10(p).mean() - np.log10(p.mean()))
    blocks = [score[i:i + block].sum() / block for i in range(0, n, block)]
    picked, left = set(), at_most
    for i in sorted(range(len(blocks)), key=lambda i: -blocks[i]):
        length = min((i + 1) * block * half, len(voices)) / sr - i * block * half / sr
        if blocks[i] < NOISY or length > left:
            break
        picked.add(i)
        left -= length
    out: list[tuple[float, float]] = []
    for i in sorted(picked):
        a, b = i * block * half / sr, min((i + 1) * block * half, len(voices)) / sr
        out = [*out[:-1], (out[-1][0], b)] if out and out[-1][1] == a else [*out, (a, b)]
    return out


NOISE_FLOOR = -45.0     # dBFS; quieter than this, nobody misses it
NOISY = 25.0            # out of about 60, the mean over 10 seconds; below it, little is lost


def put_back(sound: np.ndarray, piece: np.ndarray, spans: list[tuple[int, int]],
             fade: int) -> np.ndarray:
    """`sound` with the stretches in `spans` replaced by `piece`, which holds them one after the
    other. Each goes over into the other within `fade` samples, inside the stretch."""
    out, at = sound.copy(), 0
    for a, b in spans:
        b = min(b, len(out))
        new = piece[at:at + b - a]
        at += b - a
        gain = np.ones(len(new), np.float32)
        edge = min(fade, len(new) // 2)
        if edge:
            ramp = np.arange(edge, dtype=np.float32) / edge
            if a > 0:
                gain[:edge] = ramp
            if b < len(out):
                gain[-edge:] = ramp[::-1]
        old = out[a:a + len(new)]
        out[a:a + len(new)] = old + (new - old) * gain[:, None]
    return out
