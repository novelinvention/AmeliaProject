"""Make a voice sound like it comes over a radio: narrow, tinny, over-driven, with static and the odd crackle.

A campaign lists voice-only speakers under `voices:` (a dispatcher, a ship's computer, a voice on the comms); their lines
are spoken through this. Pure numpy, applied to one finished segment of speech, so it works the same for every TTS engine.
The noise is seeded from the audio itself: the same line always sounds the same (the narration cache stays valid).
"""
from __future__ import annotations

import numpy as np


def _bandpass(x: np.ndarray, sr: int, lo: float = 450.0, hi: float = 2800.0) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    gain = np.zeros_like(freqs)
    band = (freqs >= lo) & (freqs <= hi)
    gain[band] = 1.0
    for edge, below in ((lo, True), (hi, False)):          # soft shoulders instead of a hard cut
        w = edge * 0.35
        m = (freqs >= edge - w) & (freqs < edge) if below else (freqs > edge) & (freqs <= edge + w)
        gain[m] = (np.clip((freqs[m] - (edge - w)) / w, 0, 1) if below else np.clip(1 - (freqs[m] - edge) / w, 0, 1))
    return np.fft.irfft(spec * gain, n=len(x))


def radio_voice(samples: np.ndarray, sr: int) -> np.ndarray:
    """`samples`: mono audio, int16 or float. Returned in the same dtype and length."""
    if samples.size < 64:
        return samples
    was_int = np.issubdtype(samples.dtype, np.integer)
    x = samples.astype(np.float64) / (32768.0 if was_int else 1.0)
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak
    rng = np.random.default_rng(int(np.abs(x[:2048]).sum() * 1e6) % (2**32))
    x = _bandpass(x, sr)
    x = np.tanh(3.2 * x) / np.tanh(3.2)                    # over-driven, a little crushed
    x = np.round(x * 24.0) / 24.0                          # coarse steps: the thin, digital edge
    n = len(x)
    hiss = _bandpass(rng.standard_normal(n), sr, 1200.0, 3600.0)
    hiss = hiss / (np.max(np.abs(hiss)) or 1.0)
    env = np.abs(x)
    k = max(1, int(sr * 0.02))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    x = x + hiss * (0.07 + 0.06 * (1.0 - np.clip(env * 3, 0, 1)))   # static, louder in the gaps
    for _ in range(max(1, int(n / sr * 1.5))):             # now and then a short crackle
        at = int(rng.integers(0, max(1, n - 400)))
        ln = int(rng.integers(30, 220))
        x[at:at + ln] += rng.standard_normal(min(ln, n - at)) * 0.3
    x = x / (np.max(np.abs(x)) or 1.0) * 0.8
    x = x * peak
    if was_int:
        return np.clip(x * 32767.0, -32768, 32767).astype(samples.dtype)
    return x.astype(samples.dtype)
