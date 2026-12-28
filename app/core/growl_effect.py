"""Guttural sounds in place of speech, for a character who has no proper voice (a wolfman, a lizardman).

A speaker gets this when their name is a beast-man's (app/core/voice_cast.is_beast) or a campaign says so:

    voices:
      - {name: "The Thing in the Cellar", effect: growl}   # growls, whatever the name
      - {name: "Old Wolfman", effect: none}                # this one can talk

The sound is synthesised (no recordings to license) and seeded from the line, so a line always sounds the same and the
narration cache stays valid. The words stay on screen; only what is heard changes.
"""
from __future__ import annotations

import hashlib

import numpy as np


def growl(line: str, sr: int, dtype=np.int16) -> np.ndarray:
    """One or more growls, roughly as long as `line` would take to grumble out, as mono audio of `dtype`."""
    rng = np.random.default_rng(int(hashlib.sha1(line.encode()).hexdigest()[:8], 16))
    parts = []
    for i in range(min(3, 1 + len(line.split()) // 6)):
        n = int(sr * rng.uniform(0.55, 0.95))
        t = np.arange(n) / sr
        # a low, unsteady throat note that falls away, rattled 20-30 times a second, with breath noise
        pitch = rng.uniform(62, 95) * (1.0 - 0.25 * t / t[-1]) * (1.0 + 0.06 * np.sin(2 * np.pi * rng.uniform(5, 9) * t))
        phase = np.cumsum(pitch) / sr
        throat = sum(np.sin(2 * np.pi * k * phase) / k for k in range(1, 14))
        rattle = 0.45 + 0.55 * np.abs(np.sin(np.pi * rng.uniform(20, 30) * t + rng.uniform(0, 0.6) * np.sin(31 * t)))
        breath = np.convolve(rng.standard_normal(n), np.ones(24) / 24, mode="same")
        swell = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (t[-1] - t) / 0.25)
        x = np.tanh(1.6 * (throat * rattle + 2.5 * breath * rattle)) * swell
        parts.append(x / (np.max(np.abs(x)) or 1.0) * 0.6)
        if i:
            parts.insert(-1, np.zeros(int(sr * 0.12)))
    x = np.concatenate(parts)
    if np.issubdtype(np.dtype(dtype), np.integer):
        return (x * 32767).astype(dtype)
    return x.astype(dtype)
