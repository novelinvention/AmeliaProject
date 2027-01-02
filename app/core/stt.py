"""Speech to text for the action line, on this computer (faster-whisper, CPU only).

The narrator model has the graphics card to itself, so this never uses it. Nothing is downloaded here: the model is
fetched once by `tools/fetch_speech_model.py`. Without the library or the model, `available` is False and the page
does not show the microphone.
"""
from __future__ import annotations

import importlib.util
import io
import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


def model_dir(root: str, model: str) -> Path:
    return Path(root) / model


class SpeechToText:
    def __init__(self, cfg):
        self.enabled = bool(cfg.enabled)
        self.dir = model_dir(cfg.models_dir, cfg.model)
        self._threads = int(cfg.threads)
        self._model = None
        self._lock = threading.Lock()  # one recording at a time, so several players cannot take every core

    @property
    def available(self) -> bool:
        return (self.enabled and (self.dir / "model.bin").is_file()
                and importlib.util.find_spec("faster_whisper") is not None)

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(str(self.dir), device="cpu", compute_type="int8",
                                       cpu_threads=self._threads, local_files_only=True)
        return self._model

    def transcribe(self, audio: bytes, language: str = "en", names: list[str] | None = None) -> str:
        """The words said in `audio` (any format a browser records). `names` helps it spell made-up names.
        Blocking: call from a worker thread."""
        with self._lock:
            segments, _ = self._load().transcribe(
                io.BytesIO(audio),
                language=(language or "en").strip().lower()[:2],
                hotwords=", ".join(names) if names else None,
                vad_filter=True,  # silence otherwise comes back as invented words
                condition_on_previous_text=False,
                beam_size=5,
            )
            return " ".join(s.text.strip() for s in segments).strip()
