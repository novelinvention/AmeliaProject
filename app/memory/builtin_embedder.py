"""Built-in CPU text embedder: no Ollama, no llama.cpp, no separate service.

Runs nomic-embed-text-v1.5 (Apache-2.0, 768 numbers per text) in-process with
onnxruntime on the CPU, only while the application (or the importer) runs.

The model lives in the application folder (``data/embedder/nomic-embed-text-v1.5``).
It is ~523 MB, too big for GitHub (100 MB per file), so it is NOT committed:
:func:`ensure_files` checks that it is there and downloads it, from a pinned
revision with a size and SHA-256 check, when it is not.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

REPO = "nomic-ai/nomic-embed-text-v1.5"
REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
_BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"

# local name -> (remote path, size in bytes, sha256 or None)
FILES: dict[str, tuple[str, int, str | None]] = {
    "config.json": ("config.json", 2538, None),
    "special_tokens_map.json": ("special_tokens_map.json", 695, None),
    "tokenizer.json": ("tokenizer.json", 711396, None),
    "tokenizer_config.json": ("tokenizer_config.json", 1191, None),
    "model.onnx": ("onnx/model.onnx", 547310275,
                   "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965"),
}

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "embedder" / "nomic-embed-text-v1.5"
MAX_TOKENS = 2048
DIMENSIONS = 768


def resolve_dir(path: str | os.PathLike | None) -> Path:
    """A relative path is relative to the application folder."""
    if not path:
        return DEFAULT_DIR
    p = Path(path)
    return p if p.is_absolute() else Path(__file__).resolve().parents[2] / p


def missing_files(directory: Path) -> list[str]:
    out = []
    for name, (_, size, _sha) in FILES.items():
        f = directory / name
        if not f.is_file() or f.stat().st_size != size:
            out.append(name)
    return out


def is_present(directory: Path) -> bool:
    return not missing_files(directory)


def _download(name: str, directory: Path, progress: Callable[[str], None] | None, client=None) -> None:
    import httpx
    remote, size, sha = FILES[name]
    dest = directory / name
    tmp = directory / (name + ".part")
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0))
    try:
        h = hashlib.sha256()
        got = 0
        last = -1
        with client.stream("GET", _BASE + remote) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    pct = got * 100 // size
                    if progress and size > 1_000_000 and pct // 10 != last // 10:
                        last = pct
                        progress(f"Downloading the embedding model: {name} {min(pct, 100)}%")
        if got != size:
            raise OSError(f"{name}: expected {size} bytes, got {got}")
        if sha and h.hexdigest() != sha:
            raise OSError(f"{name}: SHA-256 mismatch")
        os.replace(tmp, dest)
    finally:
        if own:
            client.close()
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


_dl_lock = threading.Lock()


def ensure_files(directory: Path, allow_download: bool = True,
                 progress: Callable[[str], None] | None = None, client=None) -> bool:
    """True when every model file is present (downloading any that are missing
    if allowed). Never raises: returns False and logs on failure."""
    directory = Path(directory)
    with _dl_lock:
        todo = missing_files(directory)
        if not todo:
            return True
        if not allow_download:
            logger.warning("Embedding model files missing in %s: %s (download is off)", directory, todo)
            return False
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for name in todo:
                logger.info("Embedding model: downloading %s into %s", name, directory)
                _download(name, directory, progress, client)
            return True
        except Exception as exc:
            logger.warning("Could not download the embedding model into %s: %s", directory, exc)
            return False


class BuiltinEmbedder:
    """Lazy-loading, thread-safe CPU embedder (mean pooling, L2 normalised)."""

    def __init__(self, directory: Path, threads: int = 0) -> None:
        self.directory = Path(directory)
        self.threads = threads
        self._sess = None
        self._tok = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
            tok.enable_truncation(max_length=MAX_TOKENS)
            tok.enable_padding()
            so = ort.SessionOptions()
            if self.threads > 0:
                so.intra_op_num_threads = self.threads
            self._sess = ort.InferenceSession(
                str(self.directory / "model.onnx"), sess_options=so,
                providers=["CPUExecutionProvider"])
            self._tok = tok

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        self._load()
        out: list[list[float]] = []
        for i in range(0, len(texts), 8):
            enc = self._tok.encode_batch([t or " " for t in texts[i:i + 8]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            names = {x.name for x in self._sess.get_inputs()}
            if "token_type_ids" in names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._sess.run(None, {k: v for k, v in feeds.items() if k in names})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            out.extend(pooled.astype(np.float32).tolist())
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


_instances: dict[str, BuiltinEmbedder] = {}


def get_embedder(directory: str | os.PathLike | None = None, threads: int = 0,
                 allow_download: bool = True,
                 progress: Callable[[str], None] | None = None) -> BuiltinEmbedder | None:
    """The shared embedder for a folder, or None when its files are missing
    and cannot be downloaded."""
    d = resolve_dir(directory)
    key = str(d)
    inst = _instances.get(key)
    if inst is not None:
        return inst
    if not ensure_files(d, allow_download, progress):
        return None
    inst = _instances.setdefault(key, BuiltinEmbedder(d, threads))
    return inst


class ChromaBuiltinEF:
    """ChromaDB embedding function backed by the built-in embedder."""

    def __init__(self, embedder: BuiltinEmbedder) -> None:
        self._e = embedder

    def __call__(self, input):  # noqa: A002 (Chroma's signature)
        return self._e.embed(list(input))

    @staticmethod
    def name() -> str:
        return "builtin-nomic-embed-text-v1.5"
