"""Installation self-check: what did not install or load, and what to do about it.

Run from the campaign screen ("Check installation", GET /api/admin/system-check) or, when the game will not even start,
from a terminal: `python tools/system_check.py`. Only the standard library is imported at the top of this file, so it can
report a missing package instead of failing on it.

Every result is {group, name, status, detail, fix}; status is "ok", "warn" (the game runs, a feature is missing) or
"fail" (the game, or playing a campaign, will not work).
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN_PYTHON = (3, 10)
TESTED_PYTHON = (3, 12)                  # the newest the game has been run on

# requirements.txt name -> (module to import, what stops working without it, the game cannot run without it)
PACKAGES: dict[str, tuple[str, str, bool]] = {
    "fastapi": ("fastapi", "the web server", True),
    "uvicorn": ("uvicorn", "the web server", True),
    "aiosqlite": ("aiosqlite", "the save database", True),
    "pydantic": ("pydantic", "the game engine", True),
    "httpx": ("httpx", "talking to the model server", True),
    "python-multipart": ("multipart", "file uploads", True),
    "pyyaml": ("yaml", "reading config.yaml and campaigns", True),
    "jinja2": ("jinja2", "the web page", True),
    "chromadb": ("chromadb", "story memory search", False),
    "kokoro-onnx": ("kokoro_onnx", "Read to me (kokoro voice)", False),
    "piper-tts": ("piper", "Read to me (piper voice)", False),
    "unicode_rbnf": ("unicode_rbnf", "Chinese voices", False),
    "pyopenjtalk": ("pyopenjtalk", "the Japanese voice", False),
    "soundfile": ("soundfile", "audio output for Read to me", False),
    "inflect": ("inflect", "the importer", False),
    "spacy": ("spacy", "the importer", False),
    "en_core_web_sm": ("en_core_web_sm", "the importer", False),
    "pdfplumber": ("pdfplumber", "importing PDF books", False),
    "pymupdf": ("pymupdf", "PDF page review", False),
    "pytesseract": ("pytesseract", "the screen text capture tool", False),
    "mss": ("mss", "the screen text capture tool", False),
}


def _item(group: str, name: str, status: str, detail: str = "", fix: str = "") -> dict:
    return {"group": group, "name": name, "status": status, "detail": detail, "fix": fix}


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def requirement_pins(path: Path) -> list[tuple[str, str]]:
    """(name, pinned version or "") for each line of requirements.txt, so a build only checks what it ships."""
    pins = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        match = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(?:==\s*([^\s;]+)|@\s*\S+)?", line)
        if match:
            pins.append((match.group(1).lower(), match.group(2) or ""))
    return pins


def check_app_version(root: Path = ROOT) -> list[dict]:
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        version = ""
    if not version:
        return [_item("Amelia Project", "version", "warn", "the VERSION file is missing or empty", "Restore it from the download.")]
    return [_item("Amelia Project", "version", "ok", version)]


def check_python() -> list[dict]:
    ver = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info < MIN_PYTHON:
        return [_item("Python", "version", "fail", ver, f"Install Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer.")]
    if sys.version_info[:2] > TESTED_PYTHON:
        return [_item("Python", "version", "warn", f"{ver} is newer than tested ({TESTED_PYTHON[0]}.{TESTED_PYTHON[1]})",
                      f"If packages fail to install or load, use Python {TESTED_PYTHON[0]}.{TESTED_PYTHON[1]}.")]
    return [_item("Python", "version", "ok", f"{ver} ({sys.executable})")]


def _installed(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def check_packages(root: Path = ROOT) -> list[dict]:
    req = root / "requirements.txt"
    if not req.exists():
        return [_item("Packages", "requirements.txt", "fail", "missing", "Restore it from the download.")]
    out = []
    pins = requirement_pins(req)
    extra = root / "requirements-importer.txt"                  # optional add-on: only checked once any of it is there
    if extra.is_file():
        add_on = [(n, v) for n, v in requirement_pins(extra) if n in PACKAGES]
        if any(_installed(n) for n, _ in add_on):
            pins += add_on
    for name, pin in pins:
        if name not in PACKAGES:
            continue                                        # test-only and other tools
        module, used_for, needed = PACKAGES[name]
        bad = "fail" if needed else "warn"
        try:
            importlib.import_module(module)                  # importing, not just listing: catches broken native files
        except Exception as exc:
            out.append(_item("Packages", name, bad, f"does not load ({used_for}). {_short(exc)}",
                             "Run the installer again, or: pip install -r requirements.txt"))
            continue
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            have = ""
        if pin and have and have != pin:
            age = "newer" if _numbers(have) > _numbers(pin) else "older"
            out.append(_item("Packages", name, "warn", f"version {have} is {age} than the tested {pin}",
                             f'pip install "{name}=={pin}"'))
        else:
            out.append(_item("Packages", name, "ok", have))
    return out


def _numbers(version: str) -> tuple[int, ...]:
    """The leading numbers of a version, for comparing: "2.5.0rc1" -> (2, 5, 0)."""
    out = []
    for part in version.split("+")[0].split("."):
        match = re.match(r"\d+", part)
        if not match:
            break
        out.append(int(match.group()))
    return tuple(out)


def check_newer_versions(root: Path = ROOT) -> list[dict]:
    """Packages that came in with the pinned ones have no pin, so an installer may fetch a later major version that
    breaks things. tested_versions.txt records what worked."""
    record = root / "tested_versions.txt"
    if not record.is_file():
        return [_item("Versions", "tested_versions.txt", "warn", "missing; newer versions cannot be detected",
                      "Restore it from the download.")]
    out, count = [], 0
    for name, tested in requirement_pins(record):
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue                                        # not needed on this system
        count += 1
        now, then = _numbers(have), _numbers(tested)
        depth = 2 if then[:1] == (0,) else 1                # before 1.0 a minor step can break as a major one does
        if now[:depth] > then[:depth]:
            out.append(_item("Versions", name, "warn", f"version {have} is newer than the tested {tested}",
                             f'If something fails to load: pip install "{name}=={tested}"'))
    return out or [_item("Versions", "other packages", "ok", f"{count} no newer than tested")]


def check_conflicts() -> list[dict]:
    """pip's own check: a package installed at a version another one says it cannot use (too new or too old)."""
    try:
        done = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=90)
    except Exception as exc:
        return [_item("Versions", "conflicts", "warn", "not checked. " + _short(exc))]
    if done.returncode == 0:
        return [_item("Versions", "conflicts", "ok", "none")]
    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    if not lines:
        return [_item("Versions", "conflicts", "warn", "not checked: pip is not available")]
    return [_item("Versions", "conflict", "warn", line, "pip install -r requirements.txt") for line in lines[:15]]


def check_modules(root: Path = ROOT) -> list[dict]:
    """Load every module of the engine: finds missing, damaged or half-copied files."""
    bad, count = [], 0
    for path in sorted((root / "app").rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        name = ".".join(parts)
        count += 1
        try:
            importlib.import_module(name)
        except Exception as exc:
            bad.append(_item("Game modules", name, "fail", _short(exc),
                             "Fix the packages listed above first; if they are fine, reinstall the game files."))
    if not count:
        return [_item("Game modules", "app folder", "fail", "no modules found", "Reinstall the game files.")]
    return bad or [_item("Game modules", "all modules", "ok", f"{count} loaded")]


def check_files(root: Path = ROOT) -> list[dict]:
    out = []
    wanted = {"templates/index.html", "static/js/app.js"}
    index = root / "templates" / "index.html"
    if index.exists():
        wanted |= {p.lstrip("/") for p in re.findall(r'(?:src|href)="(/static/[^"?]+)', index.read_text(encoding="utf-8"))}
    for source in (root / "app").rglob("*.py"):
        for name in re.findall(r'load_prompt\(\s*"([^"]+\.txt)"', source.read_text(encoding="utf-8", errors="replace")):
            wanted.add(f"prompts/{name}")
    missing = sorted(p for p in wanted if not (root / p).is_file() or not (root / p).stat().st_size)
    out += [_item("Files", p, "fail", "missing or empty", "Reinstall the game files.") for p in missing]
    if not missing:
        out.append(_item("Files", "web page and prompts", "ok", f"{len(wanted)} files present"))
    if not (root / "config.yaml").is_file():
        out.append(_item("Files", "config.yaml", "warn", "missing; built-in defaults are used",
                         "Restore config.yaml from the download."))
    return out


def check_campaigns(campaigns: Path) -> list[dict]:
    files = sorted(campaigns.glob("*/campaign.yaml")) if campaigns.is_dir() else []
    if not files:
        return [_item("Campaigns", str(campaigns.name), "warn", "no campaigns found",
                      "Copy a campaign folder into campaigns/, or import one.")]
    try:
        import yaml
    except Exception:
        return [_item("Campaigns", "campaign files", "warn", "not checked: pyyaml does not load")]
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    out = []
    for path in files:
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
            if not isinstance(data, dict) or not data.get("locations"):
                raise ValueError("no locations in the file")
        except Exception as exc:
            out.append(_item("Campaigns", path.parent.name, "warn", "cannot be read. " + " ".join(_short(exc).split()),
                             "Restore that campaign's campaign.yaml."))
    out.append(_item("Campaigns", "campaign files", "ok", f"{len(files) - len(out)} of {len(files)} readable"))
    return out


def check_storage(database: Path) -> list[dict]:
    out = []
    folder = database.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        out.append(_item("Storage", "data folder", "ok", "writable"))
    except Exception as exc:
        return [_item("Storage", "data folder", "fail", _short(exc), "Make the data folder writable.")]
    if database.exists():
        try:
            con = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True, timeout=10)
            result = con.execute("PRAGMA quick_check").fetchone()[0]
            con.close()
            if result != "ok":
                raise ValueError(result)
            out.append(_item("Storage", "save database", "ok", "readable"))
        except Exception as exc:
            out.append(_item("Storage", "save database", "fail", _short(exc),
                             "Restore a backup of the database, or move it aside to start fresh."))
    else:
        out.append(_item("Storage", "save database", "ok", "will be created on first start"))
    free = shutil.disk_usage(folder).free / 1e9
    out.append(_item("Storage", "free disk space", "ok" if free > 2 else "warn", f"{free:.0f} GB",
                     "" if free > 2 else "Free some space; saves and voice files need it."))
    return out


def check_model_server(base_url: str, model: str) -> list[dict]:
    fix = "Start Ollama (https://ollama.com/download) and check ollama.base_url in config.yaml."
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=8) as reply:
            names = [m.get("name", "") for m in json.load(reply).get("models", [])]
    except Exception as exc:
        return [_item("Narrator model", "model server", "fail", f"no answer at {base_url}. {_short(exc)}", fix)]
    out = [_item("Narrator model", "model server", "ok", base_url)]
    if model in names or f"{model}:latest" in names:
        out.append(_item("Narrator model", model, "ok", "installed"))
    else:
        out.append(_item("Narrator model", model, "fail", "not installed on the model server", f"ollama pull {model}"))
    return out


def check_memory_model(provider: str, embed_dir: str) -> list[dict]:
    if provider != "builtin":
        return []
    try:
        from app.memory.builtin_embedder import missing_files, resolve_dir
        missing = missing_files(resolve_dir(embed_dir))
    except Exception as exc:
        return [_item("Story memory", "embedding model", "warn", "not checked. " + _short(exc))]
    if missing:
        return [_item("Story memory", "embedding model", "warn", "missing: " + ", ".join(missing),
                      "Start the game once with an internet connection so it can download.")]
    return [_item("Story memory", "embedding model", "ok", "files present")]


def check_voice(tts_status: dict | None) -> list[dict]:
    """`tts_status` is the running engine's status(); only the game itself can give it."""
    if tts_status is None or not tts_status.get("enabled"):
        return []
    if tts_status.get("available"):
        return [_item("Read to me", "voices", "ok", f"{tts_status.get('voice_count', 0)} voices")]
    return [_item("Read to me", "voices", "warn", str(tts_status.get("error") or "voice files not found"),
                  "Download the voice files (see the tts section of config.yaml).")]


def run_checks(root: Path = ROOT, tts_status: dict | None = None) -> dict:
    """Every check. One that itself fails is reported, never raised."""
    settings = {"url": "http://localhost:11434", "model": "gemma4:e2b", "db": "data/dnd.db", "campaigns": "campaigns",
                "provider": "builtin", "embed_dir": ""}
    results: list[dict] = []

    def add(check, *args):
        try:
            results.extend(check(*args))
        except Exception as exc:
            results.append(_item("Self-check", check.__name__, "warn", _short(exc)))

    add(check_app_version, root)
    add(check_python)
    add(check_packages, root)
    add(check_newer_versions, root)
    add(check_conflicts)
    try:
        from app.config import get_config
        cfg = get_config()
        settings.update(url=cfg.ollama.base_url, model=cfg.ollama.model, db=cfg.database_path,
                        campaigns=cfg.campaigns_path, provider=cfg.embed_provider, embed_dir=cfg.embed_dir)
    except Exception as exc:
        results.append(_item("Files", "config.yaml", "fail", "could not be read. " + _short(exc),
                             "Fix or restore config.yaml."))
    add(check_modules, root)
    add(check_files, root)
    add(check_campaigns, root / str(settings["campaigns"]))
    add(check_storage, root / str(settings["db"]))
    add(check_model_server, str(settings["url"]), str(settings["model"]))
    add(check_memory_model, str(settings["provider"]), str(settings["embed_dir"] or ""))
    add(check_voice, tts_status)
    counts = {s: sum(r["status"] == s for r in results) for s in ("ok", "warn", "fail")}
    return {"results": results, "counts": counts}


def format_report(report: dict) -> str:
    marks = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
    lines, group = [], None
    for r in report["results"]:
        if r["group"] != group:
            group = r["group"]
            lines.append(f"\n{group}")
        lines.append(f"  {marks[r['status']]}  {r['name']}  {r['detail']}".rstrip())
        if r["status"] != "ok" and r["fix"]:
            lines.append(f"        -> {r['fix']}")
    c = report["counts"]
    lines.append(f"\n{c['fail']} problem(s), {c['warn']} warning(s), {c['ok']} passed")
    return "\n".join(lines)
