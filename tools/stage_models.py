"""Which model does which job during an import (plain Ollama), and what to suggest.

The importer has always used ONE model for every stage. With the ollama-o-llama router that is still exactly right:
the router's `import` name is a load-balanced group and the person running the import never has to think about models.
With plain Ollama the right model for reading a 90,000-word book is not the right model for deciding whether two NPC
names are duplicates, so the importer lets the person choose per ROLE (about seven) and, if they want, per STAGE.

    --stage-model cast=phi4:14b            a role (every stage in it) ...
    --stage-model story_hook=gemma3:27b    ... or a single stage; a stage beats its role
    --auto-models                          plain Ollama only: take the suggestions below for any role not chosen
    --suggest-models                       print what is installed and what would be suggested, then stop
    config.yaml  ollama: {stage_models: {cast: phi4:14b}}

Resolution order for one stage: --stage-model (stage, then role) > the original run's saved choices (so a resumed
or backfilled campaign keeps the models that wrote it) > config.yaml > --auto-models suggestion > the one `--model`.

With a router detected nothing is chosen automatically and nothing is required: every stage keeps the single model,
unless the person explicitly passes --stage-model / sets config.

This module is pure logic plus an injectable `http` function, so every rule is unit-tested without a server.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

#: The importer asks Ollama for a window of at least 32k tokens on every call (tools/import_adventure.py `_prompt_ctx`:
#: the prompt plus 32,768 of headroom, rounded up). A model whose maximum is smaller than this truncates long prompts.
MIN_CTX = 32_768

# role -> (title, what it covers, how much model it deserves). "heavy" roles read the book or write the text the
# player sees; "light" roles are many short yes/no style classifications.
ROLES: dict[str, dict[str, str]] = {
    "extraction": {"title": "Reading the book", "weight": "heavy",
                   "blurb": "overview, chapter detection, and the chunk-by-chunk extraction of places, people, quests and quotes"},
    "checks": {"title": "Assembly checks", "weight": "light",
               "blurb": "duplicate and fragment detection, protagonist checks, quest and chapter bookkeeping, validation"},
    "cast": {"title": "Cast Guide", "weight": "heavy",
                   "blurb": "who knows whom, since when, what they call each other; each major character's background and voice"},
    "prose": {"title": "Writing the game text", "weight": "heavy",
              "blurb": "room descriptions, secrets and traps, encounter branches, the story hook, chapter recaps, NPC lines"},
    "grounded": {"title": "Book-grounded passes", "weight": "heavy",
                 "blurb": "the book's own dialogue, deaths by chapter, pronunciations, story polish, player orientation"},
    "review": {"title": "Proofread and consistency", "weight": "heavy",
                  "blurb": "the final read-through and the campaign consistency check"},
    "embedding": {"title": "Name matching (embeddings)", "weight": "embedding",
                  "blurb": "the small embedding model that matches an NPC's name against the book"},
}

# stage id -> role. Every id here is used by tools/import_adventure.py (`_stage_model(args, "<id>")`); a test keeps the
# two in step.
STAGES: dict[str, str] = {
    # reading the book
    "overview": "extraction", "chapter_detection": "extraction", "source_classify": "extraction",
    "entity_extraction": "extraction", "chunk_extraction": "extraction", "quote_extraction": "extraction",
    "reclassify_locations": "extraction",
    # assembly checks
    "location_fragmentation": "checks", "protagonist_alias": "checks", "npc_duplicates": "checks",
    "encounter_duplicates": "checks", "protagonist_description": "checks", "character_classes": "checks",
    "protagonist_equipment": "checks", "protagonist_attributes": "checks", "quest_fragmentation": "checks",
    "chapter_titles": "checks", "missing_encounter_stage": "checks", "protagonist_chapter": "checks",
    "validation": "checks", "discovery_gating": "checks",
    # cast
    "cast_guide": "cast", "npc_relationships": "cast",
    # game text
    "location_prose": "prose", "location_secrets_traps": "prose", "encounter_branches": "prose",
    "story_hook": "prose", "chapter_transitions": "prose", "npc_dialogue": "prose",
    # book-grounded
    "book_dialogue": "grounded", "chapter_deaths": "grounded", "pronunciations": "grounded",
    "story_polish": "grounded", "player_orientation": "grounded",
    # final
    "proofread": "review", "consistency_check": "review",
}

TEXT_ROLES = [r for r, v in ROLES.items() if v["weight"] != "embedding"]


def _norm_key(key: str) -> str:
    return re.sub(r"[\s-]+", "_", str(key).strip().lower())


def valid_keys() -> list[str]:
    return list(ROLES) + sorted(STAGES)


def parse_assignments(items: Any) -> tuple[dict[str, str], dict[str, str]]:
    """["role=model", "stage=model", ...] or {"role": "model"} -> (roles, stages). A stage beats its role later.
    Raises ValueError naming the bad item and listing the valid keys."""
    if not items:
        return {}, {}
    if isinstance(items, dict):
        pairs = [f"{k}={v}" for k, v in items.items()]
    else:
        pairs = [str(i) for i in items]
    roles: dict[str, str] = {}
    stages: dict[str, str] = {}
    for raw in pairs:
        if "=" not in raw:
            raise ValueError(f"{raw!r} is not KEY=MODEL (for example cast=phi4:14b)")
        key, _, model = raw.partition("=")
        key, model = _norm_key(key), model.strip()
        if not model:
            raise ValueError(f"{raw!r} names no model")
        if key in ROLES:
            roles[key] = model
        elif key in STAGES:
            stages[key] = model
        else:
            raise ValueError(f"unknown role or stage {key!r}. Roles: {', '.join(ROLES)}. "
                             f"Stages: {', '.join(sorted(STAGES))}")
    return roles, stages


@dataclass
class StageModels:
    """The model for every stage. `default` is the importer's single --model; `roles`/`stages` are explicit choices.
    `sources` remembers where each choice came from ("cli", "saved", "config", "auto") for the printed plan."""
    default: str
    roles: dict[str, str] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)

    def for_stage(self, stage: str) -> str:
        """The model for one stage. An unknown stage id falls back to the default rather than stopping an import
        (a test keeps every id the importer uses in STAGES)."""
        if stage in self.stages:
            return self.stages[stage]
        role = STAGES.get(stage)
        return self.roles.get(role, self.default) if role else self.default

    def embedding(self, fallback: str) -> str:
        return self.roles.get("embedding") or fallback

    def distinct_models(self) -> list[str]:
        """Every text model in use, in role order, once each (the embedding model is separate)."""
        seen: list[str] = []
        for stage, role in STAGES.items():
            m = self.for_stage(stage)
            if m and m not in seen:
                seen.append(m)
        return seen

    def customised(self) -> bool:
        return bool(self.roles or self.stages)

    def to_dict(self) -> dict:
        return {"default": self.default, "roles": dict(self.roles), "stages": dict(self.stages)}

    def merge_missing(self, roles: dict[str, str], stages: dict[str, str], source: str) -> None:
        """Fill in choices not already made (a stage already chosen is never overwritten)."""
        for k, v in roles.items():
            if k not in self.roles:
                self.roles[k] = v
                self.sources[k] = source
        for k, v in stages.items():
            if k not in self.stages:
                self.stages[k] = v
                self.sources[k] = source

    def plan_lines(self) -> list[str]:
        out = []
        for role, info in ROLES.items():
            if role == "embedding":
                if "embedding" in self.roles:
                    out.append(f"  {role:<11} {self.roles[role]}  ({self.sources.get(role, '')})")
                continue
            m = self.roles.get(role, self.default)
            tag = self.sources.get(role) or "the single --model"
            out.append(f"  {role:<11} {m}  ({tag})  - {info['title']}")
        for stage, m in sorted(self.stages.items()):
            out.append(f"  stage {stage}: {m}  ({self.sources.get(stage, '')})")
        return out


def saved_choices(overview: Any) -> tuple[dict[str, str], dict[str, str]]:
    """The choices an earlier run saved in overview.json["stage_models"], tolerant of anything odd."""
    block = overview.get("stage_models") if isinstance(overview, dict) else None
    if not isinstance(block, dict):
        return {}, {}
    roles = {k: str(v) for k, v in (block.get("roles") or {}).items() if k in ROLES and v}
    stages = {k: str(v) for k, v in (block.get("stages") or {}).items() if k in STAGES and v}
    return roles, stages


# ---------------------------------------------------------------- talking to the server (injectable)
HttpFn = Callable[[str, str, "dict | None", float], "tuple[int, Any]"]


def default_http(url: str, method: str = "GET", body: dict | None = None, timeout: float = 5.0) -> tuple[int, Any]:
    """(status, parsed JSON or None). Status 0 means the server could not be reached at all."""
    try:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            try:
                return r.status, json.loads(raw)
            except ValueError:
                return r.status, None
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception:
        return 0, None


def detect_backend(base_url: str, http: HttpFn = default_http, timeout: float = 3.0) -> str:
    """"router" (ollama-o-llama answers /router/status), "ollama" (plain Ollama: /api/tags works) or "unreachable"."""
    base = base_url.rstrip("/")
    status, data = http(f"{base}/router/status", "GET", None, timeout)
    if status == 200 and isinstance(data, dict) and isinstance(data.get("models"), list):
        return "router"
    status, _ = http(f"{base}/api/tags", "GET", None, timeout)
    return "ollama" if status == 200 else "unreachable"


@dataclass
class ModelInfo:
    name: str
    size_bytes: int = 0
    params_b: float | None = None          # billions of parameters
    family: str = ""
    quantization: str = ""
    context_length: int | None = None      # the model's own maximum, tokens
    capabilities: tuple[str, ...] = ()
    embedding: bool = False
    thinking: bool = False

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    def describe(self) -> str:
        bits = [f"{self.params_b:g}B" if self.params_b else "?B", f"{self.size_gb:.1f} GB" if self.size_bytes else "",
                f"ctx {self.context_length // 1024}k" if self.context_length else "ctx ?",
                "embedding" if self.embedding else "", "thinking" if self.thinking else ""]
        return ", ".join(b for b in bits if b)


_THINKING_NAME = re.compile(r"(qwen3(?!-coder|-embedding)|deepseek-r1|gpt-oss|qwq|magistral|think|reason|r1\b)", re.I)


def _params_b(text: Any) -> float | None:
    m = re.fullmatch(r"\s*([\d.]+)\s*([KMBT])\s*", str(text or ""), re.I)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).upper()
    return {"K": n / 1e6, "M": n / 1e3, "B": n, "T": n * 1e3}[unit]


def _context_from_show(data: Any) -> int | None:
    info = data.get("model_info") if isinstance(data, dict) else None
    if isinstance(info, dict):
        for k, v in info.items():
            if k.endswith(".context_length") and isinstance(v, int):
                return v
    return None


def list_installed(base_url: str, http: HttpFn = default_http, details: bool = True) -> list[ModelInfo]:
    """The models the server has, with what we can learn about each. Per-model details (context length,
    capabilities) come from /api/show and are skipped quietly when the server does not answer it (a router)."""
    base = base_url.rstrip("/")
    status, data = http(f"{base}/api/tags", "GET", None, 10.0)
    if status != 200 or not isinstance(data, dict):
        return []
    out: list[ModelInfo] = []
    for m in data.get("models") or []:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        d = m.get("details") or {}
        info = ModelInfo(name=str(name), size_bytes=int(m.get("size") or 0), params_b=_params_b(d.get("parameter_size")),
                         family=str(d.get("family") or ""), quantization=str(d.get("quantization_level") or ""))
        if details:
            s, show = http(f"{base}/api/show", "POST", {"model": info.name}, 8.0)
            if s == 200 and isinstance(show, dict):
                info.context_length = _context_from_show(show)
                caps = show.get("capabilities")
                if isinstance(caps, list):
                    info.capabilities = tuple(str(c) for c in caps)
        low = info.name.lower()
        if info.capabilities:            # newer Ollama says what a model can do: trust that over the name
            info.embedding = "embedding" in info.capabilities and "completion" not in info.capabilities
            info.thinking = "thinking" in info.capabilities
        else:                            # older Ollama or a router: guess from the name and family
            info.embedding = "embed" in low or info.family.lower() in {"bert", "nomic-bert"}
            info.thinking = bool(_THINKING_NAME.search(low))
        out.append(info)
    return out


def _find(name: str, installed: list[ModelInfo]) -> ModelInfo | None:
    want = name.strip().lower()
    for m in installed:
        n = m.name.lower()
        if n == want or n == f"{want}:latest" or (n.endswith(":latest") and n[:-7] == want):
            return m
    return None


# ---------------------------------------------------------------- suggestions and checks
@dataclass
class Suggestion:
    model: str
    reason: str


def _size_key(m: ModelInfo) -> float:
    if m.params_b:
        return m.params_b
    return m.size_bytes / 0.6e9 if m.size_bytes else 0.0        # rough fallback: ~0.6 GB per billion parameters


def suggest(installed: list[ModelInfo]) -> dict[str, Suggestion]:
    """A starting choice for every role from what is installed. Heavy roles get the biggest model that has the context
    window and does not think out loud (a thinking model spends minutes of every call reasoning); the many small
    checks get the smallest model that is still 7B or more. Nothing here knows how much GPU memory you have: a
    suggestion much larger than your GPU runs partly on the CPU, which is far slower, and says so."""
    text = [m for m in installed if not m.embedding]
    out: dict[str, Suggestion] = {}
    emb = [m for m in installed if m.embedding]
    if emb:
        pick = next((m for m in emb if "nomic" in m.name.lower()), emb[0])
        out["embedding"] = Suggestion(pick.name, "an installed embedding model")
    if not text:
        return out

    def ctx_ok(m: ModelInfo) -> bool:
        return m.context_length is None or m.context_length >= MIN_CTX

    ranked = sorted(text, key=lambda m: (ctx_ok(m), not m.thinking, _size_key(m)), reverse=True)
    heavy = ranked[0]
    why = []
    if not ctx_ok(heavy):
        why.append(f"warning: its context window is {heavy.context_length // 1024}k and the importer asks for 32k or more; "
                   "no installed model has enough")
    if heavy.thinking:
        why.append("it thinks before answering, which is slower; no installed model avoids that")
    if heavy.size_bytes > 20e9:
        why.append(f"it is {heavy.size_gb:.0f} GB: if that is more than your GPU holds, part runs on the CPU and is much slower")
    reason_heavy = "the biggest installed model with a 32k+ window" + (" (" + "; ".join(why) + ")" if why else "")
    light_pool = [m for m in text if ctx_ok(m) and not m.thinking and _size_key(m) >= 7]
    light = min(light_pool, key=_size_key) if light_pool else heavy
    for role in TEXT_ROLES:
        if ROLES[role]["weight"] == "light":
            out[role] = Suggestion(light.name, "the smallest installed model of 7B or more: many short yes/no style "
                                               "calls do not need the biggest one" if light is not heavy
                                   else "only one suitable model is installed")
        else:
            out[role] = Suggestion(heavy.name, reason_heavy)
    return out


@dataclass
class Finding:
    level: str          # "error" | "warn" | "note"
    message: str


def check(models: StageModels, installed: list[ModelInfo], embed_default: str = "") -> list[Finding]:
    """Problems with the models chosen, against what the server has. Only meaningful on plain Ollama; a router's
    names are its own business."""
    out: list[Finding] = []
    if not installed:
        return [Finding("warn", "could not list the server's models, so the choices were not checked")]
    names = ", ".join(m.name for m in installed[:12]) + ("..." if len(installed) > 12 else "")
    seen: set[str] = set()
    for role in TEXT_ROLES:
        stage_ms = {models.for_stage(s) for s, r in STAGES.items() if r == role} | {models.roles.get(role, models.default)}
        for name in sorted(x for x in stage_ms if x):
            if name in seen:
                continue
            seen.add(name)
            m = _find(name, installed)
            if m is None:
                out.append(Finding("error", f"model {name!r} is not installed on this server. Installed: {names}. "
                                            f"Install it (ollama pull {name}) or choose another with --stage-model."))
                continue
            if m.embedding:
                out.append(Finding("error", f"{name!r} is an embedding model and cannot write text; choose a chat model for {role!r}."))
            if m.context_length is not None and m.context_length < MIN_CTX:
                out.append(Finding("warn", f"{name!r} supports only {m.context_length // 1024}k tokens of context; the importer "
                                           "asks for 32k or more, so long prompts will be cut short."))
            if m.thinking:
                out.append(Finding("note", f"{name!r} thinks before it answers; every call will be slower."))
            if m.params_b is not None and m.params_b < 7 and ROLES[role]["weight"] == "heavy":
                out.append(Finding("warn", f"{name!r} is under 7B parameters; it is likely to mis-extract for {role!r}."))
    emb = models.roles.get("embedding") or embed_default
    if emb:
        m = _find(emb, installed)
        if m is None:
            out.append(Finding("warn", f"embedding model {emb!r} is not installed (ollama pull {emb}); NPC name matching by "
                                       "embedding will be skipped."))
        elif not m.embedding:
            out.append(Finding("error", f"{emb!r} is not an embedding model."))
    return out


def resolve(default_model: str, cli: Any = None, config: Any = None, saved: Any = None,
            backend: str = "ollama", installed: list[ModelInfo] | None = None,
            auto: bool = False) -> tuple[StageModels, list[str]]:
    """The final assignment and the notes to print. cli/config are ["key=model"] or {key: model}; `saved` is an
    overview.json dict. Auto suggestions apply only on plain Ollama, only to roles still unchosen, only if asked."""
    sm = StageModels(default=default_model)
    notes: list[str] = []
    roles, stages = parse_assignments(cli)
    sm.merge_missing(roles, stages, "cli")
    s_roles, s_stages = saved_choices(saved)
    sm.merge_missing(s_roles, s_stages, "saved")
    c_roles, c_stages = parse_assignments(config)
    sm.merge_missing(c_roles, c_stages, "config")
    if auto:
        if backend == "router":
            notes.append("a router was detected: --auto-models is not needed and was ignored; every stage keeps the single model.")
        elif backend == "ollama" and installed:
            for role, sug in suggest(installed).items():
                if role not in sm.roles:
                    sm.roles[role] = sug.model
                    sm.sources[role] = "auto"
        elif backend == "unreachable":
            notes.append("the server could not be reached, so --auto-models had nothing to suggest.")
    return sm, notes
