"""Tools for reviewing and editing a campaign TEMPLATE (campaigns/<name>/campaign.yaml).

Pure, synchronous operations on the parsed YAML dict -- no LLM, no HTTP --
so the review agent (app/api/template_review.py) and its tests share one
tested implementation. A real campaign.yaml is far too big to show a
model whole (the Fellowship import is ~900 KB), so the model works through
small READ tools (overview / list / get / search / references) and
proposes WRITE tools (set_field / append_item / remove_item / create /
delete / rename_location / set_connection).

Safety rules enforced here, not in the prompt:
  * entity refs must resolve to exactly one entity (never guess);
  * path edits stay inside the named entity (no `..`, no schema_version);
  * deleting/renaming never leaves a dangling reference silently --
    rename rewrites references, delete is refused while something still
    depends on the entity (starting location, protagonist alias, ...);
  * `integrity_problems` is a dependency-free checker the endpoint runs
    before and after every apply, and refuses to apply edits that add new
    problems.
"""
from __future__ import annotations

import copy
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

KINDS = ("campaign", "location", "npc", "quest", "lore", "chapter")
# kind -> (top-level list key, identifying field)
_LISTS = {
    "location": ("locations", "id"),
    "npc": ("npcs", "name"),
    "quest": ("quests", "name"),
}
SCALAR_CAMPAIGN_FIELDS = {
    "name", "description", "setting", "tone", "author", "genre",
    "starting_location", "protagonist_name", "story_hook",
}
# Never editable through these tools, at any path depth.
PROTECTED_KEYS = {"schema_version", "_chunk_idx"}

MAX_LIST = 60
MAX_TEXT = 1200  # per-field truncation in read results


class EditError(ValueError):
    """A tool call that cannot be applied; message is shown to the model."""


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------
def load_doc(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise EditError("campaign.yaml is not a mapping")
    return data


def dump_text(doc: dict) -> str:
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=100)


def save_doc(path: Path, doc: dict) -> Path:
    """Write doc to path atomically, keeping the previous file as
    campaign.yaml.bak (one generation, same convention as the raw editor).
    NOTE: yaml round-tripping drops comments; importer output has none."""
    path = Path(path)
    text = dump_text(doc)
    yaml.safe_load(text)  # must re-parse
    bak = path.with_suffix(".yaml.bak")
    if path.exists():
        bak.write_bytes(path.read_bytes())
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return bak


# ---------------------------------------------------------------------------
# Resolving references
# ---------------------------------------------------------------------------
def _norm(s: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s or "")).strip().lower()


def _entities(doc: dict, kind: str) -> list:
    if kind == "lore":
        return doc.get("world_lore") or []
    if kind == "chapter":
        return doc.get("chapters") or []
    key, _ = _LISTS[kind]
    return doc.get(key) or []


def resolve(doc: dict, kind: str, ref: Any) -> Any:
    """Return the live entity object (a dict inside doc) for ref."""
    if kind not in KINDS:
        raise EditError(f"unknown kind '{kind}' (use one of {', '.join(KINDS)})")
    if kind == "campaign":
        return doc
    items = _entities(doc, kind)
    if kind in ("lore", "chapter"):
        try:
            idx = int(str(ref).strip())
        except ValueError:
            # lore entries carry a 'key'; chapters are plain strings or dicts
            hits = [i for i, e in enumerate(items)
                    if _norm(e.get("key") if isinstance(e, dict) else e) == _norm(ref)]
            if len(hits) != 1:
                raise EditError(f"{kind} '{ref}' matched {len(hits)} entries; use its index")
            idx = hits[0]
        if not 0 <= idx < len(items):
            raise EditError(f"{kind} index {idx} out of range (0..{len(items) - 1})")
        return items[idx]
    _, idf = _LISTS[kind]
    want = _norm(ref)
    exact = [e for e in items if isinstance(e, dict) and _norm(e.get(idf)) == want]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise EditError(f"{kind} '{ref}' is ambiguous ({len(exact)} share that {idf})")
    if kind == "location":  # also accept the display name
        byname = [e for e in items if _norm(e.get("name")) == want]
        if len(byname) == 1:
            return byname[0]
        if len(byname) > 1:
            ids = ", ".join(str(e.get("id")) for e in byname)
            raise EditError(f"location name '{ref}' is ambiguous; use an id: {ids}")
    partial = [e for e in items if isinstance(e, dict) and want and want in _norm(e.get(idf))]
    hint = ", ".join(str(e.get(idf)) for e in partial[:5])
    raise EditError(
        f"no {kind} '{ref}'" + (f"; did you mean: {hint}?" if partial else "")
    )


def _ident(kind: str, entity: Any) -> str:
    if kind == "campaign":
        return str(entity.get("name"))
    if kind in ("lore", "chapter"):
        return str(entity.get("key") if isinstance(entity, dict) else entity)[:60]
    return str(entity.get(_LISTS[kind][1]))


# ---------------------------------------------------------------------------
# READ tools
# ---------------------------------------------------------------------------
def _clip(v: Any, n: int = MAX_TEXT) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + f"... [{len(v) - n} more chars]"
    if isinstance(v, dict):
        return {k: _clip(x, n) for k, x in v.items()}
    if isinstance(v, list):
        out = [_clip(x, n) for x in v[:25]]
        if len(v) > 25:
            out.append(f"... [{len(v) - 25} more items]")
        return out
    return v


def overview(doc: dict) -> dict:
    return {
        "name": doc.get("name"),
        "setting": doc.get("setting"),
        "tone": doc.get("tone"),
        "starting_location": doc.get("starting_location"),
        "protagonist_name": doc.get("protagonist_name"),
        "counts": {k: len(doc.get(k) or []) for k in
                   ("locations", "npcs", "quests", "world_lore", "chapters",
                    "timeline", "reactions")},
        "top_level_keys": list(doc.keys()),
        "description": _clip(doc.get("description"), 400),
    }


def list_entities(doc: dict, kind: str, query: str = "", offset: int = 0,
                  limit: int = 40) -> dict:
    if kind == "campaign":
        raise EditError("use get_entity kind=campaign for the campaign header")
    items = _entities(doc, kind)
    rows = []
    for i, e in enumerate(items):
        if kind == "location":
            row = {"id": e.get("id"), "name": e.get("name"), "type": e.get("type"),
                   "chapter": e.get("chapter"),
                   "exits": sorted((e.get("connections") or {}).keys())}
        elif kind == "npc":
            row = {"name": e.get("name"), "role": e.get("role"),
                   "location": e.get("location"),
                   "present_from_chapter": e.get("present_from_chapter")}
        elif kind == "quest":
            row = {"name": e.get("name"), "stages": len(e.get("stages") or [])}
        else:
            text = e.get("value") if isinstance(e, dict) else e
            row = {"index": i, "key": e.get("key") if isinstance(e, dict) else None,
                   "text": _clip(text, 120)}
        if query and _norm(query) not in _norm(str(row)):
            continue
        rows.append(row)
    limit = max(1, min(int(limit or 40), MAX_LIST))
    offset = max(0, int(offset or 0))
    return {"kind": kind, "total_matching": len(rows), "offset": offset,
            "items": rows[offset:offset + limit]}


def get_entity(doc: dict, kind: str, ref: Any = "") -> dict:
    e = resolve(doc, kind, ref)
    if kind == "campaign":
        e = {k: v for k, v in doc.items()
             if k not in ("locations", "npcs", "quests", "world_lore", "reactions",
                          "timeline", "bestiary", "chapter_starting_locations")}
    return _clip(copy.deepcopy(e))


def search(doc: dict, text: str, limit: int = 25) -> dict:
    """Case-insensitive substring search across every string in the doc;
    returns a locator for each hit so the model can then get_entity it."""
    needle = _norm(text)
    if len(needle) < 2:
        raise EditError("search text too short")
    hits: list[dict] = []

    def walk(node: Any, trail: list[str], owner: str) -> None:
        if len(hits) >= limit:
            return
        if isinstance(node, str):
            n = _norm(node)
            if needle in n:
                at = n.find(needle)
                snippet = node[max(0, at - 40): at + len(needle) + 60]
                hits.append({"in": owner, "path": ".".join(trail),
                             "snippet": snippet.replace("\n", " ")})
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, trail + [str(k)], owner)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, trail + [str(i)], owner)

    for kind in ("location", "npc", "quest", "lore"):
        for i, e in enumerate(_entities(doc, kind)):
            owner = f"{kind}:{_ident(kind, e) if kind != 'lore' else i}"
            walk(e, [], owner)
    for k, v in doc.items():
        if k not in ("locations", "npcs", "quests", "world_lore"):
            walk(v, [k], "campaign")
    return {"query": text, "hits": hits, "truncated": len(hits) >= limit}


def find_references(doc: dict, kind: str, ref: Any) -> dict:
    """Everything that points at a location id / NPC name / quest name."""
    e = resolve(doc, kind, ref)
    refs: list[str] = []
    if kind == "location":
        lid = e.get("id")
        if doc.get("starting_location") == lid:
            refs.append("campaign.starting_location")
        for loc in doc.get("locations") or []:
            for d, tgt in (loc.get("connections") or {}).items():
                if tgt == lid:
                    refs.append(f"location:{loc.get('id')} exit '{d}'")
        for n in doc.get("npcs") or []:
            if n.get("location") == lid:
                refs.append(f"npc:{n.get('name')}.location")
            if lid in (n.get("scene_locations") or []):
                refs.append(f"npc:{n.get('name')}.scene_locations")
        for ch, tgt in (doc.get("chapter_starting_locations") or {}).items():
            if tgt == lid:
                refs.append(f"chapter_starting_locations['{ch}']")
        for q in doc.get("quests") or []:
            for i, s in enumerate(q.get("stages") or []):
                if (s.get("advance_when") or {}).get("location") == lid:
                    refs.append(f"quest:{q.get('name')} stage {i} advance_when.location")
    elif kind == "npc":
        nm = _norm(e.get("name"))
        if _norm(doc.get("protagonist_name")) == nm:
            refs.append("campaign.protagonist_name")
        for q in doc.get("quests") or []:
            for i, s in enumerate(q.get("stages") or []):
                if _norm((s.get("advance_when") or {}).get("talked_to")) == nm:
                    refs.append(f"quest:{q.get('name')} stage {i} advance_when.talked_to")
        for loc in doc.get("locations") or []:
            for enc in loc.get("encounters") or []:
                if _norm(enc.get("npc_participant")) == nm:
                    refs.append(f"location:{loc.get('id')} encounter {enc.get('id')}")
    elif kind == "quest":
        qn = _norm(e.get("name"))
        for r in doc.get("reactions") or []:
            for t in r.get("then") or []:
                if _norm(t.get("quest")) == qn:
                    refs.append(f"reaction:{r.get('id')}")
    return {"kind": kind, "ref": _ident(kind, e), "referenced_by": refs}


# ---------------------------------------------------------------------------
# WRITE tools (mutate the doc they are given; callers pass a copy)
# ---------------------------------------------------------------------------
def _path_parts(path: str) -> list[str]:
    parts = [p for p in re.split(r"[./]", str(path or "").strip()) if p != ""]
    if not parts:
        raise EditError("empty path")
    for p in parts:
        if p in PROTECTED_KEYS or p == "..":
            raise EditError(f"path segment '{p}' is not editable")
    return parts


def _walk_to_parent(entity: Any, parts: list[str], create: bool) -> tuple[Any, str]:
    node = entity
    for p in parts[:-1]:
        if isinstance(node, list):
            node = node[_idx(node, p)]
        elif isinstance(node, dict):
            if p not in node:
                if not create:
                    raise EditError(f"no field '{p}' on the way to '{'.'.join(parts)}'")
                node[p] = {}
            node = node[p]
        else:
            raise EditError(f"cannot descend into '{p}'")
    return node, parts[-1]


def _idx(lst: list, p: str) -> int:
    try:
        i = int(p)
    except ValueError:
        raise EditError(f"'{p}' must be a list index") from None
    if not 0 <= i < len(lst):
        raise EditError(f"index {i} out of range (0..{len(lst) - 1})")
    return i


def _check_scalar_top(kind: str, parts: list[str]) -> None:
    if kind == "campaign" and parts[0] not in SCALAR_CAMPAIGN_FIELDS:
        raise EditError(
            f"campaign field '{parts[0]}' is not editable here; allowed: "
            f"{', '.join(sorted(SCALAR_CAMPAIGN_FIELDS))}. Edit locations/npcs/"
            "quests with their own kinds.")


def set_field(doc: dict, kind: str, ref: Any, path: str, value: Any) -> str:
    e = resolve(doc, kind, ref)
    parts = _path_parts(path)
    _check_scalar_top(kind, parts)
    if isinstance(e, str):  # a bare-string lore/chapter entry
        raise EditError("this entry is a plain string; use kind=lore with path 'value' "
                        "only on keyed entries, or remove_item + append_item on the list")
    if kind == "location" and parts == ["id"]:
        raise EditError("use rename_location to change a location id (it fixes references)")
    if kind == "npc" and parts == ["name"]:
        new = str(value).strip()
        if not new:
            raise EditError("npc name cannot be empty")
        if any(n is not e and _norm(n.get("name")) == _norm(new) for n in doc.get("npcs") or []):
            raise EditError(f"another NPC is already named '{new}'")
    if kind == "npc" and parts == ["location"]:
        _require_location(doc, value)
    if kind == "campaign" and parts == ["starting_location"]:
        _require_location(doc, value)
    parent, last = _walk_to_parent(e, parts, create=True)
    old = parent[_idx(parent, last)] if isinstance(parent, list) else parent.get(last)
    if isinstance(parent, list):
        parent[_idx(parent, last)] = value
    else:
        parent[last] = value
    return f"{kind} {_ident(kind, e)}: {path}: {_short(old)} -> {_short(value)}"


def append_item(doc: dict, kind: str, ref: Any, path: str, value: Any) -> str:
    e = resolve(doc, kind, ref)
    parts = _path_parts(path)
    _check_scalar_top(kind, parts)
    parent, last = _walk_to_parent(e, parts, create=True)
    target = parent[_idx(parent, last)] if isinstance(parent, list) else parent.setdefault(last, [])
    if not isinstance(target, list):
        raise EditError(f"'{path}' is not a list")
    target.append(value)
    return f"{kind} {_ident(kind, e)}: {path}: appended {_short(value)}"


def remove_item(doc: dict, kind: str, ref: Any, path: str, index: Any = None,
                key: Any = None) -> str:
    """Remove a list element (by index) or a mapping key."""
    e = resolve(doc, kind, ref)
    parts = _path_parts(path)
    _check_scalar_top(kind, parts)
    parent, last = _walk_to_parent(e, parts, create=False)
    target = parent[_idx(parent, last)] if isinstance(parent, list) else parent.get(last)
    if isinstance(target, list):
        if index is None:
            raise EditError("give 'index' to remove from a list")
        gone = target.pop(_idx(target, str(index)))
        return f"{kind} {_ident(kind, e)}: {path}[{index}]: removed {_short(gone)}"
    if isinstance(target, dict):
        if key not in target:
            raise EditError(f"no key '{key}' in {path}")
        gone = target.pop(key)
        return f"{kind} {_ident(kind, e)}: {path}.{key}: removed {_short(gone)}"
    raise EditError(f"'{path}' is neither a list nor a mapping")


def set_connection(doc: dict, location: str, direction: str, target: str | None) -> str:
    loc = resolve(doc, "location", location)
    direction = str(direction).strip()
    if not direction:
        raise EditError("direction is required")
    conns = loc.setdefault("connections", {})
    old = conns.get(direction)
    if target in (None, "", "null", "none"):
        conns.pop(direction, None)
        return f"location {loc['id']}: exit '{direction}' ({old}) removed"
    dest = resolve(doc, "location", target)
    conns[direction] = dest["id"]
    return f"location {loc['id']}: exit '{direction}': {old} -> {dest['id']}"


def rename_location(doc: dict, location: str, new_id: str) -> str:
    loc = resolve(doc, "location", location)
    old = loc["id"]
    new_id = re.sub(r"[^a-z0-9_]+", "_", str(new_id).strip().lower()).strip("_")
    if not new_id:
        raise EditError("new id is empty")
    if new_id != old and any(l.get("id") == new_id for l in doc.get("locations") or []):
        raise EditError(f"location id '{new_id}' already exists")
    loc["id"] = new_id
    n = 0
    if doc.get("starting_location") == old:
        doc["starting_location"] = new_id
        n += 1
    for other in doc.get("locations") or []:
        for d, tgt in list((other.get("connections") or {}).items()):
            if tgt == old:
                other["connections"][d] = new_id
                n += 1
    for npc in doc.get("npcs") or []:
        if npc.get("location") == old:
            npc["location"] = new_id
            n += 1
        sl = npc.get("scene_locations")
        if isinstance(sl, list) and old in sl:
            npc["scene_locations"] = [new_id if x == old else x for x in sl]
            n += 1
    csl = doc.get("chapter_starting_locations")
    if isinstance(csl, dict):
        for ch, tgt in csl.items():
            if tgt == old:
                csl[ch] = new_id
                n += 1
    for q in doc.get("quests") or []:
        for s in q.get("stages") or []:
            aw = s.get("advance_when")
            if isinstance(aw, dict) and aw.get("location") == old:
                aw["location"] = new_id
                n += 1
    return f"location id '{old}' -> '{new_id}' ({n} reference(s) rewritten)"


def create_entity(doc: dict, kind: str, fields: dict) -> str:
    if kind not in _LISTS and kind != "lore":
        raise EditError("can create: location, npc, quest, lore")
    if not isinstance(fields, dict) or not fields:
        raise EditError("'fields' must be a non-empty object")
    fields = {k: v for k, v in fields.items() if k not in PROTECTED_KEYS}
    if kind == "lore":
        doc.setdefault("world_lore", []).append(fields)
        return f"lore: added {_short(fields)}"
    key, idf = _LISTS[kind]
    ident = fields.get(idf) or (fields.get("name") if kind == "location" else None)
    if not ident:
        raise EditError(f"fields.{idf} is required")
    if kind == "location":
        fields["id"] = re.sub(r"[^a-z0-9_]+", "_", str(ident).lower()).strip("_") \
            if not fields.get("id") else fields["id"]
        fields.setdefault("name", ident)
        fields.setdefault("type", "room")
        fields.setdefault("description", "")
        fields.setdefault("connections", {})
        for tgt in fields["connections"].values():
            _require_location(doc, tgt)
        ident = fields["id"]
    if kind == "npc":
        _require_location(doc, fields.get("location"))
    if any(_norm(x.get(idf)) == _norm(ident) for x in doc.get(key) or []):
        raise EditError(f"{kind} '{ident}' already exists")
    doc.setdefault(key, []).append(fields)
    return f"{kind} created: {ident}"


def delete_entity(doc: dict, kind: str, ref: Any) -> str:
    if kind not in _LISTS and kind != "lore":
        raise EditError("can delete: location, npc, quest, lore")
    e = resolve(doc, kind, ref)
    ident = _ident(kind, e)
    if kind == "lore":
        doc["world_lore"] = [x for x in doc["world_lore"] if x is not e]
        return f"lore removed: {ident}"
    refs = find_references(doc, kind, ref)["referenced_by"]
    if kind == "location":
        occupants = [n.get("name") for n in doc.get("npcs") or []
                     if n.get("location") == e.get("id")]
        if refs:
            raise EditError(
                f"location '{ident}' is still referenced ({'; '.join(refs[:6])}); "
                "re-point or remove those first")
        if occupants:  # unreachable (npc.location is in refs) but keeps intent explicit
            raise EditError(f"NPCs are still placed there: {occupants}")
    elif kind == "npc" and refs:
        raise EditError(f"NPC '{ident}' is still referenced ({'; '.join(refs[:6])})")
    elif kind == "quest" and refs:
        raise EditError(f"quest '{ident}' is still referenced ({'; '.join(refs[:6])})")
    key, _ = _LISTS[kind]
    doc[key] = [x for x in doc[key] if x is not e]
    return f"{kind} deleted: {ident}"


def _require_location(doc: dict, loc_id: Any) -> None:
    if not any(l.get("id") == loc_id for l in doc.get("locations") or []):
        raise EditError(f"no location with id '{loc_id}'")


def _short(v: Any, n: int = 90) -> str:
    s = repr(v) if not isinstance(v, str) else f'"{v}"'
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
READ_TOOLS = {
    "overview": lambda doc, a: overview(doc),
    "list_entities": lambda doc, a: list_entities(
        doc, a.get("kind", ""), a.get("query", ""), a.get("offset", 0), a.get("limit", 40)),
    "get_entity": lambda doc, a: get_entity(doc, a.get("kind", ""), a.get("ref", "")),
    "search": lambda doc, a: search(doc, a.get("text", "")),
    "find_references": lambda doc, a: find_references(doc, a.get("kind", ""), a.get("ref", "")),
}

WRITE_TOOLS = {
    "set_field": lambda doc, a: set_field(
        doc, a.get("kind", ""), a.get("ref", ""), a.get("path", ""), a.get("value")),
    "append_item": lambda doc, a: append_item(
        doc, a.get("kind", ""), a.get("ref", ""), a.get("path", ""), a.get("value")),
    "remove_item": lambda doc, a: remove_item(
        doc, a.get("kind", ""), a.get("ref", ""), a.get("path", ""),
        a.get("index"), a.get("key")),
    "set_connection": lambda doc, a: set_connection(
        doc, a.get("location", ""), a.get("direction", ""), a.get("target")),
    "rename_location": lambda doc, a: rename_location(
        doc, a.get("location", ""), a.get("new_id", "")),
    "create_entity": lambda doc, a: create_entity(doc, a.get("kind", ""), a.get("fields")),
    "delete_entity": lambda doc, a: delete_entity(doc, a.get("kind", ""), a.get("ref", "")),
}


def run_write(doc: dict, tool: str, args: dict) -> str:
    fn = WRITE_TOOLS.get(tool)
    if not fn:
        raise EditError(f"unknown write tool '{tool}'")
    if not isinstance(args, dict):
        raise EditError("args must be an object")
    return fn(doc, args)


def run_read(doc: dict, tool: str, args: dict) -> Any:
    fn = READ_TOOLS.get(tool)
    if not fn:
        raise EditError(f"unknown read tool '{tool}'")
    return fn(doc, args if isinstance(args, dict) else {})


# ---------------------------------------------------------------------------
# Dependency-free integrity checker
# ---------------------------------------------------------------------------
def integrity_problems(doc: dict) -> list[str]:
    """Hard reference problems only (things that crash or strand a play).
    The endpoint diffs this before/after an edit and refuses to apply edits
    that ADD problems; pre-existing ones are reported, never blocking."""
    out: list[str] = []
    locs = doc.get("locations") or []
    ids = [l.get("id") for l in locs]
    idset = set(ids)
    for dup in sorted({i for i in ids if ids.count(i) > 1}, key=str):
        out.append(f"duplicate location id '{dup}'")
    names = [_norm(n.get("name")) for n in doc.get("npcs") or []]
    for dup in sorted({n for n in names if names.count(n) > 1}):
        out.append(f"duplicate NPC name '{dup}'")
    if doc.get("starting_location") not in idset:
        out.append(f"starting_location '{doc.get('starting_location')}' is not a location")
    for l in locs:
        for d, tgt in (l.get("connections") or {}).items():
            if tgt not in idset:
                out.append(f"location '{l.get('id')}' exit '{d}' leads to missing '{tgt}'")
    for n in doc.get("npcs") or []:
        if n.get("location") and n["location"] not in idset:
            out.append(f"NPC '{n.get('name')}' is in missing location '{n['location']}'")
    for ch, tgt in (doc.get("chapter_starting_locations") or {}).items():
        if tgt not in idset:
            out.append(f"chapter_starting_locations['{ch}'] -> missing '{tgt}'")
    for q in doc.get("quests") or []:
        for i, s in enumerate(q.get("stages") or []):
            tgt = (s.get("advance_when") or {}).get("location")
            if tgt and tgt not in idset:
                out.append(f"quest '{q.get('name')}' stage {i} advance_when.location -> missing '{tgt}'")
    return out
