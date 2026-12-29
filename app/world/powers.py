"""Powers system -- a character's suit of abilities, its resources, its life support and the gauge that unlocks it.

Design: POWERS_SYSTEM_PLAN.md. A campaign declares a top-level `powers:` block (kept in the campaign's settings, like
`glossary`). Everything here is deterministic: code decides what a power costs, whether it works and what it does, and the
narrator only narrates the result (the same split as app/agents/spell_agent.py, app/world/barrier.py).

    powers:
      tab_name: Suit
      attunement_per_hour: 1.5                 # the hidden gauge's slow trickle from game time
      slots: [{attunement: 0, slots: 3}, {attunement: 35, slots: 4}, {attunement: 70, slots: 5}]
      pools:    [{id: power, name: Suit Power, max: 8, refill: {per_hour: 1}},
                 {id: heat, name: Heat Load, max: 10, fills: true, vent: {per_hour: 4}}]
      systems:  [{id: oxygen, name: Oxygen Generator, max: 100, production_per_hour: 20, consumption_per_hour: 6,
                  failure_condition: Hypoxia}]
      abilities:[{id: arc_cutter, name: Arc Cutter, depends_on: thermal_loop, unlock: {attunement: 35, or_chapter: X},
                  phrases: [arc cutter], cost: {power: 2, heat: 2}, effects: [{kind: narrate_only}], ai_line: "..."}]   # (`mica:` is still read, for older campaigns)

State (one per campaign, JSON in world_state key `powers_state`) is brought up to date lazily from the game clock
(app/world/clock.py), so nothing has to hook the clock. Locked abilities never leave this module: every view and every
narrator block lists only what is unlocked. A failed life-support system never harms the character directly; it only
sets a recoverable condition (the plan's "recoverable only" rule), and nothing in this module touches hit points except
a power's own `restore_hp` effect.
"""
from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

STATE_KEY = "powers_state"
CHUNK_MINUTES = 10                  # the engine's ordinary action length; recovery is stepped in chunks of this size
MAX_CATCHUP_MINUTES = 7 * 1440      # a long gap in the clock catches up at most a week at a time
DEFAULT_HEALTHY = 60                # integrity at or above this: a system works at full rate
DEFAULT_CRITICAL = 25               # integrity below this: no self-repair, no production, the power it feeds is offline
DEFAULT_DAMAGED_FACTOR = 0.4        # production multiplier between critical and healthy
DEFAULT_REPAIR_PER_10 = 1.0         # integrity regained per 10 minutes when damaged but not critical
HEAT_THROTTLE_AT = 8                # heat at or above this: powers cost one more, life support recovers slower
KNOWN_EFFECTS = {"restore_hp", "refill", "repair_system", "clear_condition", "reveal", "narrate_only",
                 "open_barrier", "check_bonus", "attack", "stun", "buff", "attune"}
COMBAT_EFFECTS = {"attack", "stun", "buff"}   # resolved by the combat endpoint (app/api/combat.py); outside a fight the
                                              # narrator is told no automatic effect applies
DEFERRED_EFFECTS: set[str] = set()


# ── configuration ──────────────────────────────────────────────────────────────────────────────────────────────

def get_config(settings: dict | None) -> dict | None:
    """The campaign's `powers:` block, normalised, or None if the campaign has none."""
    raw = (settings or {}).get("powers")
    if not isinstance(raw, dict) or not (raw.get("pools") or raw.get("systems") or raw.get("abilities")):
        return None
    return normalize_config(raw)


def normalize_config(raw: dict) -> dict:
    cfg = copy.deepcopy(raw)
    cfg.setdefault("tab_name", "Suit")
    cfg["ai_name"] = str(cfg.get("ai_name") or "The suit's AI").strip()     # who announces and answers for the suit
    cfg["attunement_per_hour"] = float(cfg.get("attunement_per_hour") or 0)
    cfg["healthy_at"] = float(cfg.get("healthy_at", DEFAULT_HEALTHY))
    cfg["critical_at"] = float(cfg.get("critical_at", DEFAULT_CRITICAL))
    cfg["damaged_factor"] = float(cfg.get("damaged_factor", DEFAULT_DAMAGED_FACTOR))
    cfg["repair_per_10"] = float(cfg.get("repair_per_10", DEFAULT_REPAIR_PER_10))
    cfg["pools"] = [p for p in (cfg.get("pools") or []) if isinstance(p, dict) and p.get("id")]
    cfg["systems"] = [s for s in (cfg.get("systems") or []) if isinstance(s, dict) and s.get("id")]
    cfg["abilities"] = [a for a in (cfg.get("abilities") or []) if isinstance(a, dict) and a.get("id")]
    slots = [s for s in (cfg.get("slots") or []) if isinstance(s, dict)]
    cfg["slots"] = sorted(slots, key=lambda s: float(s.get("attunement", 0))) or [{"attunement": 0, "slots": 3}]
    return cfg


def validate_config(cfg: dict) -> list[str]:
    """Problems a campaign author would want to know about; empty when the block is sound."""
    problems: list[str] = []
    pool_ids = [p["id"] for p in cfg.get("pools", [])]
    sys_ids = [s["id"] for s in cfg.get("systems", [])]
    ab_ids = [a["id"] for a in cfg.get("abilities", [])]
    for kind, ids in (("pool", pool_ids), ("system", sys_ids), ("ability", ab_ids)):
        for i in sorted({x for x in ids if ids.count(x) > 1}):
            problems.append(f"powers: duplicate {kind} id '{i}'")
    for p in cfg.get("pools", []):
        if float(p.get("max", 0)) <= 0:
            problems.append(f"powers: pool '{p['id']}' needs a max above 0")
    for s in cfg.get("systems", []):
        if float(s.get("max", 100)) <= 0:
            problems.append(f"powers: system '{s['id']}' needs a max above 0")
    for a in cfg.get("abilities", []):
        aid = a["id"]
        for pid in (a.get("cost") or {}):
            if pid not in pool_ids:
                problems.append(f"powers: ability '{aid}' costs unknown pool '{pid}'")
        dep = a.get("depends_on")
        if dep and dep not in sys_ids:
            problems.append(f"powers: ability '{aid}' depends on unknown system '{dep}'")
        if not a.get("phrases") and not a.get("auto_only"):
            problems.append(f"powers: ability '{aid}' has no phrases, so the player can never use it")
        for e in _all_effects(a):
            kind = e.get("kind")
            if kind not in KNOWN_EFFECTS and kind not in DEFERRED_EFFECTS:
                problems.append(f"powers: ability '{aid}' has unknown effect kind '{kind}'")
            if kind == "check_bonus" and str(e.get("ability", "STR")).upper() not in ("STR", "DEX", "CON", "INT", "WIS", "CHA"):
                problems.append(f"powers: ability '{aid}' check_bonus names an unknown ability '{e.get('ability')}'")
            if kind == "refill" and e.get("pool") not in pool_ids:
                problems.append(f"powers: ability '{aid}' refills unknown pool '{e.get('pool')}'")
            if kind == "repair_system" and e.get("system") not in sys_ids:
                problems.append(f"powers: ability '{aid}' repairs unknown system '{e.get('system')}'")
        last = -1.0
        for lv in a.get("levels") or []:
            at = float(lv.get("attunement", 0))
            if at <= last:
                problems.append(f"powers: ability '{aid}' levels must ascend in attunement")
            last = at
    for s in cfg.get("systems", []):
        if not s.get("failure_condition"):
            problems.append(f"powers: system '{s['id']}' has no failure_condition (a failure would have no visible effect)")
    return problems


def _all_effects(ability: dict) -> list[dict]:
    out = [e for e in ability.get("effects") or [] if isinstance(e, dict)]
    for lv in ability.get("levels") or []:
        out += [e for e in lv.get("effects") or [] if isinstance(e, dict)]
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


# ── state ───────────────────────────────────────────────────────────────────────────────────────────────────────

def new_state(cfg: dict, now_minute: int = 0) -> dict:
    pools = {p["id"]: float(p.get("start", 0 if p.get("fills") else p.get("max", 0))) for p in cfg["pools"]}
    systems = {s["id"]: {"level": float(s.get("start", s.get("max", 100))), "integrity": 100.0} for s in cfg["systems"]}
    state: dict[str, Any] = {"v": 1, "last_minute": int(now_minute), "attunement": 0.0, "pools": pools,
                             "systems": systems, "unlocked": [], "loadout": [], "seen": {}, "announce": [],
                             "conditions": []}
    refresh(cfg, state, announce=False)
    return state


def _pool(cfg: dict, pid: str) -> dict | None:
    return next((p for p in cfg["pools"] if p["id"] == pid), None)


def _system(cfg: dict, sid: str) -> dict | None:
    return next((s for s in cfg["systems"] if s["id"] == sid), None)


def _ability(cfg: dict, aid: str) -> dict | None:
    return next((a for a in cfg["abilities"] if a["id"] == aid), None)


def slots_for(cfg: dict, attunement: float) -> int:
    n = 0
    for s in cfg["slots"]:
        if float(s.get("attunement", 0)) <= attunement:
            n = int(s.get("slots", n))
    return n


def system_status(cfg: dict, sid: str, state: dict) -> str:
    """healthy / damaged / critical, from integrity; 'failed' when its stock has run out (and it is being used up)."""
    s = _system(cfg, sid)
    st = state["systems"].get(sid)
    if not s or not st:
        return "healthy"
    if st["level"] <= 0 and float(s.get("consumption_per_hour", 0)) > 0:
        return "failed"
    if st["integrity"] < cfg["critical_at"]:
        return "critical"
    if st["integrity"] < cfg["healthy_at"]:
        return "damaged"
    return "healthy"


def _factor(cfg: dict, integrity: float) -> float:
    if integrity >= cfg["healthy_at"]:
        return 1.0
    if integrity >= cfg["critical_at"]:
        return cfg["damaged_factor"]
    return 0.0


def tick(cfg: dict, state: dict, now_minute: int) -> dict:
    """Bring `state` up to the game clock: pools refill, heat vents, life support produces and is consumed, damaged
    systems repair, and the Attunement gauge trickles up. Stepped in 10-minute chunks so a system that heals past a
    threshold mid-gap is treated correctly. Mutates and returns `state`."""
    last = int(state.get("last_minute", now_minute))
    if now_minute < last:                      # the clock was reset (a restart); do not run backwards
        state["last_minute"] = int(now_minute)
        return state
    elapsed = min(now_minute - last, MAX_CATCHUP_MINUTES)
    if elapsed <= 0:
        return state
    state["last_minute"] = int(last + elapsed) if now_minute - last <= MAX_CATCHUP_MINUTES else int(now_minute)
    remaining = elapsed
    while remaining > 0:
        step = min(CHUNK_MINUTES, remaining)
        remaining -= step
        hours = step / 60.0
        state["attunement"] = min(100.0, state["attunement"] + cfg["attunement_per_hour"] * hours)
        hot = any(p.get("fills") and state["pools"].get(p["id"], 0) >= HEAT_THROTTLE_AT for p in cfg["pools"])
        for p in cfg["pools"]:
            pid, cur, mx = p["id"], state["pools"].get(p["id"], 0.0), float(p.get("max", 0))
            if p.get("fills"):
                vent = float((p.get("vent") or {}).get("per_hour", 0))
                state["pools"][pid] = max(0.0, cur - vent * hours)
            else:
                rate = float((p.get("refill") or {}).get("per_hour", 0))
                state["pools"][pid] = min(mx, cur + rate * hours)
        for s in cfg["systems"]:
            st = state["systems"].setdefault(s["id"], {"level": float(s.get("max", 100)), "integrity": 100.0})
            mx = float(s.get("max", 100))
            f = _factor(cfg, st["integrity"]) * (0.5 if hot else 1.0)
            net = float(s.get("production_per_hour", 0)) * f - float(s.get("consumption_per_hour", 0))
            st["level"] = max(0.0, min(mx, st["level"] + net * hours))
            if cfg["critical_at"] <= st["integrity"] < 100.0:
                rep = cfg["repair_per_10"] * (step / CHUNK_MINUTES) * (0.5 if hot else 1.0)
                st["integrity"] = min(100.0, st["integrity"] + rep)
    refresh(cfg, state)
    return state


# ── unlocking, evolution, loadout ─────────────────────────────────────────────────────────────────────────────

def _is_core(a: dict) -> bool:
    return bool(a.get("core")) or not a.get("unlock")


def ability_view(cfg: dict, state: dict, ability: dict) -> dict:
    """The ability as it stands right now: base fields overlaid by the highest evolved level the gauge has reached,
    stepped back down by damage to the system it depends on (de-evolution), or offline if that system is critical."""
    levels = ability.get("levels") or []
    reached = sum(1 for lv in levels if state["attunement"] >= float(lv.get("attunement", 0)))
    level = reached
    offline = False
    dep = ability.get("depends_on")
    if dep and dep in state["systems"]:
        integ = state["systems"][dep]["integrity"]
        if integ < cfg["critical_at"]:
            offline = True
        elif integ < cfg["healthy_at"]:
            level = max(0, level - 1)
    view = {k: v for k, v in ability.items() if k != "levels"}
    if level > 0:
        view.update({k: v for k, v in levels[level - 1].items() if k not in ("attunement", "phrases_add")})
        view["phrases"] = list(ability.get("phrases") or []) + list(levels[level - 1].get("phrases_add") or [])
    view["level"] = level
    view["max_level"] = len(levels)
    view["offline"] = offline
    view["core"] = _is_core(ability)
    return view


def refresh(cfg: dict, state: dict, announce: bool = True) -> list[str]:
    """After the gauge, a system or the unlock list changes: unlock what is now due, seat new modules in free slots, and
    queue the suit AI's announcement for anything that unlocked, evolved, went offline or came back. Returns the new lines."""
    lines: list[str] = []
    for a in cfg["abilities"]:
        u = a.get("unlock") or {}
        if a["id"] not in state["unlocked"] and not _is_core(a) and "attunement" in u \
                and state["attunement"] >= float(u["attunement"]):
            state["unlocked"].append(a["id"])
    cap = slots_for(cfg, state["attunement"])
    for aid in state["unlocked"]:
        a = _ability(cfg, aid)
        if a and not _is_core(a) and not a.get("no_slot") and aid not in state["loadout"] and len(state["loadout"]) < cap:
            state["loadout"].append(aid)
    state["loadout"] = [x for x in state["loadout"] if x in state["unlocked"]][:cap]
    for a in cfg["abilities"]:
        aid = a["id"]
        if not (_is_core(a) or aid in state["unlocked"]):
            continue
        v = ability_view(cfg, state, a)
        now = {"level": v["level"], "offline": v["offline"], "name": v.get("name", aid)}
        prev = state["seen"].get(aid)
        state["seen"][aid] = now
        if prev is None:
            if not _is_core(a):
                lines.append(a.get("unlock_line") or f"{cfg['ai_name']}: A dormant subsystem has come online: {now['name']}.")
        elif now["offline"] and not prev["offline"]:
            lines.append(f"{cfg['ai_name']}: {now['name']} is offline. The system it depends on is too badly damaged.")
        elif prev["offline"] and not now["offline"]:
            lines.append(f"{cfg['ai_name']}: {now['name']} is back online.")
        elif now["level"] > prev["level"]:
            lines.append(a.get("evolve_line") or f"{cfg['ai_name']}: {prev['name']} has developed into {now['name']}.")
        elif now["level"] < prev["level"]:
            lines.append(f"{cfg['ai_name']}: Damage has set {prev['name']} back to {now['name']}.")
    if announce:
        state["announce"] = (state.get("announce") or []) + lines
    return lines


def unlock(cfg: dict, state: dict, ability_id: str) -> bool:
    a = _ability(cfg, ability_id)
    if not a or ability_id in state["unlocked"]:
        return False
    state["unlocked"].append(ability_id)
    refresh(cfg, state)
    return True


def unlock_for_chapters(cfg: dict, state: dict, reached: list[str]) -> list[str]:
    """The safety net: an ability whose `unlock.or_chapter` has been reached comes online even if the gauge has not."""
    want = {_slug(c) for c in reached}
    done = []
    for a in cfg["abilities"]:
        ch = (a.get("unlock") or {}).get("or_chapter")
        if ch and _slug(ch) in want and a["id"] not in state["unlocked"]:
            state["unlocked"].append(a["id"])
            done.append(a["id"])
    if done:
        refresh(cfg, state)
    return done


def set_loadout(cfg: dict, state: dict, ids: list[str]) -> tuple[bool, str]:
    cap = slots_for(cfg, state["attunement"])
    seen: list[str] = []
    for i in ids:
        a = _ability(cfg, i)
        if not a or i not in state["unlocked"]:
            return False, "That module is not available."
        if _is_core(a):
            return False, f"{a.get('name', i)} is always on and does not use a slot."
        if i not in seen:
            seen.append(i)
    if len(seen) > cap:
        return False, f"The suit seats {cap} module(s) at a time."
    state["loadout"] = seen
    return True, ""


# ── damage and repair ──────────────────────────────────────────────────────────────────────────────────────────

def damage_system(cfg: dict, state: dict, sid: str, amount: float) -> bool:
    st = state["systems"].get(sid)
    if not st:
        return False
    st["integrity"] = max(0.0, st["integrity"] - abs(float(amount)))
    refresh(cfg, state)
    return True


def repair_system(cfg: dict, state: dict, sid: str, amount: float) -> bool:
    st = state["systems"].get(sid)
    if not st:
        return False
    st["integrity"] = min(100.0, st["integrity"] + abs(float(amount)))
    refresh(cfg, state)
    return True


def attune(cfg: dict, state: dict, amount: float) -> None:
    state["attunement"] = max(0.0, min(100.0, state["attunement"] + float(amount)))
    refresh(cfg, state)


def conditions_now(cfg: dict, state: dict) -> tuple[list[str], list[str]]:
    """(conditions the character should have because a system has failed, conditions this module set earlier that no
    longer apply). The engine's own condition list is edited by the caller; only these names are ever touched."""
    want = [s["failure_condition"] for s in cfg["systems"]
            if s.get("failure_condition") and system_status(cfg, s["id"], state) == "failed"]
    managed = {s["failure_condition"] for s in cfg["systems"] if s.get("failure_condition")}
    clear = [c for c in state.get("conditions", []) if c in managed and c not in want]
    state["conditions"] = want
    return want, clear


# ── using a power ─────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class PowerResult:
    ability_id: str
    name: str
    ok: bool
    reason: str = ""
    spent: dict = field(default_factory=dict)
    effects: list[dict] = field(default_factory=list)       # effects the caller must still resolve (restore_hp, ...)
    deferred: list[str] = field(default_factory=list)       # effect kinds with no automatic resolution yet (phase B)
    notes: list[str] = field(default_factory=list)
    mica: str = ""
    ai: str = "The suit's AI"
    hp_restored: int | None = None
    report: str = ""                                        # authored findings the player must be told (`scan_result`)
    opens_barrier: bool = False                             # the caller opens an adjacent barrier that lists this power
    combat_effects: list[dict] = field(default_factory=list)   # attack / stun / buff, for the combat endpoint

    def to_context_block(self) -> str:
        if not self.ok:
            return (f"[POWER: {self.name}]\n  The power does NOT work: {self.reason}\n"
                    "  Narrate the attempt failing for exactly that reason. Do not let it work.")
        lines = [f"[POWER: {self.name}]"]
        if self.spent:
            lines.append("  Spent: " + ", ".join(f"{k} {v:g}" for k, v in self.spent.items()))
        if self.hp_restored is not None:
            lines.append(f"  Healing: {self.hp_restored} HP actually restored. Narrate exactly this amount.")
        for n in self.notes:
            lines.append(f"  {n}")
        if self.deferred:
            lines.append("  No automatic effect is applied for: " + ", ".join(self.deferred)
                         + ". Narrate the attempt as the player's own action; do not invent a result the game has not decided.")
        if self.mica:
            lines.append(f"  {self.ai} says (use these words): {self.mica}")
        return "\n".join(lines)


def _word_re(phrase: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase.strip().lower()) + r"(?![a-z0-9])")


def detect(cfg: dict, state: dict, action: str) -> tuple[dict, bool] | None:
    """(the ability view, seated) for the longest matching phrase among UNLOCKED abilities, else None. `seated` is False
    for an unlocked module that is not in the loadout. Locked abilities are never matched, so they cannot leak."""
    text = (action or "").lower()
    best: tuple[int, dict, bool] | None = None
    for a in cfg["abilities"]:
        core = _is_core(a)
        if not core and a["id"] not in state["unlocked"]:
            continue
        v = ability_view(cfg, state, a)
        for ph in v.get("phrases") or []:
            if ph and _word_re(ph).search(text) and (best is None or len(ph) > best[0]):
                best = (len(ph), v, core or bool(a.get("no_slot")) or a["id"] in state["loadout"])
    return (best[1], best[2]) if best else None


def use(cfg: dict, state: dict, view: dict, seated: bool = True, force: bool = False,
        in_combat: bool = False) -> PowerResult:
    """Spend the cost and resolve the pool and system effects. HP and other character-side effects are returned in
    `effects` for the caller. `force` skips the seating and offline checks (a story-fired power)."""
    name = view.get("name", view["id"])
    if not force:
        if view.get("offline"):
            return PowerResult(view["id"], name, False, f"{name} is offline: the system it runs on is too badly damaged.")
        if not seated:
            return PowerResult(view["id"], name, False,
                               f"{name} is not seated in the suit's loadout right now. It has to be swapped in first.")
    cost = dict(view.get("cost") or {})
    heat_pools = {p["id"] for p in cfg["pools"] if p.get("fills")}
    hot = any(state["pools"].get(h, 0) >= HEAT_THROTTLE_AT for h in heat_pools)
    spent: dict[str, float] = {}
    for pid, amt in cost.items():
        amt = float(amt)
        if hot and pid not in heat_pools:
            amt += 1                                    # a throttled suit pays more for everything
        spent[pid] = amt
    for pid, amt in spent.items():
        p = _pool(cfg, pid)
        if not p:
            continue
        cur = state["pools"].get(pid, 0.0)
        if pid in heat_pools:
            if cur + amt > float(p.get("max", 10)) and not force:
                return PowerResult(view["id"], name, False,
                                   "the suit is overheated and has shut that system down until the heat is vented.")
        elif cur < amt and not force:
            return PowerResult(view["id"], name, False, f"there is not enough {p.get('name', pid)} "
                               f"({cur:g} left, {amt:g} needed).")
    for pid, amt in spent.items():
        p = _pool(cfg, pid)
        if not p:
            continue
        if pid in heat_pools:
            state["pools"][pid] = min(float(p.get("max", 10)), state["pools"].get(pid, 0.0) + amt)
        else:
            state["pools"][pid] = max(0.0, state["pools"].get(pid, 0.0) - amt)
    res = PowerResult(view["id"], name, True, spent=spent, mica=str(view.get("ai_line") or view.get("mica") or ""), ai=cfg.get("ai_name") or "The suit's AI")
    if hot:
        res.notes.append("The suit is running hot and throttled: everything cost one more.")
    for e in view.get("effects") or []:
        kind = e.get("kind")
        if kind == "refill":
            p = _pool(cfg, e.get("pool", ""))
            if p:
                state["pools"][p["id"]] = min(float(p.get("max", 0)), state["pools"].get(p["id"], 0.0) + float(e.get("amount", 1)))
                res.notes.append(f"{p.get('name', p['id'])} restored by {float(e.get('amount', 1)):g}.")
        elif kind == "repair_system":
            if repair_system(cfg, state, e.get("system", ""), float(e.get("amount", 10))):
                s = _system(cfg, e.get("system", ""))
                res.notes.append(f"{(s or {}).get('name', e.get('system'))} repaired by {float(e.get('amount', 10)):g}%.")
        elif kind in ("restore_hp", "clear_condition"):
            res.effects.append(e)
        elif kind == "open_barrier":
            res.opens_barrier = True
        elif kind == "attune":
            # the suit itself develops: the hidden gauge rises (an enhancement)
            attune(cfg, state, float(e.get("amount", 5)))
            res.notes.append("The suit has developed: something in it is better than it was.")
        elif kind == "check_bonus":
            amt = int(e.get("amount", 2))
            ab = str(e.get("ability", "STR")).upper()
            state.setdefault("bonuses", []).append({"ability": ab, "amount": amt, "power": view["id"]})
            res.notes.append(f"The next {ab} check gets +{amt} from this.")
        elif kind in COMBAT_EFFECTS:
            if in_combat:
                res.combat_effects.append(e)
            else:
                res.deferred.append(kind)
        elif kind == "reveal":
            res.notes.append("It reveals what is hidden here: " + str(e.get("note") or "narrate what a careful scan would show, using only what the room really holds."))
        elif kind in DEFERRED_EFFECTS:
            res.deferred.append(kind)
    refresh(cfg, state)
    return res


# ── helping checks: pending bonuses and `power_bonus` / `requires_power` on encounters and barriers ─────────

def power_available(cfg: dict, state: dict, power_id: str) -> tuple[dict | None, str]:
    """(the ability view, "") if the power can be used right now, else (None, the reason in plain words)."""
    a = _ability(cfg, power_id)
    if not a:
        return None, "the suit has no such function"
    if not _is_core(a) and power_id not in state["unlocked"]:
        return None, "the suit has no such function"
    v = ability_view(cfg, state, a)
    if v["offline"]:
        return None, f"{v.get('name', power_id)} is offline"
    if not v["core"] and not a.get("no_slot") and power_id not in state["loadout"]:
        return None, f"{v.get('name', power_id)} is not seated in the loadout"
    return v, ""


def take_bonus(state: dict, ability: str) -> tuple[int, list[str]]:
    """Consume and total the pending check bonuses for this ability (STR, INT ...)."""
    ability = str(ability).upper()
    total, notes, keep = 0, [], []
    for b in state.get("bonuses") or []:
        if str(b.get("ability", "")).upper() == ability:
            total += int(b.get("amount", 0))
            notes.append(f"+{int(b.get('amount', 0))} from the suit")
        else:
            keep.append(b)
    state["bonuses"] = keep
    return total, notes


async def check_help(db, campaign_id: int, ability: str, power_bonus: dict | None = None,
                     requires_power: str | None = None) -> dict:
    """What the suit adds to an ability check (a barrier force, an encounter's alt_approach).

    `requires_power` makes the approach unavailable without that power ({"missing": reason}); `power_bonus`
    ({power id: bonus}) adds the bonus for each listed power that is available AND whose cost can be paid (it is paid);
    any pending `check_bonus` for this ability is consumed. Returns {"bonus": int, "notes": [...], "missing": str|None}.
    A campaign with no powers block gives bonus 0, and only reports `missing` if something was required."""
    out = {"bonus": 0, "notes": [], "missing": None}
    cfg, state = await load(db, campaign_id)
    if not cfg:
        if requires_power:
            out["missing"] = "this needs a suit power that is not available"
        return out
    if requires_power:
        v, why = power_available(cfg, state, requires_power)
        if not v:
            out["missing"] = why
            return out
    amt, notes = take_bonus(state, ability)
    out["bonus"] += amt
    out["notes"] += notes
    for pid, n in (power_bonus or {}).items():
        v, _why = power_available(cfg, state, pid)
        if not v:
            continue
        stripped = {**v, "effects": []}
        res = use(cfg, state, stripped)
        if res.ok:
            out["bonus"] += int(n)
            out["notes"].append(f"+{int(n)} from {v.get('name', pid)}")
    await save(db, campaign_id, state)
    return out


# ── views and narrator context ────────────────────────────────────────────────────────────────────────────────

def view_for_player(cfg: dict, state: dict) -> dict:
    """What the Suit tab may show. The Attunement number and every locked ability stay out of it."""
    abilities = []
    for a in cfg["abilities"]:
        if not (_is_core(a) or a["id"] in state["unlocked"]):
            continue
        v = ability_view(cfg, state, a)
        abilities.append({"id": a["id"], "name": v.get("name", a["id"]), "description": v.get("description", ""),
                          "core": v["core"], "seated": v["core"] or bool(a.get("no_slot")) or a["id"] in state["loadout"],
                          "offline": v["offline"], "level": v["level"],
                          "combat": any(e.get("kind") in COMBAT_EFFECTS for e in v.get("effects") or []),
                          "cost": v.get("cost") or {}, "phrase": (v.get("phrases") or [""])[0]})
    return {
        "enabled": True,
        "tab_name": cfg["tab_name"],
        "pools": [{"id": p["id"], "name": p.get("name", p["id"]), "value": round(state["pools"].get(p["id"], 0.0), 1),
                   "max": float(p.get("max", 0)), "fills": bool(p.get("fills"))} for p in cfg["pools"]],
        "systems": [{"id": s["id"], "name": s.get("name", s["id"]),
                     "level": round(state["systems"][s["id"]]["level"], 1), "max": float(s.get("max", 100)),
                     "integrity": round(state["systems"][s["id"]]["integrity"], 1),
                     "status": system_status(cfg, s["id"], state)} for s in cfg["systems"] if s["id"] in state["systems"]],
        "abilities": abilities,
        "slots": slots_for(cfg, state["attunement"]),
        "loadout": list(state["loadout"]),
    }


def context_block(cfg: dict, state: dict, drain_announcements: bool = True) -> str:
    """The suit's standing facts for the narrator, every turn. It lists only what is unlocked, and tells the narrator the
    suit has no other function, so a locked or invented power cannot be narrated into existence."""
    v = view_for_player(cfg, state)
    lines = ["═══ THE SUIT (authoritative) ═══"]
    sysbits = []
    for s in v["systems"]:
        sysbits.append(f"{s['name']} {s['level']:g}/{s['max']:g} ({s['status']}, integrity {s['integrity']:g}%)")
    if sysbits:
        lines.append("Life support: " + "; ".join(sysbits))
    poolbits = [f"{p['name']} {p['value']:g}/{p['max']:g}" for p in v["pools"]]
    if poolbits:
        lines.append("Resources: " + "; ".join(poolbits))
    on = [a["name"] + (" (OFFLINE)" if a["offline"] else "" if a["seated"] else " (not seated)") for a in v["abilities"]]
    lines.append("Functions the suit has: " + (", ".join(on) if on else "none beyond life support") + ".")
    lines.append(f"The suit has NO other functions. If the player asks it to do something not listed, {cfg['ai_name']} says plainly that "
                 "it cannot. A failed life-support system only causes a recoverable bad state; it never kills the character.")
    if state.get("announce"):
        lines.append(f"{cfg['ai_name']} announces now, in its own voice, before anything else: " + " ".join(state["announce"]))
        if drain_announcements:
            state["announce"] = []
    return "\n".join(lines)


# ── persistence (async glue) ──────────────────────────────────────────────────────────────────────────────────

async def _now_minute(db, campaign_id: int) -> int:
    from app.db.repositories.world import WorldStateRepository
    from app.world.clock import _parse_clock, total_minutes
    raw = await WorldStateRepository(db).get(campaign_id, "game_clock")
    return total_minutes(_parse_clock(raw))


async def load(db, campaign_id: int, tick_now: bool = True) -> tuple[dict | None, dict | None]:
    """(config, up-to-date state) for a campaign, or (None, None) if it has no powers. Creates the state on first use."""
    from app.db.repositories.world import WorldStateRepository
    from app.world.npc_identity import _campaign_settings
    cfg = get_config(await _campaign_settings(db, campaign_id))
    if not cfg:
        return None, None
    now = await _now_minute(db, campaign_id)
    raw = await WorldStateRepository(db).get(campaign_id, STATE_KEY)
    state = None
    if raw:
        try:
            state = json.loads(raw)
        except (TypeError, ValueError):
            state = None
    if not isinstance(state, dict) or state.get("v") != 1:
        state = new_state(cfg, now)
    elif tick_now:
        tick(cfg, state, now)
    return cfg, state


async def save(db, campaign_id: int, state: dict) -> None:
    from app.db.repositories.world import WorldStateRepository
    await WorldStateRepository(db).set(campaign_id, STATE_KEY, json.dumps(state))


async def power_named(db, campaign_id: int, action: str) -> str:
    """What the action uses: "scan" (an unlocked power that reveals), "other" (any other unlocked power) or "" (none).
    A power's result is decided by its own rules. A scan still shows its skill check, but the roll never changes or
    contradicts what the scan reports; other powers take no check."""
    cfg, state = await load(db, campaign_id, tick_now=False)
    found = detect(cfg, state, action) if cfg else None
    if not found:
        return ""
    return "scan" if any(e.get("kind") == "reveal" for e in found[0].get("effects") or []) else "other"


async def apply_reaction(db, campaign_id: int, action: dict) -> bool:
    """Run one reaction action of a powers kind on the caller's connection. Returns True if it was one of ours.
    Kinds: attune {amount}, unlock_power {power}, damage_system {system, amount}, repair_system {system, amount},
    fire_power {power} (spends the cost and resolves pool and system effects; no character-side effects)."""
    kind = str(action.get("type", "")).strip().lower()
    if kind not in ("attune", "unlock_power", "damage_system", "repair_system", "fire_power"):
        return False
    cfg, state = await load(db, campaign_id)
    if not cfg:
        return True
    if kind == "attune":
        attune(cfg, state, float(action.get("amount", 0)))
    elif kind == "unlock_power":
        unlock(cfg, state, str(action.get("power", "")))
    elif kind == "damage_system":
        damage_system(cfg, state, str(action.get("system", "")), float(action.get("amount", 0)))
    elif kind == "repair_system":
        repair_system(cfg, state, str(action.get("system", "")), float(action.get("amount", 0)))
    elif kind == "fire_power":
        a = _ability(cfg, str(action.get("power", "")))
        if a:
            res = use(cfg, state, ability_view(cfg, state, a), force=True)
            if res.mica:
                state["announce"].append(f"{cfg['ai_name']}: {res.mica}")
    await save(db, campaign_id, state)
    return True


async def apply_chapters(db, campaign_id: int, reached: list[str]) -> None:
    """Called when the story reaches chapters: the or_chapter safety net."""
    cfg, state = await load(db, campaign_id)
    if cfg and unlock_for_chapters(cfg, state, reached):
        await save(db, campaign_id, state)


async def process_player_action(db, campaign_id: int, character, player_action: str,
                                announce_to: list | None = None) -> tuple[str, PowerResult | None]:
    """The narrator's hook. Returns (the context block for this turn, the power result if the player used one).
    ('', None) for a campaign with no powers. Applies the character-side effects (healing, conditions) itself.

    `announce_to`: when given, the suit AI's queued announcements (a function unlocked, went offline, came back) are moved into
    this list for the caller to show as its own notice, instead of being left in the block for the narrator to work into the scene."""
    cfg, state = await load(db, campaign_id)
    if not cfg:
        return "", None
    result: PowerResult | None = None
    found = detect(cfg, state, player_action)
    if found:
        view, seated = found
        result = use(cfg, state, view, seated)
        if result.ok:
            await _apply_character_effects(db, character, result)
            if result.opens_barrier and character is not None:
                from app.world.barrier import clear_barrier_for_power
                opened = await clear_barrier_for_power(campaign_id, character, view["id"])
                if opened:
                    result.notes.append(f"It works: {opened['name']} opens. " + str(opened.get("opened_prose") or "").strip())
                else:
                    result.notes.append("There is nothing here that this opens.")
    if result is not None and result.ok and character is not None:
        await _use_room_scan_result(db, campaign_id, character, result)
    # a failed system sets (or clears) its recoverable condition
    await _sync_conditions(db, cfg, state, character)
    if announce_to is not None and state.get("announce"):
        announce_to.extend(state["announce"])
        state["announce"] = []
    block = context_block(cfg, state)
    if result is not None:
        block = result.to_context_block() + "\n\n" + block
    await save(db, campaign_id, state)
    return block, result


async def _use_room_scan_result(db, campaign_id: int, character, result: PowerResult) -> None:
    """A room may say exactly what a scan finds there (`scan_result`). Replace the generic reveal note with it, so the small
    narrator reports the authored result instead of inventing one or saying it found nothing."""
    import json
    marker = "It reveals what is hidden here"
    if not any(n.startswith(marker) for n in result.notes):
        return
    try:
        async with db.execute("SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?",
                              (campaign_id, character.current_location)) as cur:
            row = await cur.fetchone()
        text = str((json.loads(row["state"] or "{}") if row else {}).get("scan_result") or "").strip()
    except Exception:
        return
    if text:
        result.report = text
        result.notes = [n for n in result.notes if not n.startswith(marker)] + [
            "THE SCAN FINDS EXACTLY THIS. Report it in the voice of whoever runs the suit's systems (the readings first, then what they mean), add nothing, "
            "and do not say it found nothing: " + text]


def with_report(narration: str, report: str) -> str:
    """The narration with a power's authored findings added, if it left them out: a small narrator sometimes files them as
    a hidden clue note and tells the player only that the function ran. Left alone when most of its sentences are there."""
    def words(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z']+", s.lower()) if len(w) > 3}
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", report.strip()) if words(s)]
    told = words(narration)
    kept = sum(1 for s in sentences if len(words(s) & told) >= 0.6 * len(words(s)))
    if not sentences or kept * 2 >= len(sentences):
        return narration
    return f"{narration.rstrip()}\n\n{report.strip()}".strip()


async def _apply_character_effects(db, character, result: PowerResult) -> None:
    if character is None:
        return
    from app.core.dice import ability_modifier, parse_roll
    from app.db.repositories.character import CharacterRepository
    repo = CharacterRepository(db)
    for e in result.effects:
        kind = e.get("kind")
        if kind == "restore_hp":
            mod = ability_modifier(getattr(character, str(e.get("ability", "INT")).lower() + "_score", 10)) if e.get("ability") else 0
            total = max(0, parse_roll(f"{e.get('dice', '1d4')}+{mod}").total)
            new_hp = min(character.max_hp, character.hp + total)
            await repo.update_hp(character.id, new_hp)
            result.hp_restored = new_hp - character.hp
        elif kind == "clear_condition":
            name = str(e.get("condition", "")).strip().lower()
            if name:
                await repo.update_conditions(character.id, [c for c in character.conditions if c.lower() != name])


async def _sync_conditions(db, cfg: dict, state: dict, character) -> None:
    if character is None:
        conditions_now(cfg, state)
        return
    from app.db.repositories.character import CharacterRepository
    want, clear = conditions_now(cfg, state)
    cur = list(character.conditions or [])
    new = [c for c in cur if c not in clear]
    for w in want:
        if w not in new:
            new.append(w)
    if new != cur:
        await CharacterRepository(db).update_conditions(character.id, new)


def ability_lines(cfg: dict | None) -> list[str]:
    """Every fixed line the suit's AI speaks when a function is used, plus the first sentence of each."""
    out: list[str] = []
    for a in (cfg or {}).get("abilities") or []:
        line = str(a.get("ai_line") or a.get("mica") or "").strip()
        if line:
            out.append(line)
            first = re.split(r"(?<=[.!?])\s", line, maxsplit=1)[0].strip()
            if first and first != line:
                out.append(first)
    return out
