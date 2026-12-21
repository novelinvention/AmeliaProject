"""Stages 2 to 9 of CAMPAIGN_BUILDER_PLAN.md, for one act: approved brief -> campaigns/<name>/campaign.yaml.

Every stage is saved to _build/<stage>.yaml, can be edited by hand, and is reused on the next run. A stage whose
answer fails the rules is asked again with the reasons; if it still fails the build stops and says why.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import yaml

from app.campaign_loader import story_flow, story_repair
from prompt_loader import load_prompt

from . import assemble as asm
from . import rules

LLM = Callable[[str, float], Any]
STAGES = ("antagonist", "cast", "places", "plot", "scenes")
ATTEMPTS = 3
CRITIC_RETRIES = 2


class BuildError(RuntimeError):
    """The model could not produce a stage that passes."""


def _yaml(data: Any) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)


def brief_text(brief: dict) -> str:
    """The approved story as the model sees it. Act 1 is the one being built."""
    rows = [{"id": i, "name": v.get("name", ""), "text": v.get("text", ""), "from_player": v.get("source") == "yours"}
            for i, v in brief["items"].items()]
    return _yaml(rows) + "\nBuild act 1 only. Later acts are for later: do not resolve the whole story.\n"


def _ask(llm: LLM, stage: str, name: str, check: Callable[[dict], list[str]], values: dict,
         say: Callable[[str], None], temperature: float = 0.7) -> dict:
    feedback, reasons = "", []
    for attempt in range(1, ATTEMPTS + 1):
        prompt = load_prompt(f"campaign_builder/{name}.txt").format(**{**values, "feedback": feedback})
        data = llm(prompt, temperature)
        data = data if isinstance(data, dict) else {}
        reasons = check(data)
        if not reasons:
            return data
        say(f"  {stage}: attempt {attempt} not good enough ({len(reasons)}): {reasons[0]}")
        feedback = ("\nYOUR LAST ANSWER FAILED THESE CHECKS. Fix every one:\n- " + "\n- ".join(reasons)
                    + "\nThe answer was:\n" + _yaml(data) + "\n")
    raise BuildError(f"The {stage} stage still fails after {ATTEMPTS} tries:\n- " + "\n- ".join(reasons))


class Builder:
    def __init__(self, llm: LLM, folder: Path, bestiary: dict, say: Callable[[str], None] = print):
        self.llm, self.folder, self.say = llm, folder, say
        self.bestiary = bestiary
        self.creatures = asm.easy_creatures(bestiary)
        path = folder / "_build" / "brief.yaml"
        if not path.exists():
            raise BuildError("No approved story here. Finish the workshop and say yes first.")
        self.brief = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.plan: dict[str, Any] = {"brief": self.brief}

    def _path(self, stage: str) -> Path:
        return self.folder / "_build" / f"{stage}.yaml"

    def forget(self, from_stage: str) -> None:
        for stage in STAGES[STAGES.index(from_stage):]:
            path = self._path(stage)
            if path.exists():                # kept beside it, in case it was edited by hand
                path.replace(path.with_name(path.name + ".bak"))

    def _stale(self) -> bool:
        """The story was changed and approved again since the stages were written."""
        mark = self.folder / "_build" / "built_from.yaml"
        return mark.exists() and yaml.safe_load(mark.read_text(encoding="utf-8")) != self.brief["items"]

    def _values(self) -> dict:
        v = {"brief": brief_text(self.brief), "creatures": ", ".join(self.creatures)}
        fights = str(self.brief["items"].get("fights", {}).get("text") or "(nothing said)")
        wanted = rules.fights_wanted(self.brief["items"])
        v["fight_rule"] = fights + (f"\nAt least {wanted} beats are fights against enemies (not against a person of "
                                    "the cast)." if wanted else "")
        if "antagonist" in self.plan:
            v["antagonist"] = _yaml(self.plan["antagonist"])
        if "cast" in self.plan:
            v["people"] = _yaml([{k: p.get(k) for k in ("name", "role", "appearance", "purpose", "wants", "voice")
                                  if p.get(k)} for p in self.plan["cast"]["people"]])
        if "places" in self.plan:
            v["places"] = _yaml([{"name": p["name"], "lore": p.get("lore", "")} for p in self.plan["places"]])
        return v

    # -- stages ----------------------------------------------------------
    def antagonist(self) -> dict:
        def check(a: dict) -> list[str]:
            out = [f"give \"{k}\"" for k in ("want", "why", "plan", "if_unopposed", "hidden_truth") if not a.get(k)]
            if len(a.get("endings") or []) < 3:
                out.append("give at least three endings")
            return out
        return _ask(self.llm, "antagonist", "antagonist", check, self._values(), self.say, 0.8)

    def cast(self) -> dict:
        def check(c: dict) -> list[str]:
            c["people"] = [p for p in c.get("people") or [] if isinstance(p, dict)]
            return rules.cast_problems(c["people"])
        cast = _ask(self.llm, "cast", "cast_list", check, self._values(), self.say, 0.8)
        roster = _yaml(cast["people"])
        for i, person in enumerate(cast["people"], 1):
            self.say(f"  cast {i}/{len(cast['people'])}: {person['name']}")

            def whole(p: dict) -> list[str]:
                return [f"give \"{k}\"" for k in ("personality", "wants", "secret", "history", "voice") if not p.get(k)]
            values = {**self._values(), "people": roster, "person": _yaml(person)}
            detail = _ask(self.llm, f"cast ({person['name']})", "person", whole, values, self.say)
            detail.pop("name", None)
            detail.pop("role", None)
            person.update({k: v for k, v in detail.items() if v or k not in person})
        hero = next(p["name"] for p in cast["people"] if p["role"] == "protagonist")
        for p in cast["people"]:
            ties = [t for t in p.get("relationships") or [] if isinstance(t, dict)]
            if p["name"] != hero and not any(rules.find(t.get("npc"), [hero]) for t in ties):
                ties.append({"npc": hero, "description": "They have not met before this story.",
                             "standing": "stranger", "known_before_story": False})
            p["relationships"] = ties
        return cast

    def places(self) -> list[dict]:
        def check(data: dict) -> list[str]:
            data["places"] = [p for p in data.get("places") or [] if isinstance(p, dict)]
            return rules.places_problems(data["places"])
        return _ask(self.llm, "places", "places", check, self._values(), self.say, 0.8)["places"]

    def plot(self) -> dict:
        people, places = self.plan["cast"]["people"], self.plan["places"]

        def check(plot: dict) -> list[str]:
            return rules.plot_problems(plot, people, places, self.creatures) + rules.fight_problems(plot, wanted)
        wanted = rules.fights_wanted(self.brief["items"])
        plot = _ask(self.llm, "plot", "plot", check, self._values(), self.say)
        for _ in range(CRITIC_RETRIES):
            prompt = load_prompt("campaign_builder/critic.txt").format(
                brief=brief_text(self.brief), antagonist=_yaml(self.plan["antagonist"]), plot=_yaml(plot))
            complaints = rules.critic_problems(self.llm(prompt, 0.2))
            if not complaints:
                break
            self.say(f"  plot: the critic wants changes: {complaints[0]}")
            values = self._values()
            revise = ("\nA CRITIC REJECTED THE LAST PLOT:\n- " + "\n- ".join(complaints)
                      + "\nThe plot was:\n" + _yaml(plot) + "\n")

            def again(new: dict, extra: str = revise) -> list[str]:
                return rules.plot_problems(new, people, places, self.creatures) + rules.fight_problems(new, wanted)
            data = self.llm(load_prompt("campaign_builder/plot.txt").format(**values, feedback=revise), 0.7)
            if isinstance(data, dict) and not again(data):
                plot = data
            else:
                self.say("  plot: the rewrite broke a rule; keeping the earlier plot")
                break
        return plot

    def scenes(self) -> list[dict]:
        beats = self.plan["plot"]["beats"]
        out = []
        for n, beat in enumerate(beats, 1):
            self.say(f"  scene {n}/{len(beats)}: {beat.get('title', '')}")
            before = _yaml([f"{b.get('title')}: {b.get('change')}" for b in beats[:n - 1]]) if n > 1 else "(nothing)"

            def check(s: dict, fight: bool = beat["kind"] == "fight") -> list[str]:
                need = ("dm_notes", "situation", "alt", "outcomes") if fight else ("dm_notes",)
                return [f"give \"{k}\"" for k in need if not s.get(k)]
            after = _yaml([f"{b.get('title')}: {b.get('change')}" for b in beats[n:]]) if n < len(beats) else "(nothing)"
            values = {**self._values(), "beat": _yaml(beat), "before": before, "after": after}
            out.append(_ask(self.llm, f"scene {n}", "scene", check, values, self.say))
        return out

    # -- the whole run ---------------------------------------------------
    def run(self, enrich: Callable[[dict], None] | None = None) -> Path:
        if self._stale():
            self.say("The story changed since the last build; starting the stages again.")
            self.forget(STAGES[0])
        (self.folder / "_build" / "built_from.yaml").write_text(_yaml(self.brief["items"]), encoding="utf-8")
        saved = self._path("plot")
        if saved.exists() and rules.fight_problems(yaml.safe_load(saved.read_text(encoding="utf-8")),
                                                   rules.fights_wanted(self.brief["items"])):
            self.say("The saved plot has fewer fights than you asked for; writing the plot and scenes again.")
            self.forget("plot")
        for stage in STAGES:
            path = self._path(stage)
            if path.exists():
                self.say(f"{stage}: using {path.name}")
                self.plan[stage] = yaml.safe_load(path.read_text(encoding="utf-8"))
                continue
            self.say(f"{stage}…")
            self.plan[stage] = getattr(self, stage)()
            path.write_text(_yaml(self.plan[stage]), encoding="utf-8")
        self._check_plan()

        title = str(self.brief["items"].get("title", {}).get("text") or self.folder.name)
        campaign = asm.assemble(title, self.plan, self.bestiary)
        self._write_source()
        if enrich:
            self.say("enrich…")
            enrich(campaign)
        self._gate(campaign)
        target = self.folder / "campaign.yaml"
        if target.exists():
            shutil.copy2(target, target.with_name("campaign.yaml.bak"))
        target.write_text(_yaml(campaign), encoding="utf-8")
        return target

    def _check_plan(self) -> None:
        """A stage file edited by hand has to pass the same rules."""
        reasons = (rules.cast_problems(self.plan["cast"]["people"]) or rules.places_problems(self.plan["places"])
                   or rules.plot_problems(self.plan["plot"], self.plan["cast"]["people"], self.plan["places"],
                                          self.creatures))
        if not reasons and len(self.plan["scenes"]) != len(self.plan["plot"]["beats"]):
            reasons = ["scenes.yaml does not have one scene per beat; rebuild with --from-stage scenes"]
        if reasons:
            raise BuildError("The saved plan no longer passes:\n- " + "\n- ".join(reasons))

    def _write_source(self) -> None:
        """The story bible stands where an import keeps the book, so later passes are grounded in it."""
        folder = self.folder / "_extracts"
        folder.mkdir(exist_ok=True)
        parts = [f"# {stage}\n\n{_yaml(self.plan[stage])}" for stage in ("brief", *STAGES)]
        (folder / "_source_text.txt").write_text("\n\n".join(parts), encoding="utf-8")

    def _gate(self, campaign: dict) -> None:
        for line in story_repair.repair(campaign):
            self.say(f"  repaired: {line}")
        found = story_flow.analyze(campaign)
        for line in found["warnings"]:
            self.say(f"  warning: {line}")
        if found["errors"]:
            raise BuildError("The story cannot be finished as built:\n- " + "\n- ".join(found["errors"]))
