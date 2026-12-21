"""Standalone CLI for a report-only proofread run (no remediation), for
anyone who wants to re-check an already-built module.md without a full
re-import.

The actual proofread/remediate logic moved into tools/import_adventure.py
on 2026-08-14 (proofread_module(), _parse_proofread_findings(),
_render_proofread_report(), remediate_proofread_findings(), and friends) so
a normal import run applies fixes automatically instead of leaving a report
for a human to act on by hand. This file is now a thin wrapper reusing those
functions -- report-only by design (no --fix flag), matching what this
script has always been for: a quick standalone check, not the primary path.

Usage:
    python tools/proofread_module.py <campaign_dir> [--model MODEL] [--ollama-url URL]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_adventure  # noqa: E402


def run(campaign_dir: Path, model: str, ollama_url: str) -> Path:
    module_path = campaign_dir / "module.md"
    if not module_path.exists():
        raise SystemExit(f"No module.md found in {campaign_dir} -- run the importer with --export-module first.")

    module_text = module_path.read_text(encoding="utf-8")
    import_adventure.print_step(f"Proofreading {module_path} ({len(module_text):,} chars) against {model}…")

    # Same deterministic pre-pass a full import run gets (see
    # run_proofread_check in import_adventure.py) -- needs the structured
    # campaign.yaml alongside module.md, not just the rendered text, so
    # this only runs when that file is actually present. A standalone
    # report-only run without it just falls back to the LLM scan alone,
    # same as before this pass existed.
    yaml_path = campaign_dir / "campaign.yaml"
    deterministic: list[dict[str, str]] = []
    if yaml_path.exists():
        import yaml
        with open(yaml_path, encoding="utf-8") as f:
            campaign = yaml.safe_load(f) or {}
        deterministic = import_adventure.find_proofread_candidates(campaign)

    scanned = import_adventure.proofread_module(module_text, model, ollama_url)
    findings = import_adventure._merge_proofread_findings(deterministic, scanned)
    import_adventure.print_ok(f"Found {len(findings)} finding(s)")

    report_path = campaign_dir / "_proofread_report.md"
    report_path.write_text(
        import_adventure._render_proofread_report(findings, campaign_dir), encoding="utf-8",
    )
    return report_path


def main() -> None:
    default_url, default_model = import_adventure.read_app_config()

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign_dir", type=Path, help="Campaign directory containing module.md")
    parser.add_argument("--model", "-m", default=default_model, help=f"Ollama model (default: {default_model})")
    parser.add_argument("--ollama-url", default=default_url, help=f"Ollama base URL (default: {default_url})")
    args = parser.parse_args()

    report_path = run(args.campaign_dir, args.model, args.ollama_url)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
