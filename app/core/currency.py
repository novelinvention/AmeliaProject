"""Player-facing currency denomination labels.

Currency is stored and computed internally as the 5e set -- cp/sp/ep/gp/pp
(see app/core/rules.py). Only the *labels* shown to the player change with
genre: a non-fantasy campaign (modern, sci-fi, horror, ...) has no "gold
pieces", so its denominations are relabelled as plain decimal place
values. The 5e rates line up for this: 10cp = 1sp, 10sp = 1gp, 10gp = 1pp.
"""

from __future__ import annotations

_FANTASY_LABELS = {"cp": "cp", "sp": "sp", "ep": "ep", "gp": "gp", "pp": "pp"}
_NUMERIC_LABELS = {
    "cp": "singles",
    "sp": "tens",
    "ep": "fifties",
    "gp": "hundred",
    "pp": "grand",
}
_DENOM_ORDER = ("pp", "gp", "ep", "sp", "cp")


def currency_labels(genre: str | None) -> dict[str, str]:
    """The pp/gp/ep/sp/cp -> display-label map for a campaign's genre.
    Fantasy (and any unrecognised genre) keeps the raw abbreviations."""
    fantasy = (genre or "fantasy").strip().lower() in ("fantasy", "historical", "childrens")     # all deal in coins
    return dict(_FANTASY_LABELS if fantasy else _NUMERIC_LABELS)


def format_currency(currency: dict, labels: dict[str, str] | None = None,
                    *, zero: bool = True) -> str:
    """Render a denomination dict highest-first, dropping empties:
    "3pp 5gp" (fantasy) / "3 grand 5 hundred" (numeric labels).
    `zero=True` returns "0cp" / "0 singles" for an empty purse."""
    labels = labels or _FANTASY_LABELS
    sep = "" if labels.get("pp") == "pp" else " "
    parts = [
        f"{n}{sep}{labels.get(k, k)}"
        for k in _DENOM_ORDER
        if (n := int(currency.get(k, 0) or 0))
    ]
    if parts:
        return " ".join(parts)
    return f"0{sep}{labels.get('cp', 'cp')}" if zero else ""
