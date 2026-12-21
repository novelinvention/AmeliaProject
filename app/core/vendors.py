"""Who counts as a vendor (someone the player may trade with as a storefront).

A person's pockets are not a shop. Everyday belongings (npc_agent's
_ensure_belongings) and combat loot are things you may ask for, steal or be
given; only a character whose class says they sell things is shown to the
player as a storefront. The trading post's shopkeeper is class "Merchant"
(campaign_loader/loader.py); a hand-authored or imported vendor sets one of
the same words as `npc_class`.
"""
from __future__ import annotations

VENDOR_CLASSES = frozenset({"merchant", "shopkeeper", "vendor", "trader", "peddler"})


def is_vendor(npc_class: str | None) -> bool:
    return (npc_class or "").strip().lower() in VENDOR_CLASSES
