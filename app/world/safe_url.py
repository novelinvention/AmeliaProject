"""One shared check for links that come from campaign.yaml and are shown to the player."""

from __future__ import annotations

from urllib.parse import urlparse


def safe_web_url(value) -> str | None:
    """The URL if it is a plain http(s) link, else None (never javascript:, data:, file: ...)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        u = urlparse(value)
    except ValueError:
        return None
    return value if u.scheme in ("http", "https") and u.netloc else None
