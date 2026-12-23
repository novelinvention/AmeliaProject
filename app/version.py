"""The engine's version and its creator. To change the version, edit the VERSION file in the top folder: the page,
the API and the installation check all read it from there.

Amelia Project, created by Michael Niles (GitHub: novelinvention), 2026. Copyright (c) 2026 Michael Niles. All rights reserved.
Use of this code, in whole or in part, requires attribution: see ATTRIBUTION.md.
"""
from pathlib import Path

try:
    VERSION = (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip() or "unknown"
except OSError:
    VERSION = "unknown"
STAGE = "technology preview"
LABEL = f"{VERSION} {STAGE}"
AUTHOR = "Michael Niles"
COPYRIGHT = "Copyright (c) 2026 Michael Niles. All rights reserved."
ATTRIBUTION = ("Created by Michael Niles. Use of this code, in whole or in part, requires attribution "
               "to Michael Niles and the Amelia Project (see ATTRIBUTION.md).")
