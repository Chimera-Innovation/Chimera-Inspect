"""Namespace bridge for the Chimera Inspect app package."""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_APP_ROOT = _PACKAGE_DIR.parent
if str(_APP_ROOT) not in __path__:
    __path__.append(str(_APP_ROOT))
