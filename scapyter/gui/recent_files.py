"""Remember recently opened trace files between GUI sessions.

Stored as JSON in ``$SCAPYTER_CONFIG_DIR`` (default ``~/.config/scapyter``).
Failing to read or write the list never breaks the GUI.
"""

import json
import os
from pathlib import Path

MAX_RECENT = 10


def _store() -> Path:
    base = os.environ.get("SCAPYTER_CONFIG_DIR") or Path.home() / ".config" / "scapyter"
    return Path(base) / "recent_files.json"


def load_recent() -> list[str]:
    """Recent files that still exist, newest first."""
    try:
        paths = json.loads(_store().read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(paths, list):
        return []
    return [p for p in paths if isinstance(p, str) and Path(p).is_file()]


def add_recent(path: str) -> list[str]:
    """Move ``path`` to the front of the list and save it."""
    path = str(Path(path).resolve())
    paths = [path] + [p for p in load_recent() if p != path]
    paths = paths[:MAX_RECENT]
    try:
        store = _store()
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(paths, indent=2))
    except OSError:
        pass
    return paths
