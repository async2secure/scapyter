"""Settings for "analysis finished" notifications through ntfy.

Notifications are off unless settings have been saved. They are kept in
``$SCAPYTER_CONFIG_DIR`` (default ``~/.config/scapyter``) in a file only the
user can read, and never in configs, notebooks or results, which are shared.
"""

import json
import math
import os
import re
import secrets
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_SERVER = "https://ntfy.sh"
DEFAULT_MIN_MINUTES = 30.0
_TOPIC = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True)
class NotificationSettings:
    """topic: anyone who knows it can read the messages on a public server, so
    it is treated like a password and, like the token, left out of ``repr``.
    min_minutes: only runs that took at least this long are reported."""

    topic: str = field(repr=False)
    server: str = DEFAULT_SERVER
    token: str = field(default="", repr=False)
    min_minutes: float = DEFAULT_MIN_MINUTES

    def __post_init__(self):
        for name in ("topic", "server", "token"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be text")
            object.__setattr__(self, name, value.strip())
        object.__setattr__(self, "server", self.server.rstrip("/"))

        if not _TOPIC.fullmatch(self.topic):
            raise ValueError("The topic must be 1-64 letters, digits, - or _")
        try:
            url = urlsplit(self.server)
            url.port  # raises for a port that is not a number
        except ValueError:
            raise ValueError("The server address is not valid") from None
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("The server must start with https:// or http://")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("The server must be a plain address; use the token field to log in")
        if any(not 33 <= ord(c) <= 126 for c in self.token):
            raise ValueError("The token must not contain spaces or special characters")
        minutes = self.min_minutes
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
            raise ValueError("The minimum run time must be a number of minutes")
        if not math.isfinite(minutes) or minutes < 0:
            raise ValueError("The minimum run time must be 0 minutes or more")

    def applies_to(self, seconds: float) -> bool:
        """Whether a run of this length is long enough to report."""
        return seconds >= self.min_minutes * 60


def new_topic() -> str:
    """A topic name that can't be guessed."""
    return f"scapyter-{secrets.token_urlsafe(18)}"


def _store() -> Path:
    base = os.environ.get("SCAPYTER_CONFIG_DIR") or Path.home() / ".config" / "scapyter"
    return Path(base) / "notifications.json"


def load_settings() -> NotificationSettings | None:
    """The saved settings; None (off) if there are none or they can't be used."""
    try:
        return NotificationSettings(**json.loads(_store().read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def save_settings(settings: NotificationSettings) -> None:
    """Save the settings, readable by this user only. Raises OSError if it fails,
    leaving earlier settings as they were."""
    store = _store()
    store.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates the file with mode 0600, before anything is written to it
    handle, tmp = tempfile.mkstemp(dir=store.parent, prefix=".notifications-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(asdict(settings), file, indent=2)
        os.replace(tmp, store)
    finally:
        Path(tmp).unlink(missing_ok=True)


def remove_settings() -> None:
    """Delete the saved settings, which turns notifications off."""
    _store().unlink(missing_ok=True)
