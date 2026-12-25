"""Send "analysis finished" messages through an ntfy server.

A message says which analysis ended, how, and how long it took. It never holds
file names, keys, results or error texts. ntfy is asked not to store it, so a
phone that is offline at that moment does not get it.
"""

import http.client
import threading
import urllib.error
import urllib.request
from collections.abc import Callable

from scapyter.gui.notification_settings import NotificationSettings

TIMEOUT_S = 10


class NotificationError(RuntimeError):
    """The message was not accepted. The text names neither topic nor token."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect would pass the token and the topic on to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


def duration_text(seconds: float) -> str:
    """``35`` -> ``"35 s"``, ``2530`` -> ``"42 min"``, ``3900`` -> ``"1 h 05 min"``."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def run_message(analysis: str, seconds: float, failed: bool = False) -> str:
    """``analysis`` is the name of the kind of analysis, e.g. "CPA"."""
    return f"{analysis} {'failed after' if failed else 'finished in'} {duration_text(seconds)}"


def send(settings: NotificationSettings, message: str, timeout: float = TIMEOUT_S) -> None:
    """Send ``message`` and wait for the server. Raises NotificationError."""
    headers = {
        "Title": "scapyter",
        "Cache": "no",  # do not store the message on the server
        "Content-Type": "text/plain; charset=utf-8",
        "User-Agent": "scapyter",
    }
    if settings.token:
        headers["Authorization"] = f"Bearer {settings.token}"
    request = urllib.request.Request(
        f"{settings.server}/{settings.topic}",
        data=message.encode("utf-8"),
        headers=headers,
        method="POST",
    )
    # "from None": the original errors can hold the address, with the topic in it
    try:
        with urllib.request.build_opener(_NoRedirects).open(request, timeout=timeout):
            pass
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise NotificationError(_explain(code)) from None
    except TimeoutError:
        raise NotificationError("the server did not answer in time") from None
    except (OSError, http.client.HTTPException, ValueError):
        raise NotificationError("the server could not be reached") from None


def _explain(code: int) -> str:
    if code in (401, 403):
        return f"the server refused access; check the token and topic (HTTP {code})"
    if code == 429:
        return "too many messages were sent to the server; try again later (HTTP 429)"
    if 300 <= code < 400:
        return f"the server redirects to another address; enter that one instead (HTTP {code})"
    return f"the server did not accept the message (HTTP {code})"


def notify_run(
    settings: NotificationSettings | None,
    analysis: str,
    seconds: float,
    failed: bool = False,
    on_error: Callable[[str], None] | None = None,
) -> threading.Thread | None:
    """Report a run in the background, if notifications are on and it took long
    enough. Returns at once and never raises because of the server; ``on_error``
    gets the reason from the background thread if sending fails."""
    if settings is None or not settings.applies_to(seconds):
        return None
    message = run_message(analysis, seconds, failed)

    def work() -> None:
        try:
            send(settings, message)
        except NotificationError as exc:
            if on_error is not None:
                on_error(str(exc))

    thread = threading.Thread(target=work, name="scapyter-notification", daemon=True)
    thread.start()
    return thread
