"""Sending notifications, to a fake server on this machine only."""

import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scapyter.gui.notification_settings import NotificationSettings
from scapyter.gui.notifier import (
    NotificationError,
    duration_text,
    notify_run,
    run_message,
    send,
)

TOPIC, TOKEN = "hidden-topic", "tk_hidden"


@pytest.fixture(autouse=True)
def only_this_machine(monkeypatch):
    """No proxy, and any connection to another machine is an error."""
    monkeypatch.setenv("NO_PROXY", "*")
    connect = socket.socket.connect

    def local_only(self, address):
        assert address[0] == "127.0.0.1", f"tried to reach {address}"
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fake.requests.append((self.path, dict(self.headers), body.decode()))
            fake.release.wait(5)
            self.send_response(fake.status)
            if fake.location:
                self.send_header("Location", fake.location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *args):
            pass

    fake = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.requests, fake.status, fake.location = [], 200, None
    fake.release = threading.Event()  # cleared: the server does not answer
    fake.release.set()
    fake.url = f"http://127.0.0.1:{fake.server_port}"
    threading.Thread(target=fake.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield fake
    fake.release.set()
    fake.shutdown()
    fake.server_close()


def settings_for(fake, **changes):
    return NotificationSettings(**{"topic": TOPIC, "server": fake.url, **changes})


@pytest.mark.parametrize(
    "seconds, text",
    [(0, "0 s"), (59.9, "59 s"), (60, "1 min"), (2530, "42 min"), (3599, "59 min"),
     (3600, "1 h 00 min"), (3900, "1 h 05 min"), (90000, "25 h 00 min")],
)
def test_duration(seconds, text):
    assert duration_text(seconds) == text


def test_messages():
    assert run_message("CPA", 2530) == "CPA finished in 42 min"
    assert run_message("TVLA", 3900, failed=True) == "TVLA failed after 1 h 05 min"


def test_what_is_sent(server):
    send(settings_for(server), "CPA finished in 42 min")
    [(path, headers, body)] = server.requests
    assert (path, body) == (f"/{TOPIC}", "CPA finished in 42 min")
    assert (headers["Title"], headers["Cache"]) == ("scapyter", "no")
    assert "Authorization" not in headers
    assert set(headers) == {"Title", "Cache", "Content-Type", "User-Agent", "Host",
                            "Content-Length", "Accept-Encoding", "Connection"}


def test_token_and_server_in_a_subfolder(server):
    send(settings_for(server, token=TOKEN, server=server.url + "/ntfy/"), "x")
    [(path, headers, _)] = server.requests
    assert path == f"/ntfy/{TOPIC}"
    assert headers["Authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize(
    "status, reason",
    [(401, "token"), (403, "token"), (429, "too many"), (404, "HTTP 404"), (500, "HTTP 500")],
)
def test_refused_messages_are_explained(server, status, reason):
    server.status = status
    with pytest.raises(NotificationError, match=reason) as error:
        send(settings_for(server, token=TOKEN), "x")
    assert "hidden" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_are_not_followed(server, status):
    server.status, server.location = status, server.url + "/elsewhere"
    with pytest.raises(NotificationError, match="redirects"):
        send(settings_for(server, token=TOKEN), "x")
    assert [path for path, _, _ in server.requests] == [f"/{TOPIC}"]


def test_unreachable_server():
    with socket.socket() as unused:  # bound but not listening: connections are refused
        unused.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        with pytest.raises(NotificationError, match="could not be reached") as error:
            send(NotificationSettings(TOPIC, url), "x")
    assert "hidden" not in "".join(traceback.format_exception(error.value))


def test_silent_server_times_out(server):
    server.release.clear()
    with pytest.raises(NotificationError, match="in time"):
        send(settings_for(server), "x", timeout=0.2)


def test_run_is_reported_without_waiting_for_the_server(server):
    server.release.clear()
    started = time.monotonic()
    thread = notify_run(settings_for(server), "CPA", 1800)
    assert time.monotonic() - started < 1  # the server holds its answer for 5 s
    assert thread.is_alive() and thread.daemon
    server.release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert [body for _, _, body in server.requests] == ["CPA finished in 30 min"]


def test_off_or_too_short_sends_nothing(server):
    assert notify_run(None, "CPA", 1e6) is None
    assert notify_run(settings_for(server), "CPA", 1799) is None
    assert server.requests == []


def test_a_failure_goes_to_on_error_only(server):
    server.status = 500
    problems = []
    for on_error in (problems.append, None):
        notify_run(settings_for(server), "CPA", 1800, failed=True, on_error=on_error).join(5)
    assert problems == ["the server did not accept the message (HTTP 500)"]
    assert server.requests[0][2] == "CPA failed after 30 min"
