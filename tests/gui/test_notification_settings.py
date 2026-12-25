"""Saving and removing the notification settings. Nothing is sent."""

import json
import os
import stat

import pytest

from scapyter.gui import notification_settings as module
from scapyter.gui.notification_settings import (
    NotificationSettings,
    load_settings,
    new_topic,
    remove_settings,
    save_settings,
)


@pytest.fixture
def store():
    path = module._store()
    assert str(path).startswith(os.environ["SCAPYTER_CONFIG_DIR"])  # never the real one
    return path


def test_off_until_saved(store):
    assert load_settings() is None
    assert not store.exists()


def test_save_load_replace_and_remove(store):
    first = NotificationSettings("my-topic", "https://ntfy.example.org", "tk_secret", 45)
    save_settings(first)
    assert load_settings() == first
    second = NotificationSettings("other")
    save_settings(second)
    assert load_settings() == second
    assert "tk_secret" not in store.read_text()

    remove_settings()
    assert load_settings() is None
    assert list(store.parent.iterdir()) == []  # no copy left behind
    remove_settings()  # nothing to remove: no error


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_only_the_user_can_read_the_file(store):
    store.parent.mkdir(parents=True)
    store.write_text("{}")
    store.chmod(0o644)
    save_settings(NotificationSettings("topic"))
    assert stat.S_IMODE(store.stat().st_mode) == 0o600


def test_failed_save_keeps_the_earlier_settings(store, monkeypatch):
    save_settings(NotificationSettings("before"))

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save_settings(NotificationSettings("after"))
    assert load_settings().topic == "before"
    assert list(store.parent.iterdir()) == [store]


@pytest.mark.parametrize(
    "text", ["", "not json", "[]", "null", "{}", '{"topic": "a b"}', '{"topic": 5}',
             '{"topic": "a", "unknown": 1}', '{"topic": "a", "min_minutes": NaN}']
)
def test_unusable_file_means_off(store, text):
    store.parent.mkdir(parents=True)
    store.write_text(text)
    assert load_settings() is None


def test_defaults_and_clean_up():
    settings = NotificationSettings(" topic ", " https://ntfy.sh/ ")
    assert (settings.topic, settings.server) == ("topic", "https://ntfy.sh")
    assert (settings.min_minutes, settings.token) == (30, "")


@pytest.mark.parametrize(
    "minutes, seconds, expected",
    [(30, 1799.9, False), (30, 1800, True), (0.5, 29, False), (0.5, 30, True), (0, 0, True)],
)
def test_minimum_run_time(minutes, seconds, expected):
    assert NotificationSettings("t", min_minutes=minutes).applies_to(seconds) is expected


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(topic=""), "topic"),
        (dict(topic="a/b"), "topic"),
        (dict(topic="a" * 65), "topic"),
        (dict(server="ntfy.sh"), "server"),
        (dict(server="ftp://ntfy.sh"), "server"),
        (dict(server="https://"), "server"),
        (dict(server="https://host:port"), "server"),
        (dict(server="https://me:pw@ntfy.sh"), "token field"),
        (dict(server="https://ntfy.sh/?auth=x"), "plain address"),
        (dict(token="two words"), "token"),
        (dict(token="a\nb"), "token"),
        (dict(min_minutes=-1), "minimum"),
        (dict(min_minutes=float("nan")), "minimum"),
        (dict(min_minutes=None), "minimum"),
        (dict(min_minutes=True), "minimum"),
    ],
)
def test_invalid_settings_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        NotificationSettings(**{"topic": "topic", **changes})


def test_generated_topics_are_valid_and_differ():
    topics = {new_topic() for _ in range(100)}
    assert len(topics) == 100
    assert all(NotificationSettings(t).topic == t for t in topics)


def test_repr_hides_topic_and_token():
    text = repr(NotificationSettings("hidden-topic", token="tk_hidden"))
    assert "hidden" not in text


def test_file_holds_only_the_settings(store):
    save_settings(NotificationSettings("topic"))
    assert set(json.loads(store.read_text())) == {"topic", "server", "token", "min_minutes"}
