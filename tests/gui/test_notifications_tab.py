"""The Notifications tab, and which runs are reported. Nothing is really sent."""

import asyncio

import pytest

pytest.importorskip("panel")

from scapyter.domain.progress import AnalysisCancelled
from scapyter.gui import app as app_module
from scapyter.gui import notifications_tab as tab_module
from scapyter.gui.app import DISPLAY_NAMES, ScapyterApp
from scapyter.gui.notification_settings import (
    NotificationSettings,
    load_settings,
    save_settings,
)
from scapyter.gui.notifications_tab import NotificationsTab
from scapyter.gui.notifier import NotificationError


@pytest.fixture
def sent(monkeypatch):
    """Records what would be sent by the test button."""
    calls = []
    monkeypatch.setattr(tab_module, "send", lambda settings, text: calls.append((settings, text)))
    return calls


@pytest.fixture
def reported(monkeypatch):
    """Records the runs handed to the notifier: (settings, name, seconds, failed, on_error)."""
    calls = []
    monkeypatch.setattr(app_module, "notify_run", lambda *args: calls.append(args))
    return calls


def test_off_by_default():
    tab = NotificationsTab()
    tab.__panel__()
    assert "**off**" in tab.status.object
    assert tab.remove.disabled
    assert (tab.topic.value, tab.server.value) == ("", "https://ntfy.sh")
    assert tab.min_minutes.value == 30


def test_generate_save_and_remove():
    tab = NotificationsTab()
    tab._on_generate()
    assert load_settings() is None  # not before Save
    tab.min_minutes.value = 45
    tab._on_save()
    assert load_settings() == NotificationSettings(tab.topic.value, min_minutes=45)
    assert "**on**" in tab.status.object and "45 minutes" in tab.status.object

    reopened = NotificationsTab()
    assert reopened.topic.value == tab.topic.value
    reopened._on_remove()
    assert load_settings() is None
    assert reopened.topic.value == "" and reopened.remove.disabled
    assert "**off**" in reopened.status.object


def test_invalid_settings_are_not_saved():
    tab = NotificationsTab()
    tab._on_save()
    assert load_settings() is None
    assert tab.message.alert_type == "danger" and "topic" in tab.message.object


def test_saved_token_is_kept_but_not_shown():
    save_settings(NotificationSettings("topic", "https://a.example", "tk_secret"))
    tab = NotificationsTab()
    assert tab.token.value == "" and "keep" in tab.token.placeholder
    tab.min_minutes.value = 5
    tab._on_save()
    assert load_settings().token == "tk_secret"


def test_saved_token_is_not_sent_to_another_server(sent):
    save_settings(NotificationSettings("topic", "https://a.example", "tk_secret"))
    tab = NotificationsTab()
    tab.server.value = "https://b.example"
    asyncio.run(tab._on_test())
    assert sent[0][0].token == ""
    tab._on_save()
    assert load_settings().token == ""


@pytest.mark.parametrize(
    "server, kind",
    [("http://ntfy.example", "warning"), ("http://localhost:8080", "success"),
     ("https://ntfy.example", "success")],
)
def test_warns_about_a_server_without_https(server, kind):
    tab = NotificationsTab()
    tab.topic.value, tab.server.value = "topic", server
    tab._on_save()
    assert tab.message.alert_type == kind


def test_send_test_uses_the_form_without_saving(sent):
    tab = NotificationsTab()
    tab.topic.value = "topic"
    asyncio.run(tab._on_test())
    assert sent == [(NotificationSettings("topic"), tab_module.TEST_MESSAGE)]
    assert tab.message.alert_type == "success" and not tab.test.disabled
    assert load_settings() is None


def test_failed_test_says_why(monkeypatch):
    def refuse(*args):
        raise NotificationError("the server could not be reached")

    monkeypatch.setattr(tab_module, "send", refuse)
    tab = NotificationsTab()
    tab.topic.value = "topic"
    asyncio.run(tab._on_test())
    assert "could not be reached" in tab.message.object and not tab.test.disabled


def job_tab():
    return ScapyterApp().cpa


def test_finished_and_failed_runs_are_reported(reported):
    settings = NotificationSettings("topic")
    save_settings(settings)
    tab = job_tab()
    results = []

    def fail(on_progress):
        raise ValueError("secret-file.h5 is broken")

    asyncio.run(tab.run_job("Running", lambda on_progress: 7, results.append))
    asyncio.run(tab.run_job("Running", fail, results.append, "Spectrum"))
    assert results == [7]
    assert [(c[0], c[1], c[3]) for c in reported] == [
        (settings, "CPA", False), (settings, "Spectrum", True)
    ]
    assert "secret-file.h5" in tab.message.object  # on the page, but not reported
    assert "secret" not in repr(reported)


def test_cancelled_run_is_not_reported(reported):
    def cancel(on_progress):
        raise AnalysisCancelled()

    tab = job_tab()
    asyncio.run(tab.run_job("Running", cancel, None))
    assert reported == [] and tab.message.object == "Cancelled."


def test_settings_saved_during_the_run_count(reported):
    def job(on_progress):
        save_settings(NotificationSettings("late"))

    asyncio.run(job_tab().run_job("Running", job, lambda result: None))
    assert reported[0][0].topic == "late"


def test_unsent_notification_is_a_note_until_the_next_run(reported):
    tab = job_tab()
    asyncio.run(tab.run_job("Running", lambda p: 1, lambda r: tab._show_message("ok", "success")))
    reported[0][4]("the server could not be reached")
    assert tab.notification_note.visible
    assert "could not be reached" in tab.notification_note.object
    assert tab.message.object == "ok"  # the result message stays
    asyncio.run(tab.run_job("Running", lambda p: 1, lambda r: None))
    assert not tab.notification_note.visible


def test_every_tab_with_runs_has_a_name_and_shows_the_note():
    app = ScapyterApp()
    app.__panel__()
    tabs = [app.tvla, app.snr, app.cpa, app.chosen, app.resync, app.elastic, app.slice,
            app.frequency]
    assert sorted(t.analysis_name for t in tabs) == sorted(DISPLAY_NAMES)
    for tab in tabs:
        assert tab.display_name
        assert tab.notification_note in tab.__panel__().select(), tab.analysis_name
