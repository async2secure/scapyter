"""The Notifications tab: set up, test, save and remove ntfy notifications."""

import asyncio
from urllib.parse import urlsplit

import panel as pn

from scapyter.gui.notification_settings import (
    DEFAULT_MIN_MINUTES,
    DEFAULT_SERVER,
    NotificationSettings,
    load_settings,
    new_topic,
    remove_settings,
    save_settings,
)
from scapyter.gui.notifier import NotificationError, send

TEST_MESSAGE = "Test: notifications work"
HELP = """
Get a message on your phone when a long run finishes or fails, through the free
[ntfy](https://ntfy.sh) app.

1. Press **Generate** for a topic name, and subscribe to that topic in the ntfy app.
2. Press **Send test**. If it arrives, press **Save**.

**Privacy:** a message only says something like "CPA finished in 42 min". File names,
keys and results are never sent. On a public server, anyone who knows the topic can
read its messages, so keep it secret. The server also sees your IP address and when
your runs end. For confidential work use your own server, or leave this off.
"""


class NotificationsTab(pn.viewable.Viewer):
    def __init__(self, **params):
        super().__init__(**params)
        self.topic = pn.widgets.TextInput(
            label="Topic", placeholder="press Generate", width=330
        )
        self.generate = pn.widgets.Button(label="Generate", width=100, align="end")
        self.server = pn.widgets.TextInput(label="Server", width=330)
        self.token = pn.widgets.PasswordInput(
            label="Access token (optional)", width=330,
            description="Only for servers that need a login",
        )
        self.min_minutes = pn.widgets.FloatInput(
            label="Only runs of at least (minutes)", start=0, step=5, width=220
        )
        self.save = pn.widgets.Button(label="Save", color="primary", width=100)
        self.test = pn.widgets.Button(label="Send test", width=110)
        self.remove = pn.widgets.Button(
            label="Remove", width=100,
            description="Turn notifications off and delete the saved settings",
        )
        self.status = pn.pane.Markdown()
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")
        self.generate.on_click(self._on_generate)
        self.save.on_click(self._on_save)
        self.test.on_click(self._on_test)
        self.remove.on_click(self._on_remove)
        self._fill()

    def _fill(self) -> None:
        """Show the saved settings, or the defaults if there are none."""
        saved = load_settings()
        self.topic.value = saved.topic if saved else ""
        self.server.value = saved.server if saved else DEFAULT_SERVER
        self.min_minutes.value = saved.min_minutes if saved else DEFAULT_MIN_MINUTES
        # the saved token stays out of the page
        self.token.value = ""
        self.token.placeholder = "saved; leave empty to keep it" if saved and saved.token else ""
        self.remove.disabled = saved is None
        self.status.object = (
            f"Notifications are **on** for runs of at least {saved.min_minutes:g} minutes."
            if saved
            else "Notifications are **off**."
        )

    def settings(self) -> NotificationSettings:
        """The settings in the form. An empty token means the saved one, but only
        for the server it was saved for. Raises ValueError."""
        form = NotificationSettings(
            self.topic.value, self.server.value, self.token.value, self.min_minutes.value
        )
        saved = load_settings()
        if form.token or saved is None or saved.server != form.server:
            return form
        return NotificationSettings(form.topic, form.server, saved.token, form.min_minutes)

    def _show(self, text: str, kind: str) -> None:
        self.message.object = text
        self.message.alert_type = kind
        self.message.visible = True

    def _on_generate(self, event=None) -> None:
        self.topic.value = new_topic()
        self._show("Subscribe to this topic in the ntfy app, then send a test and save.", "info")

    def _on_save(self, event=None) -> None:
        try:
            settings = self.settings()
            save_settings(settings)
        except ValueError as exc:
            self._show(f"Not saved: {exc}.", "danger")
            return
        except OSError as exc:
            self._show(f"Could not save the settings: {exc.strerror}.", "danger")
            return
        self._fill()
        url = urlsplit(settings.server)
        if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            self._show(
                "Saved. This server is used without https, so others on the network "
                "can read the topic, the token and the messages.",
                "warning",
            )
        else:
            self._show("Saved.", "success")

    async def _on_test(self, event=None) -> None:
        try:
            settings = self.settings()
        except ValueError as exc:
            self._show(f"Not sent: {exc}.", "danger")
            return
        self.test.disabled = True
        self._show("Sending…", "info")
        try:
            await asyncio.to_thread(send, settings, TEST_MESSAGE)
        except NotificationError as exc:
            self._show(f"Not sent: {exc}.", "danger")
        else:
            self._show(
                "The server accepted the test. If your phone does not show it, check the "
                "topic and server in the ntfy app.",
                "success",
            )
        finally:
            self.test.disabled = False

    def _on_remove(self, event=None) -> None:
        try:
            remove_settings()
        except OSError as exc:
            self._show(f"Could not remove the settings: {exc.strerror}.", "danger")
            return
        self._fill()
        self._show("Removed. Nothing will be sent.", "success")

    def __panel__(self):
        return pn.Column(
            pn.pane.Markdown(HELP),
            self.status,
            pn.Row(self.topic, self.generate),
            self.server,
            self.token,
            self.min_minutes,
            pn.Row(self.save, self.test, self.remove),
            self.message,
            sizing_mode="stretch_width",
        )
