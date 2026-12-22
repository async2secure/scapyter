"""The desktop's own open/save file dialog, for a GUI served on this machine.

The GUI runs in a browser, but its server runs on the user's computer and
works with paths there (results files are too large to upload). A browser
file picker gives file contents, never a path, so the server opens the
desktop's dialog itself: zenity (GNOME), kdialog (KDE), or Tk as a
fallback, each in a subprocess so the GUI stays responsive meanwhile.

``available()`` is False when there is no desktop to show it on (no
display, e.g. a remote or headless server) or when
``SCAPYTER_NATIVE_DIALOGS=0``; callers then fall back to the in-app browser.
"""

import asyncio
import os
import shutil
import sys
from pathlib import Path

# (label, glob patterns) offered in the dialog's file-type list
FileTypes = list[tuple[str, list[str]]]

_TK_SCRIPT = r"""
import sys, tkinter
from tkinter import filedialog
mode, title, folder, name = sys.argv[1:5]
types = [(sys.argv[i], sys.argv[i + 1]) for i in range(5, len(sys.argv), 2)]
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
ask = filedialog.asksaveasfilename if mode == "save" else filedialog.askopenfilename
kwargs = dict(parent=root, title=title, initialdir=folder, filetypes=types or [("All files", "*")])
if mode == "save":
    kwargs["initialfile"] = name
path = ask(**kwargs)
print(path or "", end="")
"""


class NoNativeDialog(RuntimeError):
    """No desktop dialog can be shown here."""


def _has_display() -> bool:
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _has_tk() -> bool:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    return True


def available() -> bool:
    if os.environ.get("SCAPYTER_NATIVE_DIALOGS", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not _has_display():
        return False
    return bool(shutil.which("zenity") or shutil.which("kdialog") or _has_tk())


def dialog_command(
    mode: str, title: str, start: Path, file_types: FileTypes
) -> list[str]:
    """The command that shows the dialog and prints the chosen path."""
    if mode not in ("open", "save"):
        raise ValueError("mode must be 'open' or 'save'")
    start = Path(start).expanduser()
    folder = start if start.is_dir() else start.parent
    name = "" if start.is_dir() else start.name

    if sys.platform.startswith("linux") and shutil.which("zenity"):
        command = ["zenity", "--file-selection", f"--title={title}"]
        command.append(f"--filename={folder / name}" if name else f"--filename={folder}/")
        if mode == "save":
            command.append("--save")  # the dialog itself asks before overwriting
        for label, patterns in file_types:
            command.append(f"--file-filter={label} | {' '.join(patterns)}")
        return command
    if sys.platform.startswith("linux") and shutil.which("kdialog"):
        filters = "\n".join(f"{' '.join(p)}|{label}" for label, p in file_types)
        flag = "--getsavefilename" if mode == "save" else "--getopenfilename"
        return ["kdialog", "--title", title, flag, str(folder / name), filters]
    tk_types = [x for label, patterns in file_types for x in (label, " ".join(patterns))]
    return [sys.executable, "-c", _TK_SCRIPT, mode, title, str(folder), name, *tk_types]


async def choose_file(
    mode: str = "open",
    *,
    title: str = "Choose a file",
    start: str | Path = ".",
    file_types: FileTypes = (),
) -> str | None:
    """Show the dialog; the chosen path, or None if the user cancelled.

    Raises NoNativeDialog when no dialog can be shown here.
    """
    if not available():
        raise NoNativeDialog("No desktop file dialog is available here.")
    command = dialog_command(mode, title, Path(start), list(file_types))
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise NoNativeDialog(f"Could not open the file dialog: {exc}") from None
    stdout, stderr = await process.communicate()
    path = stdout.decode(errors="replace").strip()
    if process.returncode not in (0, 1):  # zenity/kdialog: 1 = cancelled
        message = stderr.decode(errors="replace").strip().splitlines()
        raise NoNativeDialog(
            "The file dialog failed" + (f": {message[-1]}" if message else ".")
        )
    return path or None
