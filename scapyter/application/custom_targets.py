"""Targets written by the user (e.g. in the GUI) rather than shipped with scapyter.

A definition is Python source with exactly one ``Target`` subclass, e.g.::

    class Output(Target):
        \"\"\"PT ^ KEY\"\"\"

        def calculate(self, known_data, byte_location, key_guess, meta=None):
            return known_data[:, byte_location] ^ key_guess

It runs with the names in ``PRELUDE`` already imported (numpy as ``np``,
``Target``, ``SBOX``/``INV_SBOX`` and the AES round helpers). Defining it
checks it on random bytes, then adds the class to ``TARGETS`` so every
analysis can use it by name. The class docstring's first line, if any, is
shown next to the name in target lists.

Definitions are kept in ``$SCAPYTER_CONFIG_DIR/custom_targets.json``
(default ``~/.config/scapyter``) and defined again at the next start.

The source is run as ordinary Python, with the same rights as the program:
only define targets you wrote or trust.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scapyter.application.config import KEYED_TARGETS, TARGET_FORMULAS, TARGETS
from scapyter.domain.targets.targets import Target

# What a definition can use without importing it; also the notebook preamble.
PRELUDE = """\
import numpy as np

from scapyter.domain.targets.constants.sbox_values import INV_SBOX, SBOX
from scapyter.domain.targets.targets import Target
from scapyter.domain.targets.utils import (
    inverse_mix_columns,
    inverse_shift_rows,
    mix_columns,
    shift_rows,
)
"""

TEMPLATE = '''\
class MyTarget(Target):
    """PT ^ KEY"""

    def calculate(self, known_data, byte_location, key_guess, meta=None):
        # known_data: (traces, 16) uint8 rows of the known data field
        # return one byte value (0-255) per trace
        return known_data[:, byte_location] ^ key_guess
'''

BUILTIN_TARGETS = frozenset(TARGETS) | frozenset(KEYED_TARGETS)
TEST_ROWS = 64


@dataclass(frozen=True)
class CustomTarget:
    name: str
    source: str
    target_class: type

    @property
    def formula(self) -> str:
        doc = (self.target_class.__doc__ or "").strip()
        return doc.splitlines()[0].strip() if doc else ""


_CUSTOM: dict[str, CustomTarget] = {}
# saved definitions that no longer load, kept in the store so none is lost
_BROKEN: list[dict] = []


def custom_targets() -> dict[str, CustomTarget]:
    """The defined custom targets, by name."""
    return dict(_CUSTOM)


def is_custom(name: str) -> bool:
    return name in _CUSTOM


def compile_target(source: str) -> CustomTarget:
    """Run ``source`` and check its one Target subclass, without registering it."""
    if not source or not source.strip():
        raise ValueError("Write a class that subclasses Target.")
    namespace: dict = {"__name__": "scapyter_custom_target"}
    exec(PRELUDE, namespace)
    preset = {name: value for name, value in namespace.items()}
    try:
        code = compile(source, "<custom target>", "exec")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error on line {exc.lineno}: {exc.msg}") from None
    try:
        exec(code, namespace)
    except Exception as exc:
        raise ValueError(f"Running the code failed: {type(exc).__name__}: {exc}") from None

    classes = [
        value
        for name, value in namespace.items()
        if isinstance(value, type)
        and issubclass(value, Target)
        and value is not Target
        and preset.get(name) is not value
    ]
    if len(classes) != 1:
        found = ", ".join(c.__name__ for c in classes) or "none"
        raise ValueError(f"Define exactly one subclass of Target (found: {found}).")
    target_class = classes[0]
    name = target_class.__name__
    if name in BUILTIN_TARGETS:
        raise ValueError(f"{name} is a built-in target; give your class another name.")
    _check(target_class)
    return CustomTarget(name, source, target_class)


def _check(target_class: type) -> None:
    """Run the target on random bytes, as an analysis would."""
    try:
        target = target_class()
    except Exception as exc:
        raise ValueError(
            f"{target_class.__name__}() failed ({type(exc).__name__}: {exc}); "
            "a target must be created without arguments."
        ) from None
    rng = np.random.default_rng(0)
    shape = (TEST_ROWS, 16, 2) if target_class.uses_previous_trace else (TEST_ROWS, 16)
    known_data = rng.integers(0, 256, shape, dtype=np.uint8)
    for byte_location in (0, 15):
        for key_guess in (0x00, 0x2B, 0xFF):
            try:
                values = np.asarray(
                    target.calculate(
                        known_data=known_data, byte_location=byte_location, key_guess=key_guess
                    )
                )
            except Exception as exc:
                raise ValueError(
                    f"calculate(byte_location={byte_location}, key_guess=0x{key_guess:02X}) "
                    f"failed on test data: {type(exc).__name__}: {exc}"
                ) from None
            if values.shape != (TEST_ROWS,):
                raise ValueError(
                    f"calculate must return one value per trace: got shape {values.shape} "
                    f"for {TEST_ROWS} traces."
                )
            if not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"calculate must return integers, got {values.dtype}.")
            if values.min() < 0 or values.max() > 255:
                raise ValueError(
                    f"calculate must return byte values 0-255, got {values.min()}..{values.max()}."
                )


def define_target(source: str, save: bool = True) -> CustomTarget:
    """Check ``source`` and make its target available to every analysis.

    A target of the same name is replaced.
    """
    custom = compile_target(source)
    _register(custom)
    if save:
        _save()
    return custom


def remove_target(name: str, save: bool = True) -> None:
    if name not in _CUSTOM:
        raise ValueError(f"{name} is not a custom target.")
    del _CUSTOM[name]
    TARGETS.pop(name, None)
    TARGET_FORMULAS.pop(name, None)
    if save:
        _save()


def _register(custom: CustomTarget) -> None:
    _CUSTOM[custom.name] = custom
    TARGETS[custom.name] = custom.target_class
    if custom.formula:
        TARGET_FORMULAS[custom.name] = custom.formula
    else:
        TARGET_FORMULAS.pop(custom.name, None)


def definition_source(name: str) -> str | None:
    """Stand-alone Python defining target ``name`` (prelude + source), if custom."""
    custom = _CUSTOM.get(name)
    if custom is None:
        return None
    return PRELUDE + "\n\n" + custom.source.strip() + "\n"


# ---------------------------------------------------------------------- #
# Kept between sessions
# ---------------------------------------------------------------------- #
def _store() -> Path:
    base = os.environ.get("SCAPYTER_CONFIG_DIR") or Path.home() / ".config" / "scapyter"
    return Path(base) / "custom_targets.json"


def _save() -> None:
    entries = [{"name": c.name, "source": c.source} for c in _CUSTOM.values()]
    entries += [e for e in _BROKEN if e.get("name") not in _CUSTOM]
    try:
        store = _store()
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(entries, indent=2))
    except OSError:
        pass


def load_saved() -> list[str]:
    """Define the saved targets again. Returns a message per one that failed."""
    try:
        entries = json.loads(_store().read_text())
    except (OSError, ValueError):
        return []
    problems = []
    _BROKEN.clear()
    for entry in entries if isinstance(entries, list) else []:
        source = entry.get("source", "") if isinstance(entry, dict) else ""
        try:
            define_target(source, save=False)
        except ValueError as exc:
            name = entry.get("name", "?") if isinstance(entry, dict) else "?"
            problems.append(f"{name}: {exc}")
            if isinstance(entry, dict):
                _BROKEN.append(entry)
    return problems
