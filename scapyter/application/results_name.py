"""Suggested file names for results, saying what was analysed::

    <trace file>_cpa_SB-f1_block_input_HW_traces0-10000_samples500-2000.h5
    <trace file>_tvla_by-plaintext_traces0-10000_samples0-8000.h5

Ranges are written like in the configs: the end is exclusive.
"""

import re
from pathlib import Path

from scapyter.application.config import (
    AnalysisConfig,
    ChosenConfig,
    CpaConfig,
    SnrConfig,
    TvlaConfig,
    merged_target,
)

# short names of the built-in targets; custom targets use their own name
TARGET_TAGS: dict[str, str] = {
    "SboxOutput": "SB",
    "SboxInput": "XORKEY",
    "InvSboxOutput": "ISB",
    "InvSboxPreviousTraceHD": "ISBprevHD",
    "InverseShiftRowInvSboxOutput": "ISBofISR",
    "ShiftRowsInvSboxXor": "SRxorISB",
    "SboxInputOutputHammingDistance": "SBinoutHD",
    "InvSboxInputOutputHammingDistance": "ISBinoutHD",
    "DecryptLastRoundHD": "LastRoundHD",
    "DecryptRound13HD": "Round13HD",
}
LEAKAGE_TAGS = {"HammingWeight": "HW"}
_MAX_STEM = 100  # file systems allow 255 bytes for the whole name


def _clean(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "x"


def _model(config: AnalysisConfig) -> str:
    """The part of the name that says what was computed."""
    if isinstance(config, (CpaConfig, SnrConfig)):
        target = merged_target(config.target)
        leakage = LEAKAGE_TAGS.get(config.leakage_function, config.leakage_function)
        analysis = config.ANALYSIS
        if isinstance(config, CpaConfig) and config.second_window is not None:
            analysis += "-bivariate"
        elif isinstance(config, CpaConfig) and config.order != 1:
            analysis += f"-order{config.order}"
        return f"{analysis}_{TARGET_TAGS.get(target, target)}-{config.data_source}_{leakage}"
    if isinstance(config, ChosenConfig):
        return f"{config.mode}-{config.data_field}"
    if isinstance(config, TvlaConfig):
        return f"tvla_by-{config.group_field}"
    return config.ANALYSIS


def results_name(config: AnalysisConfig, trace_count: int, sample_count: int) -> str:
    """File name for the results of ``config`` on a file of this size."""
    ranges = config.resolve_ranges(trace_count, sample_count)
    first, last = ranges.trace_range.as_tuple
    if isinstance(config, ChosenConfig) and config.groups:
        first = min(group.trace_range.start for group in config.groups)
        last = max(group.trace_range.end for group in config.groups)
    start, end = ranges.sample_range.as_tuple
    samples = f"{start}-{end}"
    if isinstance(config, CpaConfig) and config.second_window is not None:
        samples += f"x{config.second_window.start}-{config.second_window.end}"
    stem = Path(config.file_path).stem[:_MAX_STEM]
    return f"{stem}_{_clean(_model(config))}_traces{first}-{last}_samples{samples}.h5"


def free_path(path: str | Path) -> Path:
    """``path``, or the first of name_2, name_3, ... that does not exist yet."""
    path = Path(path)
    candidate, n = path, 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate
