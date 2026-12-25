"""Save analysis reports to one HDF5 file and load them back.

A results file holds everything needed to look at a run again without
re-running it: the config (as JSON, so it also records which trace file and
settings produced it) and the result arrays::

    save_report(report, "aes_cpa_results.h5")
    report = load_report("aes_cpa_results.h5")   # a CpaReport again

Layout::

    /                    attrs: format, version, analysis, config (JSON)
    TVLA:   /t_scores    attrs on root: trace_start/end, sample_start/end
            progressive runs also: /progression/t_scores (steps, samples),
            /progression/trace_end (steps,)
    SNR:    /snr/NN (samples,), attrs class_count; root attrs trace/sample_range
    CPA, chosen:
            /bytes/NN/corr_matrix      (guesses, samples)
            /bytes/NN/key_candidates   (guesses,)
            /bytes/NN/partner_samples  (guesses, samples), bivariate CPA only
            root attrs: trace_range, sample_range; chosen also groups (JSON)

Correlation matrices are stored as float32 by default (half the size; far
more precision than a correlation estimate has).
"""

import json
import os
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from scapyter.application.analysis_runner import (
    ChosenReport,
    CpaReport,
    SnrReport,
    TvlaReport,
)
from scapyter.application.config import (
    ChosenConfig,
    ChosenGroup,
    CpaConfig,
    SnrConfig,
    TvlaConfig,
    config_from_json,
)
from scapyter.domain.analysis.correlation.bivariate_cpa import BivariateByteResult
from scapyter.domain.tvla.value_objects import TvlaResult
from scapyter.domain.value_object import CpaByteResult, KeyByteGuesses, Range, RangeParameters

FORMAT = "scapyter-results"
VERSION = 1

Report = TvlaReport | CpaReport | ChosenReport | SnrReport


def save_report(report: Report, path: str | Path, corr_dtype=np.float32) -> Path:
    """Write ``report`` to ``path`` (replacing it) and return the path.

    The file is written next to ``path`` first and moved into place, so an
    interrupted save never leaves a half-written results file behind.
    """
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with h5py.File(tmp, "w") as hf:
            hf.attrs["format"] = FORMAT
            hf.attrs["version"] = VERSION
            hf.attrs["analysis"] = report.config.ANALYSIS
            hf.attrs["config"] = report.config.to_json()
            if isinstance(report, TvlaReport):
                _write_tvla(hf, report)
            elif isinstance(report, SnrReport):
                _write_snr(hf, report)
            elif isinstance(report, (CpaReport, ChosenReport)):
                _write_key_recovery(hf, report, corr_dtype)
            else:
                raise TypeError(f"Cannot save a {type(report).__name__}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_report(path: str | Path) -> Report:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    with h5py.File(path, "r") as hf:
        if hf.attrs.get("format") != FORMAT:
            raise ValueError(f"{path.name} is not a scapyter results file")
        version = int(hf.attrs["version"])
        if version > VERSION:
            raise ValueError(
                f"{path.name} was written by a newer scapyter (results format v{version})"
            )
        config = config_from_json(hf.attrs["config"])
        if isinstance(config, TvlaConfig):
            return _read_tvla(hf, config)
        if isinstance(config, SnrConfig):
            return _read_snr(hf, config)
        if isinstance(config, (CpaConfig, ChosenConfig)):
            return _read_key_recovery(hf, config)
    raise ValueError(f"Cannot load {config.ANALYSIS} results")


def describe_results(path: str | Path) -> dict:
    """Analysis name and config of a results file, without reading the arrays."""
    with h5py.File(Path(path).expanduser(), "r") as hf:
        if hf.attrs.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a scapyter results file")
        return {"analysis": hf.attrs["analysis"], "config": json.loads(hf.attrs["config"])}


# ---------------------------------------------------------------------- #
# TVLA
# ---------------------------------------------------------------------- #
_TVLA_BOUNDS = ("trace_start", "trace_end", "sample_start", "sample_end")


def _write_tvla(hf: h5py.File, report: TvlaReport) -> None:
    result = report.result
    hf.create_dataset("t_scores", data=np.asarray(result.t_scores))
    for name in _TVLA_BOUNDS:
        hf.attrs[name] = int(getattr(result, name))
    if report.progression:
        steps = report.progression
        group = hf.create_group("progression")
        group.create_dataset("trace_end", data=[step.trace_end for step in steps])
        # written step by step, so the steps are never all copied at once
        t_scores = group.create_dataset(
            "t_scores", shape=(len(steps), len(result.t_scores)), dtype=np.float64
        )
        for i, step in enumerate(steps):
            t_scores[i] = step.t_scores


def _read_tvla(hf: h5py.File, config: TvlaConfig) -> TvlaReport:
    result = TvlaResult(
        t_scores=hf["t_scores"][()],
        **{name: int(hf.attrs[name]) for name in _TVLA_BOUNDS},
    )
    progression = ()
    if "progression" in hf:
        group = hf["progression"]
        progression = tuple(
            replace(result, t_scores=group["t_scores"][i], trace_end=int(trace_end))
            for i, trace_end in enumerate(group["trace_end"][()])
        )
    return TvlaReport(config=config, result=result, progression=progression)


# ---------------------------------------------------------------------- #
# SNR
# ---------------------------------------------------------------------- #
def _write_ranges(hf: h5py.File, ranges: RangeParameters) -> None:
    hf.attrs["trace_range"] = ranges.trace_range.as_tuple
    hf.attrs["sample_range"] = ranges.sample_range.as_tuple


def _read_ranges(hf: h5py.File) -> RangeParameters:
    return RangeParameters(
        trace_range=Range(*map(int, hf.attrs["trace_range"])),
        sample_range=Range(*map(int, hf.attrs["sample_range"])),
    )


def _write_snr(hf: h5py.File, report: SnrReport) -> None:
    _write_ranges(hf, report.range_parameters)
    group = hf.create_group("snr")
    for byte, values in report.snr.items():
        dataset = group.create_dataset(f"{byte:02d}", data=np.asarray(values))
        dataset.attrs["byte_index"] = byte
        dataset.attrs["class_count"] = report.class_counts[byte]


def _read_snr(hf: h5py.File, config: SnrConfig) -> SnrReport:
    snr, class_counts = {}, {}
    for name in sorted(hf["snr"]):
        dataset = hf["snr"][name]
        byte = int(dataset.attrs["byte_index"])
        snr[byte] = dataset[()]
        class_counts[byte] = int(dataset.attrs["class_count"])
    return SnrReport(
        config=config, range_parameters=_read_ranges(hf), snr=snr, class_counts=class_counts
    )


# ---------------------------------------------------------------------- #
# CPA and chosen-input attacks
# ---------------------------------------------------------------------- #
def _write_key_recovery(hf: h5py.File, report, corr_dtype) -> None:
    _write_ranges(hf, report.range_parameters)
    if isinstance(report, ChosenReport):
        hf.attrs["groups"] = json.dumps([g.to_dict() for g in report.groups])

    group = hf.create_group("bytes")
    for result in report.results:
        byte = group.create_group(f"{result.byte_index:02d}")
        byte.attrs["byte_index"] = result.byte_index
        byte.create_dataset(
            "key_candidates", data=np.asarray(list(result.key_candidates), dtype=np.uint8)
        )
        corr = np.asarray(result.corr_matrix, dtype=corr_dtype)
        byte.create_dataset(
            "corr_matrix",
            data=corr,
            # one chunk per guess row: reading a few guesses stays cheap
            chunks=(1, corr.shape[1]) if corr.ndim == 2 and corr.size else None,
        )
        if isinstance(result, BivariateByteResult):
            byte.create_dataset("partner_samples", data=result.partner_samples)


def _read_key_recovery(hf: h5py.File, config):
    results = []
    for name in sorted(hf["bytes"]):
        byte = hf["bytes"][name]
        result_class, extra = CpaByteResult, {}
        if "partner_samples" in byte:
            result_class = BivariateByteResult
            extra = {"partner_samples": byte["partner_samples"][()]}
        results.append(
            result_class(
                byte_index=int(byte.attrs["byte_index"]),
                key_candidates=KeyByteGuesses([int(v) for v in byte["key_candidates"][()]]),
                corr_matrix=byte["corr_matrix"][()],
                **extra,
            )
        )
    range_parameters = _read_ranges(hf)
    if isinstance(config, ChosenConfig):
        groups = tuple(ChosenGroup.coerce(g) for g in json.loads(hf.attrs["groups"]))
        return ChosenReport(
            config=config, groups=groups, range_parameters=range_parameters, results=results
        )
    return CpaReport(config=config, range_parameters=range_parameters, results=results)
