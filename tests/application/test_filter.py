from dataclasses import replace

import h5py
import numpy as np
import pytest

pytest.importorskip("scipy")

from scapyter.application.analysis_runner import (
    FILTER_ATTR,
    compute_spectrum,
    estimate_memory,
    preview_filter,
    run_filter,
    run_resync,
    trace_spectrogram,
)
from scapyter.application.config import FilterConfig, ResyncConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.resync_alignment import open_project_file
from scapyter.infrastructure.h5.trace_scaling import TraceScaling
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.conftest import JITTER_WINDOW

FS = 50e6
LOW, HIGH = 1e6, 15e6  # tones in every trace


def quiet(done, total):
    pass


@pytest.fixture(scope="module")
def tone_file(tmp_path_factory):
    """Raw int16 traces: a low and a high tone plus noise, 50 MS/s."""
    rng = np.random.default_rng(3)
    n, samples = 120, 2000
    t = np.arange(samples) / FS
    volts = np.sin(2 * np.pi * LOW * t) + 0.5 * np.sin(2 * np.pi * HIGH * t)
    volts = volts + 0.05 * rng.normal(size=(n, samples))
    scaling = TraceScaling(gain=0.001, offset=0.0)
    codes = np.round(volts / 0.001).astype(np.int16)
    plaintext = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    path = tmp_path_factory.mktemp("tones") / "tones.h5"
    writer = H5ProjectFileWriter(str(path), n, scaling=scaling, horiz_interval=1 / FS)
    writer.save_batch(Batch(range(n), codes, {"plaintext": plaintext}))
    return str(path), plaintext


def lowpass(path, tmp_path, name="filtered.h5", **kwargs):
    kwargs.setdefault("output_path", str(tmp_path / name))
    return FilterConfig(
        file_path=path, kind="lowpass", cutoff=5e6, sample_rate=FS, batch_size=50, **kwargs
    )


def read_all(path):
    with open_project_file(path) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
        return batch.traces, batch.metadata, reader.horiz_interval


def test_config_round_trips_and_validates():
    config = FilterConfig(
        file_path="/data/a.h5", kind="bandpass", cutoff=1e6, cutoff_high=5e6, sample_rate=FS
    )
    assert config_from_json(config.to_json()) == config
    assert config.resolved_output_path == "/data/a_filtered.h5"
    assert FilterConfig(file_path="/d/a.resync.h5").resolved_output_path == "/d/a_resync_filtered.h5"
    assert config.filter_spec.edges == [1e6, 5e6]

    with pytest.raises(ValueError, match="Nyquist"):
        FilterConfig(file_path="a.h5", cutoff=30e6, sample_rate=FS)
    with pytest.raises(ValueError, match="needs cutoff_high"):
        FilterConfig(file_path="a.h5", kind="bandstop")
    with pytest.raises(ValueError, match="differ"):
        FilterConfig(file_path="/d/a.h5", output_path="/d/a.h5")


def test_filtered_file_keeps_metadata_and_removes_the_high_tone(tone_file, tmp_path):
    path, plaintext = tone_file
    config = lowpass(path, tmp_path, trace_range=(10, 110), sample_range=(100, 1900))
    report = run_filter(config, on_progress=quiet)
    assert report.trace_count == 100

    traces, metadata, interval = read_all(report.output_path)
    original, _, _ = read_all(path)
    assert traces.dtype == np.float32 and traces.shape == (100, 1800)
    assert interval == pytest.approx(1 / FS)
    np.testing.assert_array_equal(metadata["plaintext"], plaintext[10:110])
    expected = config.filter_spec.apply(original[10:110, 100:1900])
    np.testing.assert_allclose(traces, expected, atol=1e-5)

    freqs, _ = np.fft.rfftfreq(1800, 1 / FS), None
    power = np.abs(np.fft.rfft(traces, axis=1)).mean(axis=0)
    before = np.abs(np.fft.rfft(original[10:110, 100:1900], axis=1)).mean(axis=0)
    high = np.argmin(np.abs(freqs - HIGH))
    low = np.argmin(np.abs(freqs - LOW))
    assert power[high] < before[high] / 100
    assert power[low] == pytest.approx(before[low], rel=0.05)
    with h5py.File(report.output_path) as hf:
        assert config_from_json(hf.attrs[FILTER_ATTR]) == config


def test_cancel_leaves_no_output(tone_file, tmp_path):
    path, _ = tone_file

    def cancel(done, total):
        if done / total > 0.5:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        run_filter(lowpass(path, tmp_path), on_progress=cancel)
    assert list(tmp_path.iterdir()) == []


def test_spectrum_before_and_after(tone_file):
    path, _ = tone_file
    spec = FilterConfig(file_path=path, kind="highpass", cutoff=5e6, sample_rate=FS).filter_spec
    progress = []
    result = compute_spectrum(
        path, Range(0, 60), Range(0, 2000), FS, filter_spec=spec, batch_size=25,
        on_progress=lambda done, total: progress.append(done / total),
    )
    assert result.trace_count == 60 and progress[-1] == 1
    peak = result.freqs[np.argmax(result.power)]
    assert peak == pytest.approx(LOW, abs=FS / 2000)
    assert result.freqs[np.argmax(result.filtered)] == pytest.approx(HIGH, abs=FS / 2000)

    plain = compute_spectrum(path, Range(0, 10), Range(0, 2000), FS, segment=256)
    assert plain.filtered is None and len(plain.freqs) == 129
    with pytest.raises(ValueError, match="outside"):
        compute_spectrum(path, Range(0, 10), Range(0, 5000), FS)


def test_preview_and_spectrogram_write_nothing(tone_file, tmp_path):
    path, _ = tone_file
    config = lowpass(path, tmp_path, sample_range=(0, 500))
    preview = preview_filter(config, first=5, count=10)
    assert preview.indices == list(range(5, 15))
    assert preview.before.shape == preview.after.shape == (10, 500)
    assert np.std(preview.after - preview.before) > 0.1

    result = trace_spectrogram(path, 3, Range(200, 1800), FS, segment=128)
    assert result.power.shape == (65, len(result.samples))
    assert 200 <= result.samples[0] and result.samples[-1] <= 1800
    assert not (tmp_path / "filtered.h5").exists()


def test_filtering_an_aligned_view(jitter_file, tmp_path):
    path, shifts = jitter_file
    alignment = run_resync(
        ResyncConfig(file_path=path, reference_window=JITTER_WINDOW, max_shift=20,
                     output_path=str(tmp_path / "a.resync.h5")),
        on_progress=quiet,
    ).output_path
    config = FilterConfig(file_path=alignment, kind="lowpass", cutoff=0.3)
    assert config.resolved_output_path == str(tmp_path / "a_resync_filtered.h5")
    report = run_filter(config, on_progress=quiet)
    aligned, _, _ = read_all(alignment)
    filtered, _, _ = read_all(report.output_path)
    np.testing.assert_allclose(filtered, config.filter_spec.apply(aligned), atol=1e-5)
    with pytest.raises(ValueError, match="new file"):
        run_filter(replace(config, output_path=path), on_progress=quiet)


@pytest.mark.parametrize(
    "kwargs",
    [dict(kind="lowpass", cutoff=5e6), dict(kind="bandstop", design="fir", order=51,
                                             cutoff=10e6, cutoff_high=20e6, zero_phase=False)],
)
def test_notebook_reproduces_runner(tone_file, tmp_path, kwargs):
    path, _ = tone_file
    config = FilterConfig(file_path=path, sample_rate=FS, batch_size=40,
                          output_path=str(tmp_path / "nb.h5"), trace_range=(0, 90), **kwargs)
    assert estimate_memory(config, 120, 2000).total > 0
    execute(config_to_notebook(config), include_plots=True)
    report = run_filter(replace(config, output_path=str(tmp_path / "runner.h5")), on_progress=quiet)
    np.testing.assert_array_equal(read_all(config.output_path)[0], read_all(report.output_path)[0])


def test_filtered_region_keeps_its_time_from_trigger(tone_file, tmp_path):
    from scapyter.infrastructure.h5.writers.h5_project_file_writer import write_time_axis

    source = tmp_path / "timed.h5"
    source.write_bytes(open(tone_file[0], "rb").read())
    write_time_axis(str(source), 1 / FS, -10e-6)
    report = run_filter(
        lowpass(str(source), tmp_path, sample_range=Range(500, 1500)), on_progress=quiet
    )
    with open_project_file(report.output_path) as reader:
        assert reader.horiz_interval == pytest.approx(1 / FS)
        # sample 500 of the source was taken 10 us before the trigger + 500 / FS
        assert reader.time_origin == pytest.approx(-10e-6 + 500 / FS)
