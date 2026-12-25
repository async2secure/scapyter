"""Turn an analysis config into a Jupyter notebook of plain scapyter code.

This is the bridge from the GUI's basic mode to advanced mode: the exported
notebook performs exactly the same steps as ``analysis_runner`` but with the
services written out, so users can modify any part of it.

Cells that only plot are tagged ``plot`` so tests can execute the rest.
"""

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from scapyter.application.config import (
    KEYED_TARGETS,
    TARGETS,
    AnalysisConfig,
    ChosenConfig,
    CpaConfig,
    ElasticConfig,
    FilterConfig,
    ResyncConfig,
    SliceConfig,
    SnrConfig,
    TvlaConfig,
)
from scapyter.application.key_guesses import KeyGuessSpec, describe
from scapyter.application.custom_targets import definition_source, is_custom
from scapyter.domain.value_object import Range

PLOT_TAG = "plot"


def _target_imports(name: str) -> list[str]:
    """Import line for a built-in target; a custom one is defined in its own cell."""
    return [] if is_custom(name) else [f"from scapyter.domain.targets.targets import {name}"]


def _target_definition_cells(name: str) -> list:
    source = definition_source(name)
    if source is None:
        return []
    return [
        new_markdown_cell(f"Custom target `{name}`, as defined in the scapyter GUI."),
        new_code_cell(source.rstrip("\n")),
    ]


def _uses_previous_trace(name: str) -> bool:
    return name in TARGETS and TARGETS[name].uses_previous_trace


def _previous_trace_imports(name: str) -> list[str]:
    if not _uses_previous_trace(name):
        return []
    return ["from scapyter.domain.repository.previous_trace_reader import PreviousTraceReader"]


def _previous_trace_lines(config) -> list[str]:
    if not _uses_previous_trace(config.target):
        return []
    return [
        "# the target also needs the known data of the trace captured before each one",
        f"reader = PreviousTraceReader(reader, {config.data_source!r})",
        "",
    ]


def _range_expr(value: Range | None, count_expr: str) -> str:
    if value is None:
        return f"Range(0, {count_expr})"
    return f"Range({value.start}, {value.end})"


def _setup_cell(config: AnalysisConfig, imports: list[str]) -> str:
    return "\n".join(
        [
            *imports,
            "from scapyter.domain.value_object import Range, RangeParameters",
            "# opens a trace file, or a resync alignment file as aligned traces",
            "from scapyter.infrastructure.h5.resync_alignment import open_project_file",
            "",
            f"reader = open_project_file({config.file_path!r})",
            'print(f"{reader.trace_count} traces x {reader.sample_count} samples, "',
            '      f"metadata: {reader.metadata_names}")',
            "",
            "range_parameters = RangeParameters(",
            f"    trace_range={_range_expr(config.trace_range, 'reader.trace_count')},",
            f"    sample_range={_range_expr(config.sample_range, 'reader.sample_count')},",
            ")",
        ]
    )


def _key_guess_lines(config, byte_locations) -> list[str]:
    """``key_guesses = {...}`` for a restricted guess set, or [] for all 256."""
    if KeyGuessSpec.parse(config.key_guesses).kind == "all":
        return []
    lines = [f"# Key guesses: {config.key_guesses!r} ({describe(config.key_guesses)})", "key_guesses = {"]
    for byte in byte_locations:
        values = ", ".join(f"0x{v:02X}" for v in config.guesses_for(byte))
        lines.append(f"    {byte}: [{values}],")
    return lines + ["}", ""]


def _config_markdown(title: str, config: AnalysisConfig) -> str:
    return "\n".join(
        [
            f"# {title}",
            "",
            "Exported from the scapyter GUI. The configuration used:",
            "",
            "```json",
            config.to_json(),
            "```",
        ]
    )


def _plot_cell(source: str):
    return new_code_cell(source, metadata={"tags": [PLOT_TAG]})


def tvla_notebook(config: TvlaConfig) -> nbformat.NotebookNode:
    fixed_value = config.fixed_value_bytes
    fixed_expr = (
        "None  # detected automatically as the most common value"
        if fixed_value is None
        else f"np.frombuffer(bytes.fromhex({fixed_value.hex()!r}), dtype=np.uint8)"
    )

    if config.step_size is None:
        run_lines = [f"result = service.calculate(batch_size={config.batch_size})"]
    else:
        run_lines = [
            "# one result per step; the last one covers the whole trace range",
            "results = service.calculate_trace_progression(",
            f"    step_size={config.step_size},",
            f"    batch_size={config.batch_size},",
            ")",
            "result = results[-1]",
        ]

    cells = [
        new_markdown_cell(_config_markdown("TVLA (fixed vs random)", config)),
        new_code_cell(
            _setup_cell(
                config,
                [
                    "import numpy as np",
                    "",
                    "from scapyter.domain.analysis.tvla.service import TvlaService",
                    "from scapyter.ui.tvla_plotter import TvlaPlotter",
                ],
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "service = TvlaService(",
                    "    project_file_reader=reader,",
                    "    range_parameters=range_parameters,",
                    f"    group_field={config.group_field!r},",
                    f"    fixed_value={fixed_expr},",
                    ")",
                    *run_lines,
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    f"threshold = {config.threshold!r}",
                    "leaking_samples = np.flatnonzero(np.abs(result.t_scores) > threshold) + result.sample_start",
                    "",
                    'print(f"max |t| = {np.abs(result.t_scores).max():.2f}")',
                    'print(f"{len(leaking_samples)} samples exceed |t| > {threshold}")',
                    "if len(leaking_samples):",
                    '    print(f"first leaking sample: {leaking_samples[0]}")',
                ]
            )
        ),
        _plot_cell(
            "%matplotlib inline\nTvlaPlotter(threshold=threshold).plot(result)"
        ),
    ]
    if config.step_size is not None:
        cells.append(_plot_cell("TvlaPlotter(threshold=threshold).plot_progression(results)"))
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def cpa_notebook(config: CpaConfig) -> nbformat.NotebookNode:
    known_key = config.known_key_bytes
    known_key_expr = "None" if known_key is None else f"bytes.fromhex({known_key.hex()!r})"
    first_byte = config.byte_locations[0]
    correlation_module, correlation_class = (
        ("second_order_cpa", "SecondOrderCpaCorrelation")
        if config.order == 2
        else ("cpa", "CpaCorrelation")
    )

    window = config.second_window
    guesses_expr = (
        "KeyByteGuesses.from_full256_range()"
        if KeyGuessSpec.parse(config.key_guesses).kind == "all"
        else "KeyByteGuesses(key_guesses[byte_location])"
    )

    keyed = KEYED_TARGETS.get(config.target)
    if keyed is None:
        round_key_lines, target_expr, numpy_import = [], f"{config.target}()", []
    else:
        round_key_lines = [
            f"round_key = np.frombuffer(bytes.fromhex({config.round_key_bytes.hex()!r}), dtype=np.uint8)"
            f"  # {keyed.round_key_name}",
            "",
        ]
        target_expr = f"{config.target}({keyed.round_key_kwarg}=round_key)"
        numpy_import = ["import numpy as np"]

    model_lines = [
        "LeakageModel(",
        f"    target={target_expr},",
        f"    leakage_function={config.leakage_function}(),",
        "    byte_location=byte_location,",
        f"    key_byte_guesses={guesses_expr},",
        ")",
    ]
    if window is None:
        service_imports = [
            "from scapyter.application.analysis.correlation.multiple_correlation_service import MultiCorrelationService",
            "from scapyter.application.trace.trace_batch_service import TraceBatchService",
            f"from scapyter.domain.analysis.correlation.{correlation_module} import {correlation_class}",
            "from scapyter.domain.analysis.correlation.value_objects.correlation_functions import CorrelationFunction",
        ]
        run_lines = [
            "correlation_functions = [",
            "    CorrelationFunction(",
            f"        correlation={correlation_class}(),",
            f"        leakage_model={model_lines[0]}",
            *(f"        {line}" for line in model_lines[1:-1]),
            "        ),",
            "    )",
            "    for byte_location in byte_locations",
            "]",
            "",
            "service = MultiCorrelationService(",
            "    trace_batch_service=TraceBatchService(range_parameters, reader),",
            f"    data_source={config.data_source!r},  # metadata field with the known data",
            ")",
            f"results = service.run(correlation_functions, batch_size={config.batch_size})",
        ]
    else:
        service_imports = [
            "from scapyter.domain.analysis.correlation.bivariate_cpa import BivariateCpaService",
        ]
        run_lines = [
            "leakage_models = [",
            *(f"    {line}" for line in model_lines),
            "    for byte_location in byte_locations",
            "]",
            "",
            "# centred products of every sample of the sample range with every sample of the",
            "# second window; the results hold the strongest partner (result.partner_samples)",
            "service = BivariateCpaService(",
            "    reader,",
            "    range_parameters,",
            f"    second_window=Range({window.start}, {window.end}),",
            f"    data_source={config.data_source!r},  # metadata field with the known data",
            *([] if config.use_gpu is None else [f"    use_gpu={config.use_gpu},"]),
            ")",
            f"results = service.run(leakage_models, batch_size={config.batch_size})",
        ]

    cells = [
        new_markdown_cell(_config_markdown("Correlation power analysis", config)),
        new_code_cell(
            _setup_cell(
                config,
                [
                    *numpy_import,
                    *service_imports,
                    "from scapyter.domain.analysis.correlation.key_ranking import best_guess, key_rank, ranked_candidates",
                    f"from scapyter.domain.leakage_functions.leakage_functions import {config.leakage_function}",
                    "from scapyter.domain.leakage_model.leakage_model import LeakageModel",
                    *_previous_trace_imports(config.target),
                    *_target_imports(config.target),
                    "from scapyter.domain.value_object import KeyByteGuesses",
                    "from scapyter.ui.correlation_plotter import CorrelationPlotter",
                ],
            )
        ),
        *_target_definition_cells(config.target),
        new_code_cell(
            "\n".join(
                [
                    *_previous_trace_lines(config),
                    f"byte_locations = {list(config.byte_locations)!r}",
                    "",
                    *round_key_lines,
                    *_key_guess_lines(config, config.byte_locations),
                    *run_lines,
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    f"known_key = {known_key_expr}",
                    "",
                    "for result in results:",
                    "    top = ranked_candidates(result)[:3]",
                    '    line = f"byte {result.byte_index:2d}: " + "  ".join(f"{k:02X} ({c:.3f})" for k, c in top)',
                    "    if known_key is not None:",
                    '        line += f"   correct key rank: {key_rank(result, known_key[result.byte_index])}"',
                    "    print(line)",
                    "",
                    'print("recovered:", " ".join(f"{best_guess(r):02X}" for r in results))',
                ]
            )
        ),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "plotter = CorrelationPlotter(results)",
                    f"byte_index = {first_byte}",
                    "known = None if known_key is None else known_key[byte_index]",
                    "plotter.plot_correlation_vs_samples(byte_index, known_key=known)",
                    "plotter.plot_correlation_vs_keys(byte_index, known_key=known)",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


# mode name -> (target class, keyword for the round key or None)
_CHOSEN_TARGETS = {
    "chosen_plaintext": ("ChosenPlaintextRegisterDeltaByte", None),
    "chosen_ciphertext": ("ChosenCiphertextDeltaByte", None),
    "chosen_plaintext_round2": ("Round2RegisterDeltaByte", "round_key_0"),
    "chosen_ciphertext_round13": ("Round13RegisterDeltaByte", "round_key_14"),
    "chosen_ciphertext_round13_r1": ("Round13RegisterDeltaByteR1", "round_key_14"),
    "chosen_ciphertext_round14": ("ChosenCiphertextDeltaByte", None),
}


def chosen_notebook(config: ChosenConfig) -> nbformat.NotebookNode:
    mode = config.mode_info
    target_class, round_key_kwarg = _CHOSEN_TARGETS[config.mode]
    round_key = config.round_key_bytes
    expected = config.expected_key

    if round_key_kwarg is None:
        factory_lines = [f"target_factory = {target_class}"]
    else:
        factory_lines = [
            f"round_key = np.frombuffer(bytes.fromhex({round_key.hex()!r}), dtype=np.uint8)  # {mode.round_key_name}",
            f"target_factory = lambda output_byte: {target_class}(output_byte, {round_key_kwarg}=round_key)",
        ]

    if config.groups:
        group_lines = ["groups = ["]
        for group in config.groups:
            group_lines += [
                "    AttackGroup(",
                f"        byte_locations={list(group.byte_locations)!r},",
                "        range_parameters=RangeParameters(",
                f"            trace_range=Range({group.trace_range.start}, {group.trace_range.end}),",
                "            sample_range=range_parameters.sample_range,",
                "        ),",
                "    ),",
            ]
        group_lines.append("]")
    else:
        detect_key = "None" if round_key is None else "bytes(round_key)"
        group_lines = [
            "# Detect the trace block for each key byte automatically",
            "detected = detect_chosen_groups(",
            f"    reader, CHOSEN_MODES[{config.mode!r}], range_parameters.trace_range, {detect_key},",
            f"    data_source={config.data_field!r},",
            ")",
            "groups = [",
            "    AttackGroup(",
            "        byte_locations=list(g.byte_locations),",
            "        range_parameters=RangeParameters(g.trace_range, range_parameters.sample_range),",
            "    )",
            "    for g in detected",
            "]",
        ]
    group_lines.append(
        'print("\\n".join(f"bytes {g.byte_locations}: traces {g.range_parameters.trace_range.as_tuple}" for g in groups))'
    )

    imports = [
        "import numpy as np",
        "",
        "from scapyter.application.analysis.correlation.chosen_analysis.chosen_analysis_service import ChosenRegisterAttack",
        "from scapyter.application.analysis.models.attack_group import AttackGroup",
        "from scapyter.domain.analysis.correlation.key_ranking import best_guess, key_rank, ranked_candidates",
        f"from scapyter.domain.targets.targets import {target_class}",
        "from scapyter.domain.value_object import KeyByteGuesses",
        "from scapyter.ui.correlation_plotter import CorrelationPlotter",
    ]
    if not config.groups:
        imports[2:2] = [
            "from scapyter.application.analysis_runner import detect_chosen_groups",
            "from scapyter.application.chosen_modes import CHOSEN_MODES",
        ]

    cells = [
        new_markdown_cell(
            _config_markdown(f"{mode.label}: recovers {mode.recovers}", config)
        ),
        new_code_cell(_setup_cell(config, imports)),
        new_code_cell(
            "\n".join(
                factory_lines + [""] + _key_guess_lines(config, range(16)) + group_lines
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "attack = ChosenRegisterAttack(",
                    "    project_file_reader=reader,",
                    f"    data_source={config.data_field!r},  # metadata field with the known data",
                    "    target_factory=target_factory,",
                    *(
                        []
                        if KeyGuessSpec.parse(config.key_guesses).kind == "all"
                        else ["    key_guesses=lambda byte: KeyByteGuesses(key_guesses[byte]),"]
                    ),
                    *(
                        []
                        if config.use_gpu is None  # the default: by trace length
                        else [f"    use_gpu={config.use_gpu},"]
                    ),
                    ")",
                    f"results = attack.attack_groups(groups, batch_size={config.batch_size})",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    f"# {mode.recovers}" + ("" if expected is None else ", derived from the known master key"),
                    f"expected_key = {'None' if expected is None else f'bytes.fromhex({expected.hex()!r})'}",
                    "",
                    "for result in sorted(results, key=lambda r: r.byte_index):",
                    "    top = ranked_candidates(result)[:3]",
                    '    line = f"byte {result.byte_index:2d}: " + "  ".join(f"{k:02X} ({c:.3f})" for k, c in top)',
                    "    if expected_key is not None:",
                    '        line += f"   correct key rank: {key_rank(result, expected_key[result.byte_index])}"',
                    "    print(line)",
                    "",
                    'print("recovered:", " ".join(f"{best_guess(r):02X}" for r in sorted(results, key=lambda r: r.byte_index)))',
                ]
            )
        ),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "plotter = CorrelationPlotter(results)",
                    "byte_index = results[0].byte_index",
                    "known = None if expected_key is None else expected_key[byte_index]",
                    "plotter.plot_correlation_vs_samples(byte_index, known_key=known)",
                    "plotter.plot_correlation_vs_keys(byte_index, known_key=known)",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def _refine_lines(config: ResyncConfig) -> list[str]:
    if not config.refine_iterations:
        return []
    return [
        "",
        "# refine the reference: the mean of many aligned windows has less noise",
        "# than one trace (the GUI caps the traces read at 20M values)",
        f"refine_count = min({config.refine_traces}, trace_range.count, max(2, 20_000_000 // search_range.count))",
        "refine_traces = reader.get_batch(",
        "    Range(trace_range.start, trace_range.start + refine_count), sample_range=search_range",
        ").traces",
        "reference = refine_reference(",
        "    reference, reference_window, search_range, refine_traces,",
        f"    iterations={config.refine_iterations}, subsample={config.subsample!r},",
        "    min_score=min_score, max_runner_up=max_runner_up,",
        ")",
        "",
    ]


def resync_notebook(config: ResyncConfig) -> nbformat.NotebookNode:
    window = config.reference_window
    copy = config.output_mode == "copy"
    write_lines = [
        "alignment = ResyncAlignment(",
        "    source_trace=np.flatnonzero(keep) + trace_range.start,",
        "    shift=shifts[keep],",
        "    score=scores[keep],",
        f"    pad_mode={config.pad_mode!r},",
        "    source_trace_count=reader.trace_count,",
        "    source_sample_count=reader.sample_count,",
        "    fingerprint=fingerprint(trace_file),",
        ")",
    ]
    if copy:
        raw_note = (
            "sub-sample shifts interpolate, so traces are written as volts"
            if config.subsample
            else "raw files stay raw"
        )
        write_lines += [
            "",
            f"# write the aligned traces to a new trace file ({raw_note})",
            f"aligned = ResyncedReader(alignment, H5ProjectFileReader(trace_file, as_volts={config.subsample!r}))",
            f"export_aligned(aligned, output_path, batch_size={config.batch_size})",
            'print(f"wrote {alignment.trace_count} aligned traces to {output_path}")',
        ]
    else:
        write_lines += [
            "",
            "# a small file of shifts; open it like a trace file to get aligned traces",
            "alignment.save(output_path, trace_file)",
            "aligned = open_project_file(output_path)",
            'print(f"{aligned.trace_count} aligned traces via {output_path}")',
        ]

    cells = [
        new_markdown_cell(_config_markdown("Resync traces (normalized cross-correlation)", config)),
        new_code_cell(
            "\n".join(
                [
                    "import numpy as np",
                    "",
                    *(["from scapyter.application.analysis_runner import export_aligned"] if copy else []),
                    "from scapyter.domain.signal_processing.resync.normalized_cross_correlation import (",
                    "    Matches,",
                    "    NCCResyncProcessor,",
                    "    refine_reference,",
                    ")",
                    "from scapyter.domain.value_object import Range",
                    "from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader",
                    "from scapyter.infrastructure.h5.resync_alignment import (",
                    "    ResyncAlignment,",
                    "    ResyncedReader,",
                    "    fingerprint,",
                    "    open_project_file,",
                    ")",
                    "",
                    f"trace_file = {config.file_path!r}",
                    "reader = H5ProjectFileReader(trace_file)",
                    'print(f"{reader.trace_count} traces x {reader.sample_count} samples")',
                    "",
                    f"trace_range = {_range_expr(config.trace_range, 'reader.trace_count')}",
                    f"reference_window = Range({window.start}, {window.end})  # feature to align on",
                    f"max_shift = {config.max_shift}  # samples either side",
                    f"min_score = {config.min_score!r}  # drop traces matching worse than this (None keeps all)",
                    f"max_runner_up = {config.max_runner_up!r}  # drop traces whose runner-up match reaches this share of the best (None keeps all)",
                    f"output_path = {config.resolved_output_path!r}",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "search_range = Range(",
                    "    max(0, reference_window.start - max_shift),",
                    "    min(reader.sample_count, reference_window.end + max_shift),",
                    ")",
                    f"reference = reader.get_single_batch({config.reference_trace}, sample_range=reference_window).traces[0]",
                    *_refine_lines(config),
                    "processor = NCCResyncProcessor(",
                    "    reference_trace=reference,",
                    "    reference_range=reference_window,",
                    "    search_range=search_range,",
                    f"    pad_mode={config.pad_mode!r},",
                    "    reference_is_window=True,  # only the window was read",
                    f"    subsample={config.subsample!r},  # fractional shifts from a parabolic peak fit",
                    ")",
                    "",
                    "# only the search range of each trace is needed to find its shift",
                    "parts = []",
                    f"for start in range(trace_range.start, trace_range.end, {config.batch_size}):",
                    f"    stop = min(start + {config.batch_size}, trace_range.end)",
                    "    window = reader.get_batch(Range(start, stop), sample_range=search_range).traces",
                    "    parts.append(processor.match_window(window))  # best match and runner-up",
                    "matches = Matches.concat(parts)",
                    "shifts, scores = matches.shifts, matches.scores",
                    "keep = matches.keep(min_score, max_runner_up)",
                    'print(f"shift {shifts.min():+g} .. {shifts.max():+g}, correlation {scores.min():.2f} .. {scores.max():.2f}")',
                    'print(f"keeping {keep.sum()} of {len(keep)} traces")',
                ]
            )
        ),
        new_code_cell("\n".join(write_lines)),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "import matplotlib.pyplot as plt",
                    "",
                    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))",
                    "ax1.hist(shifts, bins=50)",
                    'ax1.set(title="Shift per trace", xlabel="samples")',
                    "ax2.hist(scores, bins=50)",
                    'ax2.set(title="Best-match correlation", xlabel="correlation")',
                    "plt.show()",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def snr_notebook(config: SnrConfig) -> nbformat.NotebookNode:
    first_byte = config.byte_locations[0]
    cells = [
        new_markdown_cell(
            _config_markdown("Signal-to-noise ratio", config)
            + "\n\nTraces are grouped by the intermediate value of each key byte "
            "(with the correct key). SNR = variance of the group means / mean "
            "variance within groups. With N traces and C groups, noise alone "
            "gives an SNR of about (C - 1) / N."
        ),
        new_code_cell(
            _setup_cell(
                config,
                [
                    "import numpy as np",
                    "",
                    "from scapyter.domain.analysis.snr.accumulator import SnrAccumulator",
                    f"from scapyter.domain.leakage_functions.leakage_functions import {config.leakage_function}",
                    "from scapyter.domain.progress_range.progress_range import get_progress_batch",
                    *_previous_trace_imports(config.target),
                    *_target_imports(config.target),
                ],
            )
        ),
        *_target_definition_cells(config.target),
        new_code_cell(
            "\n".join(
                [
                    *_previous_trace_lines(config),
                    f"known_key = bytes.fromhex({config.known_key_bytes.hex()!r})",
                    f"byte_locations = {list(config.byte_locations)!r}",
                    f"target = {config.target}()",
                    f"leakage_function = {config.leakage_function}()",
                    "",
                    "accumulators = {byte: SnrAccumulator() for byte in byte_locations}",
                    "_, batches = get_progress_batch(",
                    f"    batch_size={config.batch_size},",
                    "    progress_steps=range_parameters.trace_range.count,",
                    "    trace_range=range_parameters.trace_range,",
                    ")",
                    "for batch_range in batches:",
                    "    # read once, update every byte",
                    "    batch = reader.get_batch(batch_range, sample_range=range_parameters.sample_range)",
                    f"    known_data = np.asarray(batch.metadata[{config.data_source!r}])",
                    "    for byte, accumulator in accumulators.items():",
                    "        values = target.calculate(",
                    "            known_data=known_data, byte_location=byte, key_guess=known_key[byte]",
                    "        )",
                    "        labels = np.asarray(leakage_function.calculate(values)).astype(np.int64)",
                    "        accumulator.update(batch.traces, labels)",
                    "",
                    "snr = {byte: accumulator.snr() for byte, accumulator in accumulators.items()}",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "sample_start = range_parameters.sample_range.start",
                    "for byte, values in snr.items():",
                    "    peak = int(np.argmax(values))",
                    "    floor = accumulators[byte].noise_floor",
                    '    print(f"byte {byte:2d}: peak SNR {values[peak]:.4f} at sample "',
                    '          f"{sample_start + peak} (noise floor ~{floor:.4f})")',
                ]
            )
        ),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "import matplotlib.pyplot as plt",
                    "",
                    "x = np.arange(sample_start, sample_start + len(next(iter(snr.values()))))",
                    "plt.figure(figsize=(12, 4))",
                    "for byte, values in snr.items():",
                    "    plt.plot(x, values, lw=0.8, label=f'byte {byte}')",
                    f"plt.axhline(accumulators[{first_byte}].noise_floor, color='k', ls='--', lw=0.8, label='noise floor')",
                    "plt.xlabel('Sample')",
                    "plt.ylabel('SNR')",
                    "plt.legend(ncol=8, fontsize='small')",
                    "plt.show()",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def filter_notebook(config: FilterConfig) -> nbformat.NotebookNode:
    spec = config.filter_spec
    unit = "Hz" if config.sample_rate != 1.0 else "cycles/sample"
    cells = [
        new_markdown_cell(
            _config_markdown(f"Filter traces ({spec.describe()})", config)
            + f"\n\nFrequencies are in {unit}. Every trace is filtered on its own and "
            "written, with its metadata, to a new trace file."
        ),
        new_code_cell(
            _setup_cell(
                config,
                [
                    "import os",
                    "from pathlib import Path",
                    "",
                    "import numpy as np",
                    "",
                    "from scapyter.domain.progress_range.progress_range import get_progress_batch",
                    "from scapyter.domain.signal_processing.filters import FilterSpec, power_spectrum, to_db",
                    "from scapyter.domain.value_object import Batch",
                    "from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter",
                ],
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "spec = FilterSpec(",
                    f"    kind={config.kind!r},",
                    f"    design={config.design!r},",
                    f"    order={config.order!r},",
                    f"    cutoff={config.cutoff!r},",
                    f"    cutoff_high={config.cutoff_high!r},",
                    f"    sample_rate={config.sample_rate!r},",
                    f"    ripple_db={config.ripple_db!r},",
                    f"    attenuation_db={config.attenuation_db!r},",
                    f"    notch_q={config.notch_q!r},",
                    f"    zero_phase={config.zero_phase!r},",
                    ")",
                    "print(spec.describe())",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    f"output_path = Path({config.resolved_output_path!r})",
                    'partial = output_path.with_name(output_path.name + ".part")',
                    "partial.unlink(missing_ok=True)",
                    "",
                    "trace_range = range_parameters.trace_range",
                    "sample_range = range_parameters.sample_range",
                    "writer = H5ProjectFileWriter(",
                    "    file_path=str(partial),",
                    "    total_traces=trace_range.count,",
                    "    horiz_interval=reader.horiz_interval,",
                    ")",
                    "_, batches = get_progress_batch(",
                    f"    batch_size={config.batch_size},",
                    "    progress_steps=trace_range.count,",
                    "    trace_range=trace_range,",
                    ")",
                    "for batch_range in batches:",
                    "    batch = reader.get_batch(batch_range, sample_range=sample_range)",
                    "    filtered = spec.apply(batch.traces).astype(np.float32)",
                    "    writer.save_batch(Batch(batch.indices, filtered, batch.metadata))",
                    "os.replace(partial, output_path)",
                    'print(f"wrote {trace_range.count} filtered traces to {output_path}")',
                ]
            )
        ),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "import matplotlib.pyplot as plt",
                    "",
                    "# mean spectrum of the first traces, before and after, and the filter's response",
                    "first = reader.get_batch(",
                    "    Range(trace_range.start, min(trace_range.end, trace_range.start + 100)),",
                    "    sample_range=sample_range,",
                    ").traces",
                    "freqs, before = power_spectrum(first, spec.sample_rate)",
                    "_, after = power_spectrum(spec.apply(first), spec.sample_rate)",
                    "fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)",
                    "top.plot(freqs, to_db(before.mean(axis=0)), lw=0.8, label='before')",
                    "top.plot(freqs, to_db(after.mean(axis=0)), lw=0.8, label='after')",
                    "top.set_ylabel('Power (dB)')",
                    "top.legend()",
                    "bottom.plot(freqs[1:], 20 * np.log10(np.maximum(spec.response(freqs[1:]), 1e-12)))",
                    "bottom.set_ylim(-100, 5)",
                    "bottom.set_ylabel('Filter gain (dB)')",
                    f"bottom.set_xlabel({'Frequency (Hz)' if unit == 'Hz' else 'Frequency (cycles/sample)'!r})",
                    "plt.show()",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def slice_notebook(config: SliceConfig) -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(
            _config_markdown("Slice traces into a new trace file", config)
            + "\n\nRaw files stay raw (int16 codes with their scaling)."
        ),
        new_code_cell(
            "\n".join(
                [
                    "import os",
                    "from pathlib import Path",
                    "",
                    "import numpy as np",
                    "",
                    "from scapyter.domain.progress_range.progress_range import get_progress_batch",
                    "from scapyter.domain.value_object import Batch, Range",
                    "from scapyter.infrastructure.h5.resync_alignment import open_for_export",
                    "from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter",
                    "",
                    "# as stored: raw ADC codes stay raw",
                    f"reader = open_for_export({config.file_path!r})",
                    'print(f"{reader.trace_count} traces x {reader.sample_count} samples")',
                    f"trace_range = {_range_expr(config.trace_range, 'reader.trace_count')}",
                    f"sample_range = {_range_expr(config.sample_range, 'reader.sample_count')}",
                    f"step = {config.step}  # keep every step-th sample",
                    f"output_path = Path({config.resolved_output_path!r})",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "raw = not reader.as_volts and reader.is_raw",
                    "interval = reader.horiz_interval",
                    'partial = output_path.with_name(output_path.name + ".part")',
                    "partial.unlink(missing_ok=True)",
                    "writer = H5ProjectFileWriter(",
                    "    file_path=str(partial),",
                    "    total_traces=trace_range.count,",
                    "    scaling=reader.scaling if raw else None,",
                    "    horiz_interval=None if interval is None else interval * step,",
                    ")",
                    "_, batches = get_progress_batch(",
                    f"    batch_size={config.batch_size},",
                    "    progress_steps=trace_range.count,",
                    "    trace_range=trace_range,",
                    ")",
                    "for batch_range in batches:",
                    "    batch = reader.get_batch(batch_range, sample_range=sample_range)",
                    "    traces = np.ascontiguousarray(batch.traces[:, ::step])",
                    "    if not raw:",
                    "        traces = traces.astype(np.float32, copy=False)",
                    "    writer.save_batch(Batch(batch.indices, traces, batch.metadata))",
                    "os.replace(partial, output_path)",
                    'print(f"wrote {trace_range.count} traces x {-(-sample_range.count // step)} samples to {output_path}")',
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def elastic_notebook(config: ElasticConfig) -> nbformat.NotebookNode:
    refine = []
    if config.refine_iterations:
        refine = [
            "",
            "# refine: the mean of many warped traces has less noise than one trace",
            "# (the GUI caps the traces read at 20M values)",
            f"refine_count = min({config.refine_traces}, trace_range.count, max(2, 20_000_000 // region.count))",
            "refine_traces = reader.get_batch(",
            "    Range(trace_range.start, trace_range.start + refine_count), sample_range=region",
            ").traces",
            "reference = refine_elastic_reference(",
            f"    reference, refine_traces, band, smooth, penalty, iterations={config.refine_iterations}",
            ")",
        ]
    cells = [
        new_markdown_cell(
            _config_markdown("Elastic alignment (dynamic time warping)", config)
            + "\n\nEvery trace's region is warped onto the reference: each reference "
            "sample takes the mean of the trace samples DTW matched to it, moving no "
            "point more than `band` samples."
        ),
        new_code_cell(
            _setup_cell(
                config,
                [
                    "import os",
                    "from pathlib import Path",
                    "",
                    "import numpy as np",
                    "",
                    "from scapyter.domain.progress_range.progress_range import get_progress_batch",
                    "from scapyter.domain.signal_processing.resync.elastic import (",
                    "    ElasticAligner,",
                    "    refine_elastic_reference,",
                    ")",
                    "from scapyter.domain.value_object import Batch",
                    "from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter",
                ],
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    "trace_range = range_parameters.trace_range",
                    "region = range_parameters.sample_range  # the samples to align",
                    f"band = {config.band}  # the most samples any point may move",
                    f"smooth = {config.smooth}  # moving average used only to find the paths",
                    f"penalty = {config.penalty!r}  # cost of each non-diagonal step",
                    "",
                    f"reference = reader.get_single_batch({config.reference_trace}, sample_range=region).traces[0]",
                    *refine,
                    "aligner = ElasticAligner(reference, band, smooth, penalty)",
                ]
            )
        ),
        new_code_cell(
            "\n".join(
                [
                    f"output_path = Path({config.resolved_output_path!r})",
                    'partial = output_path.with_name(output_path.name + ".part")',
                    "partial.unlink(missing_ok=True)",
                    "writer = H5ProjectFileWriter(",
                    "    file_path=str(partial),",
                    "    total_traces=trace_range.count,",
                    "    horiz_interval=reader.horiz_interval,",
                    ")",
                    "_, batches = get_progress_batch(",
                    f"    batch_size={config.batch_size},",
                    "    progress_steps=trace_range.count,",
                    "    trace_range=trace_range,",
                    ")",
                    "costs, deviations, max_deviations = [], [], []",
                    "for batch_range in batches:",
                    "    batch = reader.get_batch(batch_range, sample_range=region)",
                    "    result = aligner.align(batch.traces)",
                    "    writer.save_batch(Batch(batch.indices, result.warped.astype(np.float32), batch.metadata))",
                    "    costs.append(result.cost)",
                    "    deviations.append(result.deviation)",
                    "    max_deviations.append(result.max_deviation)",
                    "os.replace(partial, output_path)",
                    "cost, deviation, max_deviation = (np.concatenate(v) for v in (costs, deviations, max_deviations))",
                    'print(f"wrote {trace_range.count} warped traces to {output_path}")',
                    'print(f"mean move {deviation.mean():.2f} samples; {np.sum(max_deviation >= band)} traces reached the band")',
                ]
            )
        ),
        _plot_cell(
            "\n".join(
                [
                    "%matplotlib inline",
                    "import matplotlib.pyplot as plt",
                    "",
                    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))",
                    "ax1.hist(deviation, bins=50)",
                    'ax1.set(title="Mean samples moved per trace", xlabel="samples")',
                    "ax2.hist(cost, bins=50)",
                    'ax2.set(title="Path cost per trace (lower = better match)", xlabel="cost")',
                    "plt.show()",
                ]
            )
        ),
    ]
    return new_notebook(cells=cells, metadata=_kernel_metadata())


def config_to_notebook(config: AnalysisConfig) -> nbformat.NotebookNode:
    if isinstance(config, TvlaConfig):
        return tvla_notebook(config)
    if isinstance(config, CpaConfig):
        return cpa_notebook(config)
    if isinstance(config, ChosenConfig):
        return chosen_notebook(config)
    if isinstance(config, ResyncConfig):
        return resync_notebook(config)
    if isinstance(config, SnrConfig):
        return snr_notebook(config)
    if isinstance(config, FilterConfig):
        return filter_notebook(config)
    if isinstance(config, ElasticConfig):
        return elastic_notebook(config)
    if isinstance(config, SliceConfig):
        return slice_notebook(config)
    raise TypeError(f"No notebook export for {type(config).__name__}")


def notebook_to_bytes(notebook: nbformat.NotebookNode) -> bytes:
    return nbformat.writes(notebook).encode()


def _kernel_metadata() -> dict:
    return {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
