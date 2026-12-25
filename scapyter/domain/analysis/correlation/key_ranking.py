"""Turning CPA correlation matrices into key guesses and ranks."""

import numpy as np

from scapyter.domain.value_object import CpaByteResult


def peak_correlations(result: CpaByteResult) -> np.ndarray:
    """Max |correlation| over samples, one value per key candidate."""
    return np.abs(result.corr_matrix).max(axis=1)


def ranked_candidates(result: CpaByteResult) -> list[tuple[int, float]]:
    """(key byte, peak |correlation|) pairs, best first."""
    peaks = peak_correlations(result)
    order = np.argsort(-peaks, kind="stable")
    candidates = list(result.key_candidates)
    return [(candidates[i], float(peaks[i])) for i in order]


def best_guess(result: CpaByteResult) -> int:
    return ranked_candidates(result)[0][0]


def key_rank(result: CpaByteResult, key_byte: int) -> int | None:
    """0-based rank of ``key_byte`` (0 = recovered), or None if not a candidate."""
    for rank, (candidate, _) in enumerate(ranked_candidates(result)):
        if candidate == key_byte:
            return rank
    return None
