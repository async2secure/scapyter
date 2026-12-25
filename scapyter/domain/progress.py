"""Progress reporting for long-running analyses.

Services accept an optional ``on_progress(done, total)`` callback. When it is
omitted they fall back to a tqdm bar, so notebook behaviour is unchanged.

To cancel a running analysis, raise ``AnalysisCancelled`` from the callback;
it propagates out of the service untouched.
"""

from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

from tqdm import tqdm

T = TypeVar("T")

ProgressCallback = Callable[[int, int], None]


class AnalysisCancelled(Exception):
    """Raised (typically from a progress callback) to stop an analysis."""


def track(
    items: Iterable[T],
    *,
    desc: str,
    unit: str = "batch",
    on_progress: ProgressCallback | None = None,
) -> Iterator[T]:
    """Iterate over ``items``, reporting progress after each item is processed."""
    items = list(items)

    if on_progress is None:
        yield from tqdm(items, desc=desc, unit=unit)
        return

    total = len(items)
    on_progress(0, total)
    for done, item in enumerate(items, start=1):
        yield item
        on_progress(done, total)
