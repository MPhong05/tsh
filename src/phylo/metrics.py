"""Tree comparison metrics (Robinson-Foulds) and runtime/memory profiling."""

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from phylo.models import TreeNode
from phylo.tree_utils import _build_undirected_graph, extract_unrooted_splits

T = TypeVar("T")

Split = frozenset[frozenset[str]]


@dataclass(frozen=True)
class RobinsonFouldsResult:
    """Unrooted Robinson-Foulds comparison between two trees on the same taxa."""

    rf: int
    max_rf: int
    nrf: float
    shared_splits: set[Split]
    only_in_tree1: set[Split]
    only_in_tree2: set[Split]


def robinson_foulds(tree1: TreeNode, tree2: TreeNode) -> RobinsonFouldsResult:
    """Compute unrooted Robinson-Foulds distance and normalized RF between two trees."""
    _, _, leaf_map_1 = _build_undirected_graph(tree1)
    _, _, leaf_map_2 = _build_undirected_graph(tree2)
    leaves1 = set(leaf_map_1.keys())
    leaves2 = set(leaf_map_2.keys())
    if leaves1 != leaves2:
        missing_in_2 = sorted(leaves1 - leaves2)
        missing_in_1 = sorted(leaves2 - leaves1)
        raise ValueError(
            "Cannot compute Robinson-Foulds distance between trees with different leaf sets: "
            f"only in tree1={missing_in_2}, only in tree2={missing_in_1}."
        )

    splits1 = extract_unrooted_splits(tree1)
    splits2 = extract_unrooted_splits(tree2)

    shared = splits1 & splits2
    only1 = splits1 - splits2
    only2 = splits2 - splits1
    rf = len(only1) + len(only2)
    max_rf = len(splits1) + len(splits2)
    nrf = (rf / float(max_rf)) if max_rf > 0 else 0.0

    return RobinsonFouldsResult(
        rf=rf,
        max_rf=max_rf,
        nrf=nrf,
        shared_splits=shared,
        only_in_tree1=only1,
        only_in_tree2=only2,
    )


def profile_algorithm(
    fn: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> tuple[T, float, float]:
    """Execute ``fn(*args, **kwargs)`` and return ``(result, runtime_ms, peak_memory_kb)``.

    Safely preserves an already-active outer ``tracemalloc`` session without stopping it.
    """
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()
    return result, elapsed_ms, peak_bytes / 1024.0
