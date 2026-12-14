"""Batch simulation benchmark and paired Wilcoxon statistical evaluation (A7-A8)."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from phylo.algorithms import neighbor_joining, upgma, wpgma
from phylo.distance import compute_distance_matrix
from phylo.metrics import robinson_foulds
from phylo.simulator import generate_random_tree, simulate_sequences

_ALGORITHMS = ("UPGMA", "WPGMA", "NJ")
_WILCOXON_PAIRS = (("NJ", "UPGMA"), ("NJ", "WPGMA"), ("UPGMA", "WPGMA"))
_SATURATION_CAP = -0.75 * math.log(1.0 - (4.0 / 3.0) * (0.75 - 1e-6))


@dataclass
class BenchmarkResult:
    """Outputs of a multi-configuration phylogenetic simulation benchmark."""

    raw_df: pd.DataFrame
    summary_df: pd.DataFrame
    wilcoxon_df: pd.DataFrame
    saturated_pairs: int = 0


def paired_wilcoxon_test(
    values_a: np.ndarray | Sequence[float],
    values_b: np.ndarray | Sequence[float],
) -> tuple[float, float]:
    """Run a two-sided paired Wilcoxon signed-rank test, safely handling all-zero diffs."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must have equal shape: {arr_a.shape} vs {arr_b.shape}.")
    if arr_a.size == 0:
        raise ValueError("Paired arrays must be non-empty.")

    diff = arr_a - arr_b
    if np.allclose(diff, 0.0, atol=1e-15):
        return 0.0, 1.0

    res = wilcoxon(arr_a, arr_b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def _sanitize_distance_matrix(matrix: np.ndarray) -> np.ndarray:
    """Replace any JC69 saturation NaNs with a finite large cap for benchmark robustness."""
    if not np.isnan(matrix).any():
        return matrix
    cleaned = np.where(np.isnan(matrix), _SATURATION_CAP, matrix)
    cleaned = 0.5 * (cleaned + cleaned.T)
    np.fill_diagonal(cleaned, 0.0)
    return cleaned


def run_benchmark(
    n_taxa_list: Sequence[int],
    seq_lengths: Sequence[int],
    sigmas: Sequence[float],
    replicates: int = 20,
    seed: int = 42,
    tree_height: float = 0.5,
    metric: str = "jc",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BenchmarkResult:
    """Sweep ``(n_taxa, seq_length, sigma)`` grids over ``replicates`` paired trials.

    For each replicate, one true tree and one simulated alignment are evaluated across
    UPGMA, WPGMA, and Neighbor-Joining, then summarized and compared via paired
    Wilcoxon signed-rank tests.
    """
    if not n_taxa_list or any(n < 2 for n in n_taxa_list):
        raise ValueError("n_taxa_list must be non-empty with every value >= 2.")
    if not seq_lengths or any(length < 1 for length in seq_lengths):
        raise ValueError("seq_lengths must be non-empty with every value >= 1.")
    if not sigmas or any(s < 0.0 for s in sigmas):
        raise ValueError("sigmas must be non-empty with every value >= 0.")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}.")
    if tree_height <= 0.0:
        raise ValueError(f"tree_height must be > 0, got {tree_height}.")
    if metric.lower() not in {"p", "jc"}:
        raise ValueError(f"metric must be 'p' or 'jc', got '{metric}'.")

    rng = np.random.Generator(np.random.PCG64(seed))
    total_runs = len(n_taxa_list) * len(seq_lengths) * len(sigmas) * replicates
    completed_runs = 0
    saturated_pairs = 0
    raw_rows: list[dict[str, object]] = []

    algo_runners = {
        "UPGMA": upgma,
        "WPGMA": wpgma,
        "NJ": neighbor_joining,
    }

    for n_taxa in n_taxa_list:
        for seq_length in seq_lengths:
            for sigma in sigmas:
                for rep in range(1, replicates + 1):
                    true_tree = generate_random_tree(
                        n_taxa=int(n_taxa),
                        height=float(tree_height),
                        sigma=float(sigma),
                        rng=rng,
                    )
                    records = simulate_sequences(
                        true_tree,
                        seq_length=int(seq_length),
                        rng=rng,
                    )
                    dist_res = compute_distance_matrix(
                        records,
                        metric=metric,
                        gap_mode="complete",
                        strict_jc=False,
                    )
                    saturated_pairs += int(np.isnan(dist_res.matrix).sum() // 2)
                    dm = _sanitize_distance_matrix(dist_res.matrix)

                    for algo_name in _ALGORITHMS:
                        tree_res = algo_runners[algo_name](dm, dist_res.labels)
                        rf_res = robinson_foulds(true_tree, tree_res.root)
                        raw_rows.append(
                            {
                                "n_taxa": int(n_taxa),
                                "seq_length": int(seq_length),
                                "sigma": float(sigma),
                                "replicate": rep,
                                "algorithm": algo_name,
                                "rf": rf_res.rf,
                                "max_rf": rf_res.max_rf,
                                "nrf": rf_res.nrf,
                                "exact_match": rf_res.rf == 0,
                                "runtime_ms": tree_res.runtime_ms,
                                "peak_memory_kb": tree_res.peak_memory_kb,
                            }
                        )

                    completed_runs += 1
                    if progress_callback is not None:
                        progress_callback(
                            completed_runs,
                            total_runs,
                            f"n={n_taxa}, L={seq_length}, sigma={sigma}, rep={rep}/{replicates}",
                        )

    raw_df = pd.DataFrame(raw_rows)

    summary_rows: list[dict[str, object]] = []
    for (n_taxa, seq_length, sigma, algo_name), grp in raw_df.groupby(
        ["n_taxa", "seq_length", "sigma", "algorithm"],
        sort=False,
    ):
        nrf_vals = grp["nrf"].to_numpy(dtype=np.float64)
        q25, q75 = np.percentile(nrf_vals, [25.0, 75.0])
        summary_rows.append(
            {
                "n_taxa": int(n_taxa),
                "seq_length": int(seq_length),
                "sigma": float(sigma),
                "algorithm": str(algo_name),
                "replicates": int(len(grp)),
                "nrf_mean": float(np.mean(nrf_vals)),
                "nrf_std": float(np.std(nrf_vals, ddof=1)) if len(nrf_vals) > 1 else 0.0,
                "nrf_median": float(np.median(nrf_vals)),
                "nrf_iqr": float(q75 - q25),
                "exact_rate": float(grp["exact_match"].mean()),
                "runtime_ms_mean": float(grp["runtime_ms"].mean()),
                "peak_memory_kb_mean": float(grp["peak_memory_kb"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    wilcoxon_rows: list[dict[str, object]] = []
    for (n_taxa, seq_length, sigma), grp in raw_df.groupby(
        ["n_taxa", "seq_length", "sigma"],
        sort=False,
    ):
        pivoted = grp.pivot(index="replicate", columns="algorithm", values="nrf")
        for algo_a, algo_b in _WILCOXON_PAIRS:
            vals_a = pivoted[algo_a].to_numpy(dtype=np.float64)
            vals_b = pivoted[algo_b].to_numpy(dtype=np.float64)
            stat, p_val = paired_wilcoxon_test(vals_a, vals_b)
            diff = vals_a - vals_b
            wilcoxon_rows.append(
                {
                    "n_taxa": int(n_taxa),
                    "seq_length": int(seq_length),
                    "sigma": float(sigma),
                    "algo_a": algo_a,
                    "algo_b": algo_b,
                    "comparison": f"{algo_a} vs {algo_b}",
                    "statistic": stat,
                    "p_value": p_val,
                    "mean_diff": float(np.mean(diff)),
                    "median_diff": float(np.median(diff)),
                    "significant_005": bool(p_val < 0.05),
                }
            )
    wilcoxon_df = pd.DataFrame(wilcoxon_rows)

    return BenchmarkResult(
        raw_df=raw_df,
        summary_df=summary_df,
        wilcoxon_df=wilcoxon_df,
        saturated_pairs=saturated_pairs,
    )
