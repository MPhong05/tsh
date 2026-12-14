"""Unit and statistical tests for JC69 simulator and benchmark suite."""

import math

import numpy as np
import pytest

from phylo.benchmark import paired_wilcoxon_test, run_benchmark
from phylo.distance import compute_distance_matrix
from phylo.models import TreeNode
from phylo.simulator import generate_random_tree, simulate_sequences
from phylo.tree_utils import to_newick


def _root_to_leaf_distances(node: TreeNode, acc: float = 0.0) -> list[float]:
    if node.is_leaf or not node.children:
        return [acc]
    out: list[float] = []
    for child, length in node.children:
        out.extend(_root_to_leaf_distances(child, acc + length))
    return out


def test_seed_reproducibility_tree_and_sequences() -> None:
    t1 = generate_random_tree(n_taxa=10, height=0.5, sigma=0.4, seed=777)
    t2 = generate_random_tree(n_taxa=10, height=0.5, sigma=0.4, seed=777)
    assert to_newick(t1) == to_newick(t2)

    s1 = simulate_sequences(t1, seq_length=500, seed=888)
    s2 = simulate_sequences(t2, seq_length=500, seed=888)
    assert s1 == s2
    assert len(s1) == 10
    assert all(len(r.sequence) == 500 for r in s1)
    assert all(set(r.sequence) <= {"A", "C", "G", "T"} for r in s1)


def test_ultrametric_sigma_zero_and_non_clock_sigma_positive() -> None:
    clock_tree = generate_random_tree(n_taxa=12, height=0.6, sigma=0.0, seed=123)
    dists_clock = _root_to_leaf_distances(clock_tree)
    assert len(dists_clock) == 12
    assert all(abs(d - 0.6) < 1e-9 for d in dists_clock)

    non_clock_tree = generate_random_tree(n_taxa=12, height=0.6, sigma=1.0, seed=123)
    dists_non_clock = _root_to_leaf_distances(non_clock_tree)
    assert np.std(dists_non_clock) > 0.05


def test_jc69_empirical_substitution_rate_large_l() -> None:
    # Two leaves separated by total branch length t = 0.30
    root = TreeNode(
        name="Root",
        children=[
            (TreeNode(name="A", is_leaf=True), 0.15),
            (TreeNode(name="B", is_leaf=True), 0.15),
        ],
        height=0.15,
    )
    records = simulate_sequences(root, seq_length=40_000, seed=2026)
    dist = compute_distance_matrix(records, metric="p")
    expected_p = 0.75 * (1.0 - math.exp(-(4.0 / 3.0) * 0.30))
    assert dist.matrix[0, 1] == pytest.approx(expected_p, abs=0.01)

    # Check roughly uniform base frequencies (~0.25 each)
    seq_a = records[0].sequence
    for base in "ACGT":
        assert seq_a.count(base) / len(seq_a) == pytest.approx(0.25, abs=0.015)


def test_benchmark_clock_vs_non_clock_acceptance() -> None:
    progress_calls: list[tuple[int, int, str]] = []
    res = run_benchmark(
        n_taxa_list=[8],
        seq_lengths=[2000],
        sigmas=[0.0, 1.0],
        replicates=30,
        seed=42,
        tree_height=0.5,
        progress_callback=lambda done, total, msg: progress_calls.append((done, total, msg)),
    )

    assert len(progress_calls) == 60
    assert progress_calls[-1][0] == 60 and progress_calls[-1][1] == 60
    assert len(res.raw_df) == 2 * 30 * 3
    assert len(res.summary_df) == 2 * 3
    assert len(res.wilcoxon_df) == 2 * 3

    # Check sigma == 0.0: all 3 algorithms near zero nRF
    s0 = res.summary_df[res.summary_df["sigma"] == 0.0].set_index("algorithm")
    for algo in ("UPGMA", "WPGMA", "NJ"):
        assert s0.loc[algo, "nrf_mean"] < 0.05

    # Check sigma == 1.0: NJ substantially outperforms UPGMA & WPGMA with p < 0.05
    s1 = res.summary_df[res.summary_df["sigma"] == 1.0].set_index("algorithm")
    assert s1.loc["NJ", "nrf_mean"] < s1.loc["UPGMA", "nrf_mean"] - 0.15
    assert s1.loc["NJ", "nrf_mean"] < s1.loc["WPGMA", "nrf_mean"] - 0.15

    w1 = res.wilcoxon_df[res.wilcoxon_df["sigma"] == 1.0].set_index("comparison")
    assert w1.loc["NJ vs UPGMA", "p_value"] < 0.05
    assert w1.loc["NJ vs WPGMA", "p_value"] < 0.05


def test_paired_wilcoxon_all_zero_diff_safe() -> None:
    stat, p_val = paired_wilcoxon_test([0.1, 0.2, 0.0, 0.3], [0.1, 0.2, 0.0, 0.3])
    assert stat == 0.0
    assert p_val == 1.0


def test_simulator_and_benchmark_validation_errors() -> None:
    with pytest.raises(ValueError, match="n_taxa"):
        generate_random_tree(n_taxa=1)
    with pytest.raises(ValueError, match="height"):
        generate_random_tree(n_taxa=4, height=0.0)
    with pytest.raises(ValueError, match="sigma"):
        generate_random_tree(n_taxa=4, sigma=-0.1)

    t = generate_random_tree(n_taxa=4, seed=1)
    with pytest.raises(ValueError, match="seq_length"):
        simulate_sequences(t, seq_length=0)

    with pytest.raises(ValueError, match="replicates"):
        run_benchmark([4], [100], [0.0], replicates=0)


def test_benchmark_saturated_pairs_tracking() -> None:
    normal_res = run_benchmark(
        n_taxa_list=[6],
        seq_lengths=[300],
        sigmas=[0.0],
        replicates=3,
        seed=11,
        tree_height=0.3,
        metric="jc",
    )
    assert normal_res.saturated_pairs == 0

    saturated_res = run_benchmark(
        n_taxa_list=[8],
        seq_lengths=[100],
        sigmas=[0.5],
        replicates=5,
        seed=11,
        tree_height=6.0,
        metric="jc",
    )
    assert saturated_res.saturated_pairs > 0
