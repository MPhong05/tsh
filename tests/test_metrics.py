"""Unit tests for Robinson-Foulds distance and algorithm profiling."""

import tracemalloc

import pytest

from phylo.metrics import profile_algorithm, robinson_foulds
from phylo.models import TreeNode


def _leaf(name: str) -> TreeNode:
    return TreeNode(name=name, is_leaf=True)


def _node(name: str, *children: tuple[TreeNode, float]) -> TreeNode:
    return TreeNode(name=name, children=list(children), is_leaf=False)


def test_rf_identical_across_different_rootings_and_degree2_suppression() -> None:
    # Unrooted topology: ((A, B), C, (D, E))
    t_unrooted = _node(
        "R_unrooted",
        (_node("AB", (_leaf("A"), 0.1), (_leaf("B"), 0.1)), 0.2),
        (_leaf("C"), 0.3),
        (_node("DE", (_leaf("D"), 0.1), (_leaf("E"), 0.1)), 0.2),
    )
    # Rooted between A and rest (degree-2 root, suppresses root edge)
    t_rooted_a = _node(
        "R_A",
        (_leaf("A"), 0.05),
        (
            _node(
                "B_rest",
                (_leaf("B"), 0.1),
                (
                    _node(
                        "CDE",
                        (_leaf("C"), 0.3),
                        (_node("DE2", (_leaf("D"), 0.1), (_leaf("E"), 0.1)), 0.2),
                    ),
                    0.2,
                ),
            ),
            0.05,
        ),
    )
    res = robinson_foulds(t_unrooted, t_rooted_a)
    assert res.rf == 0
    assert res.max_rf == 4
    assert res.nrf == pytest.approx(0.0)
    assert len(res.shared_splits) == 2
    assert res.only_in_tree1 == set()
    assert res.only_in_tree2 == set()


def test_rf_partially_different_and_disjoint_trees() -> None:
    # Tree 1 (5 taxa): splits {A,B}|{C,D,E} and {D,E}|{A,B,C}
    t1 = _node(
        "R1",
        (_node("AB", (_leaf("A"), 1.0), (_leaf("B"), 1.0)), 1.0),
        (_leaf("C"), 1.0),
        (_node("DE", (_leaf("D"), 1.0), (_leaf("E"), 1.0)), 1.0),
    )
    # Tree 2 (5 taxa): splits {A,B}|{C,D,E} and {C,E}|{A,B,D} (1 shared, 1 different each)
    t2 = _node(
        "R2",
        (_node("AB", (_leaf("A"), 1.0), (_leaf("B"), 1.0)), 1.0),
        (_leaf("D"), 1.0),
        (_node("CE", (_leaf("C"), 1.0), (_leaf("E"), 1.0)), 1.0),
    )
    partial = robinson_foulds(t1, t2)
    assert partial.rf == 2
    assert partial.max_rf == 4
    assert partial.nrf == pytest.approx(0.5)
    assert len(partial.shared_splits) == 1
    assert len(partial.only_in_tree1) == 1
    assert len(partial.only_in_tree2) == 1

    # Completely disjoint 4-taxon trees: {A,B}|{C,D} vs {A,C}|{B,D}
    q1 = _node(
        "Q1",
        (_node("AB", (_leaf("A"), 1.0), (_leaf("B"), 1.0)), 1.0),
        (_node("CD", (_leaf("C"), 1.0), (_leaf("D"), 1.0)), 1.0),
    )
    q2 = _node(
        "Q2",
        (_node("AC", (_leaf("A"), 1.0), (_leaf("C"), 1.0)), 1.0),
        (_node("BD", (_leaf("B"), 1.0), (_leaf("D"), 1.0)), 1.0),
    )
    disjoint = robinson_foulds(q1, q2)
    assert disjoint.rf == 2
    assert disjoint.max_rf == 2
    assert disjoint.nrf == pytest.approx(1.0)
    assert disjoint.shared_splits == set()


def test_rf_small_trees_and_mismatched_leaves() -> None:
    # 3-taxon trees have 0 nontrivial unrooted splits -> max_rf == 0 -> nrf == 0.0
    s1 = _node("S1", (_leaf("A"), 1.0), (_leaf("B"), 1.0), (_leaf("C"), 1.0))
    s2 = _node("S2", (_node("AB", (_leaf("A"), 0.5), (_leaf("B"), 0.5)), 0.5), (_leaf("C"), 1.0))
    res = robinson_foulds(s1, s2)
    assert res.rf == 0
    assert res.max_rf == 0
    assert res.nrf == 0.0

    other = _node("S3", (_leaf("A"), 1.0), (_leaf("B"), 1.0), (_leaf("D"), 1.0))
    with pytest.raises(ValueError, match="different leaf sets"):
        robinson_foulds(s1, other)


def test_profile_algorithm_inactive_and_active_tracemalloc() -> None:
    def _work(n: int) -> list[int]:
        return [i * i for i in range(n)]

    was_active = tracemalloc.is_tracing()
    if was_active:
        tracemalloc.stop()

    out, ms, kb = profile_algorithm(_work, 2000)
    assert len(out) == 2000
    assert ms >= 0.0
    assert kb >= 0.0
    assert not tracemalloc.is_tracing()

    # Now test when outer tracemalloc session is already running
    tracemalloc.start()
    try:
        out2, ms2, kb2 = profile_algorithm(_work, 2000)
        assert len(out2) == 2000
        assert ms2 >= 0.0
        assert kb2 >= 0.0
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
