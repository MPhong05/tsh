"""Unit tests for Newick export, unrooted splits, patristic distances, and midpoint rooting."""

from io import StringIO

import numpy as np
import pytest
from Bio import Phylo

from phylo.models import TreeNode
from phylo.tree_utils import (
    extract_unrooted_splits,
    midpoint_root,
    patristic_distance_matrix,
    to_newick,
)


def _sample_rooted_tree() -> TreeNode:
    a = TreeNode(name="A", is_leaf=True)
    b = TreeNode(name="B", is_leaf=True)
    c = TreeNode(name="C", is_leaf=True)
    d = TreeNode(name="D", is_leaf=True)
    ab = TreeNode(name="U1", children=[(a, 0.1), (b, 0.1)], height=0.1)
    cd = TreeNode(name="U2", children=[(c, 0.2), (d, 0.2)], height=0.2)
    return TreeNode(name="Root", children=[(ab, 0.3), (cd, 0.2)], height=0.4)


def _sample_unrooted_nj_tree() -> TreeNode:
    a = TreeNode(name="A", is_leaf=True)
    b = TreeNode(name="B", is_leaf=True)
    c = TreeNode(name="C", is_leaf=True)
    d = TreeNode(name="D", is_leaf=True)
    ab = TreeNode(name="NJ1", children=[(a, 0.1), (b, 0.1)])
    # Degree-3 root: (ab:0.5, C:0.2, D:0.2)
    return TreeNode(name="NJ2", children=[(ab, 0.5), (c, 0.2), (d, 0.2)])


def test_to_newick_and_biopython_roundtrip() -> None:
    rooted = _sample_rooted_tree()
    nwk = to_newick(rooted, precision=4)
    assert nwk == "((A:0.1000,B:0.1000):0.3000,(C:0.2000,D:0.2000):0.2000);"
    parsed = Phylo.read(StringIO(nwk), "newick")
    assert sorted(t.name for t in parsed.get_terminals()) == ["A", "B", "C", "D"]

    unrooted = _sample_unrooted_nj_tree()
    nwk_nj = to_newick(unrooted, precision=3)
    assert nwk_nj == "((A:0.100,B:0.100):0.500,C:0.200,D:0.200);"
    parsed_nj = Phylo.read(StringIO(nwk_nj), "newick")
    assert sorted(t.name for t in parsed_nj.get_terminals()) == ["A", "B", "C", "D"]


def test_to_newick_quotes_special_labels_and_normalizes_neg_zero() -> None:
    a = TreeNode(name="Taxon 1", is_leaf=True)
    b = TreeNode(name="B", is_leaf=True)
    root = TreeNode(name="R", children=[(a, -0.0), (b, 0.25)])
    nwk = to_newick(root, precision=2)
    assert nwk == "('Taxon 1':0.00,B:0.25);"


def test_extract_unrooted_splits_rooted_vs_unrooted() -> None:
    rooted = _sample_rooted_tree()
    unrooted = _sample_unrooted_nj_tree()
    expected = {frozenset((frozenset({"A", "B"}), frozenset({"C", "D"})))}
    assert extract_unrooted_splits(rooted) == expected
    assert extract_unrooted_splits(unrooted) == expected

    # Fewer than 4 leaves -> no nontrivial unrooted splits
    small = TreeNode(
        name="R",
        children=[
            (TreeNode(name="A", is_leaf=True), 0.1),
            (TreeNode(name="B", is_leaf=True), 0.1),
            (TreeNode(name="C", is_leaf=True), 0.2),
        ],
    )
    assert extract_unrooted_splits(small) == set()


def test_patristic_distance_matrix() -> None:
    tree = _sample_unrooted_nj_tree()
    labels = ["A", "B", "C", "D"]
    pat = patristic_distance_matrix(tree, labels)
    expected = np.array(
        [
            [0.0, 0.2, 0.8, 0.8],
            [0.2, 0.0, 0.8, 0.8],
            [0.8, 0.8, 0.0, 0.4],
            [0.8, 0.8, 0.4, 0.0],
        ]
    )
    assert np.allclose(pat, expected)

    with pytest.raises(ValueError, match="not found"):
        patristic_distance_matrix(tree, ["A", "MISSING"])


def test_midpoint_root_preserves_splits_and_patristic_without_mutating() -> None:
    nj_tree = _sample_unrooted_nj_tree()
    orig_newick = to_newick(nj_tree)
    rooted_copy = midpoint_root(nj_tree)

    assert to_newick(nj_tree) == orig_newick
    assert len(rooted_copy.children) == 2
    assert extract_unrooted_splits(rooted_copy) == extract_unrooted_splits(nj_tree)

    labels = ["A", "B", "C", "D"]
    assert np.allclose(
        patristic_distance_matrix(rooted_copy, labels),
        patristic_distance_matrix(nj_tree, labels),
    )

    # Also verify midpoint rooting on an already-rooted asymmetric tree
    rooted = _sample_rooted_tree()
    re_rooted = midpoint_root(rooted)
    assert len(re_rooted.children) == 2
    assert extract_unrooted_splits(re_rooted) == extract_unrooted_splits(rooted)
    assert np.allclose(
        patristic_distance_matrix(re_rooted, labels),
        patristic_distance_matrix(rooted, labels),
    )
