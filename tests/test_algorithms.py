"""Unit tests for from-scratch UPGMA, WPGMA, and Neighbor-Joining algorithms."""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from Bio import Phylo
from Bio.Phylo.BaseTree import Clade
from Bio.Phylo.TreeConstruction import DistanceMatrix as BioDistanceMatrix
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from phylo.algorithms import neighbor_joining, upgma, wpgma
from phylo.distance import compute_distance_matrix
from phylo.io_fasta import parse_fasta_file
from phylo.metrics import robinson_foulds
from phylo.models import TreeNode
from phylo.tree_utils import extract_unrooted_splits, patristic_distance_matrix

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_ultrametric_4x4_hand_calculated() -> None:
    # Exact ultrametric tree: ((A:1, B:1):2, (C:2, D:2):1) -> height 3
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 2.0, 6.0, 6.0],
            [2.0, 0.0, 6.0, 6.0],
            [6.0, 6.0, 0.0, 4.0],
            [6.0, 6.0, 4.0, 0.0],
        ]
    )
    expected_split = {frozenset((frozenset({"A", "B"}), frozenset({"C", "D"})))}

    for fn, expected_rooted in [(upgma, True), (wpgma, True), (neighbor_joining, False)]:
        res = fn(dm, labels)
        assert res.is_rooted is expected_rooted
        assert len(res.steps) == 3
        assert extract_unrooted_splits(res.root) == expected_split
        assert np.allclose(patristic_distance_matrix(res.root, labels), dm)
        parsed = Phylo.read(StringIO(res.newick), "newick")
        assert sorted(t.name for t in parsed.get_terminals()) == labels


def test_additive_non_ultrametric_4x4_nj_succeeds_upgma_fails() -> None:
    # Classic Felsenstein-zone 4-taxon additive tree: ((A:0.1, B:0.6):0.05, C:0.1, D:0.6)
    # Smallest pairwise distance is d(A, C)=0.25, causing UPGMA to misgroup {A, C}|{B, D}.
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 0.7, 0.25, 0.75],
            [0.7, 0.0, 0.75, 1.25],
            [0.25, 0.75, 0.0, 0.7],
            [0.75, 1.25, 0.7, 0.0],
        ]
    )
    true_split = {frozenset((frozenset({"A", "B"}), frozenset({"C", "D"})))}

    nj_res = neighbor_joining(dm, labels)
    assert extract_unrooted_splits(nj_res.root) == true_split
    assert np.allclose(patristic_distance_matrix(nj_res.root, labels), dm)
    assert len(nj_res.root.children) == 3

    upgma_res = upgma(dm, labels)
    assert extract_unrooted_splits(upgma_res.root) != true_split


def test_upgma_vs_wpgma_cluster_size_weighting() -> None:
    # Cluster {A, B} of size 2 merges first (d=2).
    # Distances to C: d(A,C)=6, d(B,C)=10 -> UPGMA=(6+10)/2=8, WPGMA=(6+10)/2=8.
    # Next {A,B} merges with D? Let's make size-2 cluster {A,B} merge with {C} (size 1):
    # UPGMA weights 2/3 and 1/3 toward D vs WPGMA 1/2 and 1/2!
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 2.0, 4.0, 12.0],
            [2.0, 0.0, 4.0, 12.0],
            [4.0, 4.0, 0.0, 6.0],
            [12.0, 12.0, 6.0, 0.0],
        ]
    )
    u_res = upgma(dm, labels)
    w_res = wpgma(dm, labels)
    # Step 1: (A, B) -> U1/W1 (height 1.0). Remaining: C, D, U1/W1.
    # Step 2: d(U1, C)=4, d(U1, D)=12, d(C, D)=6 -> merges (C, U1) -> U2/W2 (height 2.0).
    # Step 3: UPGMA d(U2, D) = (1*6 + 2*12)/3 = 10.0 (height 5.0).
    #         WPGMA d(W2, D) = (6 + 12)/2 = 9.0 (height 4.5).
    assert u_res.steps[2].distance_matrix[0, 1] == pytest.approx(10.0)
    assert w_res.steps[2].distance_matrix[0, 1] == pytest.approx(9.0)
    assert u_res.root.height == pytest.approx(5.0)
    assert w_res.root.height == pytest.approx(4.5)


def test_merge_step_traces_structure() -> None:
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 2.0, 4.0, 5.0],
            [2.0, 0.0, 4.0, 5.0],
            [4.0, 4.0, 0.0, 3.0],
            [5.0, 5.0, 3.0, 0.0],
        ]
    )
    u_res = upgma(dm, labels)
    assert len(u_res.steps) == 3
    for idx, step in enumerate(u_res.steps, start=1):
        assert step.step_index == idx
        assert step.q_matrix is None
        assert step.distance_matrix.shape == (5 - idx, 5 - idx)
        assert len(step.active_labels) == 5 - idx
        assert step.formula_note

    nj_res = neighbor_joining(dm, labels)
    assert len(nj_res.steps) == 3
    assert nj_res.steps[0].q_matrix is not None
    assert nj_res.steps[0].q_matrix.shape == (4, 4)
    assert nj_res.steps[1].q_matrix is not None
    assert nj_res.steps[1].q_matrix.shape == (3, 3)
    assert nj_res.steps[2].q_matrix is None
    assert nj_res.steps[2].distance_matrix.shape == (2, 2)


def test_nj_negative_branch_clamping_option() -> None:
    # Non-additive matrix producing negative NJ branch lengths (delta = -1.75)
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 1.0, 1.0, 10.0],
            [1.0, 0.0, 10.0, 1.0],
            [1.0, 10.0, 0.0, 10.0],
            [10.0, 1.0, 10.0, 0.0],
        ]
    )
    unclamped = neighbor_joining(dm, labels, clamp_negative_branches=False)
    clamped = neighbor_joining(dm, labels, clamp_negative_branches=True)

    raw_branches = [b for step in unclamped.steps for b in step.branch_lengths]
    clamped_branches = [b for step in clamped.steps for b in step.branch_lengths]
    assert any(b < 0.0 for b in raw_branches)
    assert all(b >= 0.0 for b in clamped_branches)
    # Also verify TreeNode branch lengths directly
    assert any(length < 0.0 for _, length in unclamped.root.children) or any(
        length < 0.0 for child, _ in unclamped.root.children for _, length in child.children
    )
    assert all(
        length >= 0.0
        for child, length in clamped.root.children
        for length in [length, *(c_len for _, c_len in child.children)]
    )


def test_two_taxa_edge_case_and_validation_errors() -> None:
    dm2 = np.array([[0.0, 0.4], [0.4, 0.0]])
    for fn in (upgma, wpgma, neighbor_joining):
        res = fn(dm2, ["X", "Y"])
        assert len(res.steps) == 1
        assert patristic_distance_matrix(res.root, ["X", "Y"])[0, 1] == pytest.approx(0.4)
        Phylo.read(StringIO(res.newick), "newick")

    with pytest.raises(ValueError, match="NaN"):
        upgma(np.array([[0.0, np.nan], [np.nan, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="non-negative"):
        upgma(np.array([[0.0, -0.25], [-0.25, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="non-negative"):
        neighbor_joining(np.array([[0.0, -1e-6], [-1e-6, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="symmetric"):
        upgma(np.array([[0.0, 1.0], [2.0, 0.0]]), ["A", "B"])
    with pytest.raises(ValueError, match="At least 2"):
        neighbor_joining(np.array([[0.0]]), ["A"])


def test_tiny_negative_floating_noise_clamped_to_zero() -> None:
    dm_noise = np.array([[0.0, -5e-13], [-5e-13, 0.0]])
    res = upgma(dm_noise, ["A", "B"])
    assert res.steps[0].distance_matrix[0, 1] == 0.0
    assert patristic_distance_matrix(res.root, ["A", "B"])[0, 1] == 0.0


def test_non_clock_fast_sample_upgma_vs_nj() -> None:
    records = parse_fasta_file(SAMPLES_DIR / "non_clock_fast.fasta")
    dist = compute_distance_matrix(records, metric="jc", gap_mode="pairwise")

    u_res = upgma(dist.matrix, dist.labels)
    nj_res = neighbor_joining(dist.matrix, dist.labels)

    expected_true_splits = {
        frozenset((frozenset({"Alpha", "Beta"}), frozenset({"Gamma", "Delta_Fast", "Epsilon"}))),
        frozenset((frozenset({"Delta_Fast", "Epsilon"}), frozenset({"Alpha", "Beta", "Gamma"}))),
    }
    wrong_upgma_split = frozenset(
        (frozenset({"Gamma", "Epsilon"}), frozenset({"Alpha", "Beta", "Delta_Fast"}))
    )

    assert extract_unrooted_splits(nj_res.root) == expected_true_splits
    assert wrong_upgma_split in extract_unrooted_splits(u_res.root)
    assert extract_unrooted_splits(u_res.root) != expected_true_splits


def _to_bio_distance_matrix(dm: np.ndarray, labels: list[str]) -> BioDistanceMatrix:
    lower = [[float(dm[i, j]) for j in range(i + 1)] for i in range(len(labels))]
    return BioDistanceMatrix(list(labels), lower)


def _bio_clade_to_treenode(clade: Clade) -> TreeNode:
    children = [
        (_bio_clade_to_treenode(child), float(child.branch_length or 0.0))
        for child in clade.clades
    ]
    return TreeNode(
        name=clade.name or "",
        children=children,
        height=0.0,
        is_leaf=clade.is_terminal(),
    )


def _scipy_linkage_to_treenode(z_mat: np.ndarray, labels: list[str]) -> TreeNode:
    nodes: list[TreeNode] = [
        TreeNode(name=lbl, children=[], height=0.0, is_leaf=True)
        for lbl in labels
    ]
    for step_idx, row in enumerate(z_mat):
        idx1, idx2, merge_dist = int(row[0]), int(row[1]), float(row[2])
        height = merge_dist / 2.0
        c1, c2 = nodes[idx1], nodes[idx2]
        nodes.append(
            TreeNode(
                name=f"SciPy_{step_idx + 1}",
                children=[(c1, height - c1.height), (c2, height - c2.height)],
                height=height,
                is_leaf=False,
            )
        )
    return nodes[-1]


def _random_non_tied_dm(seed: int, n: int) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.05, 0.85, size=(n, n))
    dm = 0.5 * (raw + raw.T)
    np.fill_diagonal(dm, 0.0)
    return dm, [f"T{i}" for i in range(n)]


def test_cross_check_nj_against_biopython() -> None:
    constructor = DistanceTreeConstructor()
    cases: list[tuple[np.ndarray, list[str]]] = [
        _random_non_tied_dm(seed=101, n=5),
        _random_non_tied_dm(seed=202, n=7),
        _random_non_tied_dm(seed=303, n=9),
    ]
    for fname in ("clock_equal.fasta", "non_clock_fast.fasta", "16s_rrna_demo.fasta"):
        dist = compute_distance_matrix(
            parse_fasta_file(SAMPLES_DIR / fname), metric="jc", gap_mode="pairwise"
        )
        cases.append((dist.matrix, dist.labels))

    for dm, labels in cases:
        ours = neighbor_joining(dm, labels, clamp_negative_branches=False)
        bio_tree = constructor.nj(_to_bio_distance_matrix(dm, labels))
        bio_node = _bio_clade_to_treenode(bio_tree.root)

        rf_res = robinson_foulds(ours.root, bio_node)
        assert rf_res.rf == 0
        pat_ours = patristic_distance_matrix(ours.root, labels)
        pat_bio = patristic_distance_matrix(bio_node, labels)
        assert np.max(np.abs(pat_ours - pat_bio)) < 1e-6


def test_cross_check_upgma_against_scipy_average_and_biopython_ultrametric() -> None:
    constructor = DistanceTreeConstructor()

    # Non-tied ultrametric 6x6 matrix (unique merge distances at every step)
    labels_u = ["A", "B", "C", "D", "E", "F"]
    dm_u = np.array(
        [
            [0.0, 0.10, 0.30, 0.80, 0.80, 0.80],
            [0.10, 0.0, 0.30, 0.80, 0.80, 0.80],
            [0.30, 0.30, 0.0, 0.80, 0.80, 0.80],
            [0.80, 0.80, 0.80, 0.0, 0.16, 0.44],
            [0.80, 0.80, 0.80, 0.16, 0.0, 0.44],
            [0.80, 0.80, 0.80, 0.44, 0.44, 0.0],
        ]
    )
    ours_u = upgma(dm_u, labels_u)
    bio_u = _bio_clade_to_treenode(constructor.upgma(_to_bio_distance_matrix(dm_u, labels_u)).root)
    scipy_u = _scipy_linkage_to_treenode(linkage(squareform(dm_u), method="average"), labels_u)
    assert robinson_foulds(ours_u.root, bio_u).rf == 0
    assert robinson_foulds(ours_u.root, scipy_u).rf == 0
    assert np.max(np.abs(patristic_distance_matrix(ours_u.root, labels_u) - patristic_distance_matrix(bio_u, labels_u))) < 1e-6
    assert np.max(np.abs(patristic_distance_matrix(ours_u.root, labels_u) - patristic_distance_matrix(scipy_u, labels_u))) < 1e-6

    # General non-ultrametric cases: our size-weighted UPGMA matches SciPy method="average"
    general_cases: list[tuple[np.ndarray, list[str]]] = [
        _random_non_tied_dm(seed=11, n=5),
        _random_non_tied_dm(seed=22, n=7),
        _random_non_tied_dm(seed=33, n=9),
    ]
    for fname in ("clock_equal.fasta", "non_clock_fast.fasta", "16s_rrna_demo.fasta"):
        dist = compute_distance_matrix(
            parse_fasta_file(SAMPLES_DIR / fname), metric="jc", gap_mode="pairwise"
        )
        general_cases.append((dist.matrix, dist.labels))

    for dm, labels in general_cases:
        ours = upgma(dm, labels)
        scipy_avg = _scipy_linkage_to_treenode(linkage(squareform(dm), method="average"), labels)
        assert robinson_foulds(ours.root, scipy_avg).rf == 0
        pat_ours = patristic_distance_matrix(ours.root, labels)
        pat_scipy = patristic_distance_matrix(scipy_avg, labels)
        assert np.max(np.abs(pat_ours - pat_scipy)) < 1e-6

    # Documented Biopython quirk: DistanceTreeConstructor.upgma computes (d_ik + d_jk)/2
    # without cluster-size weighting (i.e. WPGMA rather than true UPGMA).
    dm_diff = np.array(
        [
            [0.0, 2.0, 4.0, 12.0],
            [2.0, 0.0, 4.0, 12.0],
            [4.0, 4.0, 0.0, 6.0],
            [12.0, 12.0, 6.0, 0.0],
        ]
    )
    bio_quorum = _bio_clade_to_treenode(
        constructor.upgma(_to_bio_distance_matrix(dm_diff, ["A", "B", "C", "D"])).root
    )
    assert np.max(np.abs(patristic_distance_matrix(wpgma(dm_diff, ["A", "B", "C", "D"]).root, ["A", "B", "C", "D"]) - patristic_distance_matrix(bio_quorum, ["A", "B", "C", "D"]))) < 1e-6


def test_cross_check_wpgma_against_scipy_weighted() -> None:
    constructor = DistanceTreeConstructor()
    cases: list[tuple[np.ndarray, list[str]]] = [
        _random_non_tied_dm(seed=404, n=5),
        _random_non_tied_dm(seed=505, n=7),
        _random_non_tied_dm(seed=606, n=9),
    ]
    for fname in ("clock_equal.fasta", "non_clock_fast.fasta", "16s_rrna_demo.fasta"):
        dist = compute_distance_matrix(
            parse_fasta_file(SAMPLES_DIR / fname), metric="jc", gap_mode="pairwise"
        )
        cases.append((dist.matrix, dist.labels))

    for dm, labels in cases:
        ours = wpgma(dm, labels)
        scipy_w = _scipy_linkage_to_treenode(linkage(squareform(dm), method="weighted"), labels)
        bio_w = _bio_clade_to_treenode(constructor.upgma(_to_bio_distance_matrix(dm, labels)).root)

        assert robinson_foulds(ours.root, scipy_w).rf == 0
        assert robinson_foulds(ours.root, bio_w).rf == 0
        pat_ours = patristic_distance_matrix(ours.root, labels)
        assert np.max(np.abs(pat_ours - patristic_distance_matrix(scipy_w, labels))) < 1e-6
        assert np.max(np.abs(pat_ours - patristic_distance_matrix(bio_w, labels))) < 1e-6
