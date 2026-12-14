"""Deterministic Streamlit cache wrappers for distance, tree reconstruction, and reference checks."""

import numpy as np
import streamlit as st
from Bio.Phylo.BaseTree import Clade
from Bio.Phylo.TreeConstruction import DistanceMatrix as BioDistanceMatrix
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from phylo.algorithms import neighbor_joining, upgma, wpgma
from phylo.distance import DistanceResult, compute_distance_matrix
from phylo.metrics import robinson_foulds
from phylo.models import SequenceRecord, TreeNode, TreeResult
from phylo.tree_utils import patristic_distance_matrix


def records_cache_key(records: list[SequenceRecord]) -> tuple[tuple[str, str], ...]:
    """Return an immutable hashable key for aligned sequence records."""
    return tuple((rec.id, rec.sequence) for rec in records)


def matrix_cache_key(
    dist_result: DistanceResult,
) -> tuple[bytes, tuple[int, int], tuple[str, ...]]:
    """Return immutable hashable components for a DistanceResult matrix."""
    dm = np.ascontiguousarray(dist_result.matrix, dtype=np.float64)
    return dm.tobytes(), (int(dm.shape[0]), int(dm.shape[1])), tuple(dist_result.labels)


def _to_bio_distance_matrix(dm: np.ndarray, labels: list[str]) -> BioDistanceMatrix:
    """Convert a square NumPy distance matrix into Biopython's lower-triangular format."""
    lower = [[float(dm[i, j]) for j in range(i + 1)] for i in range(len(labels))]
    return BioDistanceMatrix(list(labels), lower)


def _bio_clade_to_treenode(clade: Clade) -> TreeNode:
    """Convert a Biopython Clade recursively into a TreeNode."""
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
    """Convert a SciPy linkage matrix into a rooted TreeNode hierarchy."""
    nodes: list[TreeNode] = [
        TreeNode(name=lbl, children=[], height=0.0, is_leaf=True) for lbl in labels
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


@st.cache_data(show_spinner=False, max_entries=64)
def cached_distance_matrix(
    seq_items: tuple[tuple[str, str], ...],
    metric: str,
    gap_mode: str,
) -> DistanceResult:
    """Compute and cache a DistanceResult keyed by immutable sequence tuples and parameters."""
    records = [SequenceRecord(id=sid, description="", sequence=seq) for sid, seq in seq_items]
    return compute_distance_matrix(
        records,
        metric=metric,
        gap_mode=gap_mode,
        strict_jc=False,
    )


@st.cache_data(show_spinner=False, max_entries=64)
def cached_reconstruct(
    algo: str,
    matrix_bytes: bytes,
    shape: tuple[int, int],
    labels: tuple[str, ...],
    clamp_negative: bool = False,
) -> TreeResult:
    """Reconstruct and cache a phylogenetic tree keyed by immutable matrix bytes and options."""
    dm = np.frombuffer(matrix_bytes, dtype=np.float64).reshape(shape).copy()
    label_list = list(labels)
    if algo == "UPGMA":
        return upgma(dm, label_list)
    if algo == "WPGMA":
        return wpgma(dm, label_list)
    if algo == "NJ":
        return neighbor_joining(dm, label_list, clamp_negative_branches=clamp_negative)
    raise ValueError(f"Unsupported algorithm '{algo}'.")


@st.cache_data(show_spinner=False, max_entries=64)
def cached_reference_validation(
    algo: str,
    matrix_bytes: bytes,
    shape: tuple[int, int],
    labels: tuple[str, ...],
    clamp_negative: bool = False,
) -> tuple[str, int, float, float, str]:
    """Compare reconstructed tree against SciPy or Biopython reference implementation."""
    dm = np.frombuffer(matrix_bytes, dtype=np.float64).reshape(shape).copy()
    label_list = list(labels)
    ours_root = cached_reconstruct(
        algo, matrix_bytes, shape, labels, clamp_negative
    ).root

    constructor = DistanceTreeConstructor()
    if algo == "UPGMA":
        ref_name = "SciPy hierarchical linkage (method='average')"
        ref_root = _scipy_linkage_to_treenode(
            linkage(squareform(dm, checks=False), method="average"),
            label_list,
        )
        note = (
            "Lưu ý: Bio.Phylo.DistanceTreeConstructor.upgma dùng trung bình đều kích thước cụm (WPGMA), "
            "nên UPGMA chuẩn được đối chiếu trực tiếp với scipy.cluster.hierarchy.linkage(method='average')."
        )
    elif algo == "WPGMA":
        ref_name = "SciPy linkage(method='weighted') & Biopython DistanceTreeConstructor.upgma"
        ref_root = _scipy_linkage_to_treenode(
            linkage(squareform(dm, checks=False), method="weighted"),
            label_list,
        )
        bio_node = _bio_clade_to_treenode(
            constructor.upgma(_to_bio_distance_matrix(dm, label_list)).root
        )
        bio_rf = robinson_foulds(ours_root, bio_node).rf
        bio_err = float(
            np.max(
                np.abs(
                    patristic_distance_matrix(ours_root, label_list)
                    - patristic_distance_matrix(bio_node, label_list)
                )
            )
        )
        note = (
            f"Đối chiếu chéo với Biopython upgma (WPGMA): "
            f"RF = {bio_rf}, sai số patristic tối đa = {bio_err:.2e}."
        )
    else:
        ref_name = "Biopython DistanceTreeConstructor.nj"
        ref_root = _bio_clade_to_treenode(
            constructor.nj(_to_bio_distance_matrix(dm, label_list)).root
        )
        note = "Biopython NJ giữ nguyên độ dài nhánh âm (nếu có) theo công thức Saitou–Nei gốc."

    rf_res = robinson_foulds(ours_root, ref_root)
    pat_ours = patristic_distance_matrix(ours_root, label_list)
    pat_ref = patristic_distance_matrix(ref_root, label_list)
    max_pat_err = float(np.max(np.abs(pat_ours - pat_ref)))
    return ref_name, rf_res.rf, rf_res.nrf, max_pat_err, note
