"""From-scratch implementations of UPGMA, WPGMA, and Neighbor-Joining with step tracing."""

from collections.abc import Callable

import numpy as np

from phylo.metrics import profile_algorithm
from phylo.models import MergeStep, TreeNode, TreeResult
from phylo.tree_utils import to_newick


def _validate_distance_input(
    distance_matrix: np.ndarray,
    labels: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Validate and copy a square, symmetric, finite distance matrix and taxon labels."""
    dm = np.asarray(distance_matrix, dtype=np.float64)
    if dm.ndim != 2 or dm.shape[0] != dm.shape[1]:
        raise ValueError(f"distance_matrix must be square 2D array, got shape {dm.shape}.")
    n = dm.shape[0]
    if n < 2:
        raise ValueError(f"At least 2 taxa are required to build a tree, got {n}.")
    if len(labels) != n:
        raise ValueError(
            f"Number of labels ({len(labels)}) must match matrix dimension ({n})."
        )
    if any(not lbl or not lbl.strip() for lbl in labels):
        raise ValueError("Taxon labels must be non-empty strings.")
    if len(set(labels)) != n:
        raise ValueError("Taxon labels must be unique.")
    if not np.all(np.isfinite(dm)):
        raise ValueError("distance_matrix contains NaN or infinite values.")
    if np.any(dm < -1e-12):
        raise ValueError("distance_matrix must be non-negative.")
    if not np.allclose(dm, dm.T, atol=1e-10):
        raise ValueError("distance_matrix must be symmetric.")
    if not np.allclose(np.diag(dm), 0.0, atol=1e-10):
        raise ValueError("distance_matrix diagonal must be zero.")

    clean_dm = 0.5 * (dm + dm.T)
    clean_dm = np.where(clean_dm < 0.0, 0.0, clean_dm)
    np.fill_diagonal(clean_dm, 0.0)
    return clean_dm, list(labels)


def _run_with_profiling(fn: Callable[[], TreeResult]) -> TreeResult:
    """Execute tree construction while populating runtime_ms and peak_memory_kb."""
    result, elapsed_ms, peak_kb = profile_algorithm(fn)
    result.runtime_ms = elapsed_ms
    result.peak_memory_kb = peak_kb
    return result


def _clean_branch(value: float, clamp_negative: bool = False) -> float:
    """Normalize -0.0 and optionally clamp negative branch lengths to 0.0."""
    if clamp_negative and value < 0.0:
        return 0.0
    return 0.0 if value == 0.0 else float(value)


def _find_min_offdiag(mat: np.ndarray) -> tuple[int, int]:
    """Return indices (i, j) with i < j minimizing off-diagonal entries of a symmetric matrix."""
    n = mat.shape[0]
    best_val = np.inf
    best_i, best_j = 0, 1
    for i in range(n):
        for j in range(i + 1, n):
            val = mat[i, j]
            if val < best_val:
                best_val = val
                best_i, best_j = i, j
    return best_i, best_j


def _agglomerative_cluster(
    distance_matrix: np.ndarray,
    labels: list[str],
    weighted: bool,
) -> TreeResult:
    """Run UPGMA (weighted=False) or WPGMA (weighted=True) with step-by-step trace."""
    dm, clean_labels = _validate_distance_input(distance_matrix, labels)
    algo_name = "WPGMA" if weighted else "UPGMA"
    prefix = "W" if weighted else "U"

    def _build() -> TreeResult:
        active_nodes = [
            TreeNode(name=lbl, children=[], height=0.0, is_leaf=True)
            for lbl in clean_labels
        ]
        cluster_sizes = [1] * len(clean_labels)
        current_dm = dm.copy()
        steps: list[MergeStep] = []
        step_idx = 0

        while len(active_nodes) > 1:
            step_idx += 1
            i, j = _find_min_offdiag(current_dm)
            d_ij = float(current_dm[i, j])
            h_u = d_ij / 2.0
            node_i = active_nodes[i]
            node_j = active_nodes[j]
            branch_i = _clean_branch(h_u - node_i.height, clamp_negative=True)
            branch_j = _clean_branch(h_u - node_j.height, clamp_negative=True)

            new_label = f"{prefix}{step_idx}"
            if weighted:
                formula_note = (
                    f"h({new_label}) = d({node_i.name}, {node_j.name})/2 = {d_ij:.6f}/2 = {h_u:.6f}; "
                    f"len({node_i.name}) = {branch_i:.6f}, len({node_j.name}) = {branch_j:.6f}; "
                    f"d({new_label}, k) = [d({node_i.name}, k) + d({node_j.name}, k)] / 2"
                )
            else:
                formula_note = (
                    f"h({new_label}) = d({node_i.name}, {node_j.name})/2 = {d_ij:.6f}/2 = {h_u:.6f}; "
                    f"len({node_i.name}) = {branch_i:.6f}, len({node_j.name}) = {branch_j:.6f}; "
                    f"d({new_label}, k) = [{cluster_sizes[i]}*d({node_i.name}, k) + "
                    f"{cluster_sizes[j]}*d({node_j.name}, k)] / {cluster_sizes[i] + cluster_sizes[j]}"
                )

            steps.append(
                MergeStep(
                    step_index=step_idx,
                    active_labels=[nd.name for nd in active_nodes],
                    distance_matrix=current_dm.copy(),
                    q_matrix=None,
                    merged_pair=(node_i.name, node_j.name),
                    new_node_label=new_label,
                    branch_lengths=(branch_i, branch_j),
                    formula_note=formula_note,
                )
            )

            u_node = TreeNode(
                name=new_label,
                children=[(node_i, branch_i), (node_j, branch_j)],
                height=h_u,
                is_leaf=False,
            )

            keep = [idx for idx in range(len(active_nodes)) if idx not in (i, j)]
            m_new = len(keep) + 1
            next_dm = np.zeros((m_new, m_new), dtype=np.float64)
            if keep:
                next_dm[: len(keep), : len(keep)] = current_dm[np.ix_(keep, keep)]
                size_i, size_j = cluster_sizes[i], cluster_sizes[j]
                for out_idx, k in enumerate(keep):
                    if weighted:
                        d_uk = 0.5 * (current_dm[i, k] + current_dm[j, k])
                    else:
                        d_uk = (
                            size_i * current_dm[i, k] + size_j * current_dm[j, k]
                        ) / float(size_i + size_j)
                    next_dm[out_idx, -1] = next_dm[-1, out_idx] = d_uk

            active_nodes = [active_nodes[k] for k in keep] + [u_node]
            cluster_sizes = [cluster_sizes[k] for k in keep] + [
                cluster_sizes[i] + cluster_sizes[j]
            ]
            current_dm = next_dm

        root = active_nodes[0]
        return TreeResult(
            algorithm=algo_name,
            root=root,
            is_rooted=True,
            newick=to_newick(root),
            steps=steps,
            runtime_ms=0.0,
            peak_memory_kb=0.0,
        )

    return _run_with_profiling(_build)


def upgma(distance_matrix: np.ndarray, labels: list[str]) -> TreeResult:
    """Reconstruct a rooted ultrametric tree using UPGMA."""
    return _agglomerative_cluster(distance_matrix, labels, weighted=False)


def wpgma(distance_matrix: np.ndarray, labels: list[str]) -> TreeResult:
    """Reconstruct a rooted ultrametric tree using WPGMA."""
    return _agglomerative_cluster(distance_matrix, labels, weighted=True)


def neighbor_joining(
    distance_matrix: np.ndarray,
    labels: list[str],
    clamp_negative_branches: bool = False,
) -> TreeResult:
    """Reconstruct an unrooted additive tree using Saitou & Nei's Neighbor-Joining."""
    dm, clean_labels = _validate_distance_input(distance_matrix, labels)

    def _build() -> TreeResult:
        active_nodes = [
            TreeNode(name=lbl, children=[], height=0.0, is_leaf=True)
            for lbl in clean_labels
        ]
        current_dm = dm.copy()
        steps: list[MergeStep] = []
        step_idx = 0

        if len(active_nodes) == 2:
            d_01 = float(current_dm[0, 1])
            half = _clean_branch(d_01 / 2.0, clamp_negative_branches)
            root = TreeNode(
                name="NJ1",
                children=[(active_nodes[0], half), (active_nodes[1], half)],
                height=0.0,
                is_leaf=False,
            )
            steps.append(
                MergeStep(
                    step_index=1,
                    active_labels=[active_nodes[0].name, active_nodes[1].name],
                    distance_matrix=current_dm.copy(),
                    q_matrix=None,
                    merged_pair=(active_nodes[0].name, active_nodes[1].name),
                    new_node_label="NJ1",
                    branch_lengths=(half, half),
                    formula_note=f"2 taxa: connect {active_nodes[0].name} and {active_nodes[1].name} with d = {d_01:.6f}",
                )
            )
            return TreeResult(
                algorithm="NJ",
                root=root,
                is_rooted=False,
                newick=to_newick(root),
                steps=steps,
                runtime_ms=0.0,
                peak_memory_kb=0.0,
            )

        while len(active_nodes) > 2:
            step_idx += 1
            n_curr = len(active_nodes)
            r = current_dm.sum(axis=1)
            q_mat = (n_curr - 2) * current_dm - r[:, None] - r[None, :]
            np.fill_diagonal(q_mat, 0.0)

            i, j = _find_min_offdiag(q_mat)
            d_ij = float(current_dm[i, j])
            delta_i_raw = 0.5 * d_ij + (float(r[i]) - float(r[j])) / (2.0 * (n_curr - 2))
            delta_j_raw = d_ij - delta_i_raw
            delta_i = _clean_branch(delta_i_raw, clamp_negative_branches)
            delta_j = _clean_branch(delta_j_raw, clamp_negative_branches)

            node_i = active_nodes[i]
            node_j = active_nodes[j]
            new_label = f"NJ{step_idx}"
            q_min = float(q_mat[i, j])
            formula_note = (
                f"N={n_curr}: min Q({node_i.name}, {node_j.name}) = {q_min:.6f}; "
                f"r[{node_i.name}]={r[i]:.6f}, r[{node_j.name}]={r[j]:.6f}; "
                f"delta({node_i.name}, {new_label}) = {delta_i:.6f}, "
                f"delta({node_j.name}, {new_label}) = {delta_j:.6f}"
            )

            steps.append(
                MergeStep(
                    step_index=step_idx,
                    active_labels=[nd.name for nd in active_nodes],
                    distance_matrix=current_dm.copy(),
                    q_matrix=q_mat.copy(),
                    merged_pair=(node_i.name, node_j.name),
                    new_node_label=new_label,
                    branch_lengths=(delta_i, delta_j),
                    formula_note=formula_note,
                )
            )

            u_node = TreeNode(
                name=new_label,
                children=[(node_i, delta_i), (node_j, delta_j)],
                height=0.0,
                is_leaf=False,
            )

            keep = [idx for idx in range(n_curr) if idx not in (i, j)]
            m_new = len(keep) + 1
            next_dm = np.zeros((m_new, m_new), dtype=np.float64)
            next_dm[: len(keep), : len(keep)] = current_dm[np.ix_(keep, keep)]
            for out_idx, k in enumerate(keep):
                d_uk = 0.5 * (current_dm[i, k] + current_dm[j, k] - d_ij)
                next_dm[out_idx, -1] = next_dm[-1, out_idx] = d_uk

            active_nodes = [active_nodes[k] for k in keep] + [u_node]
            current_dm = next_dm

        # Two nodes remain: active_nodes[0] (remaining taxon/subtree) and active_nodes[1] (last u_node)
        step_idx += 1
        rem_node, last_u = active_nodes[0], active_nodes[1]
        d_final_raw = float(current_dm[0, 1])
        d_final = _clean_branch(d_final_raw, clamp_negative_branches)

        steps.append(
            MergeStep(
                step_index=step_idx,
                active_labels=[rem_node.name, last_u.name],
                distance_matrix=current_dm.copy(),
                q_matrix=None,
                merged_pair=(rem_node.name, last_u.name),
                new_node_label=last_u.name,
                branch_lengths=(d_final, 0.0),
                formula_note=(
                    f"Final join (N=2): connect {rem_node.name} to {last_u.name} "
                    f"with branch length d({rem_node.name}, {last_u.name}) = {d_final:.6f}"
                ),
            )
        )

        # Attach rem_node as the 3rd child of last_u to form canonical degree-3 unrooted root
        last_u.children.append((rem_node, d_final))

        return TreeResult(
            algorithm="NJ",
            root=last_u,
            is_rooted=False,
            newick=to_newick(last_u),
            steps=steps,
            runtime_ms=0.0,
            peak_memory_kb=0.0,
        )

    return _run_with_profiling(_build)
