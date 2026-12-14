"""Random clock/non-clock tree generator and vectorized JC69 sequence evolution simulator."""

import math

import numpy as np

from phylo.models import SequenceRecord, TreeNode

_BASE_ASCII = np.array([65, 67, 71, 84], dtype=np.uint8)  # A, C, G, T


def _resolve_rng(
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.random.Generator:
    """Return the provided Generator or create one from ``seed``."""
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def _scale_tree_heights(node: TreeNode, factor: float) -> None:
    """Multiply all node heights and branch lengths in-place by ``factor``."""
    node.height *= factor
    scaled_children: list[tuple[TreeNode, float]] = []
    for child, length in node.children:
        _scale_tree_heights(child, factor)
        scaled_children.append((child, length * factor))
    node.children = scaled_children


def _collect_and_apply_rates(
    node: TreeNode,
    rates: np.ndarray,
    idx_ref: list[int],
) -> None:
    """Apply rate multipliers to edges in preorder and recompute node heights."""
    if node.is_leaf or not node.children:
        node.height = 0.0
        return
    updated_children: list[tuple[TreeNode, float]] = []
    for child, length in node.children:
        rate = float(rates[idx_ref[0]])
        idx_ref[0] += 1
        _collect_and_apply_rates(child, rates, idx_ref)
        updated_children.append((child, length * rate))
    node.children = updated_children
    node.height = max(child.height + bl for child, bl in node.children)


def generate_random_tree(
    n_taxa: int,
    height: float = 0.5,
    sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> TreeNode:
    """Generate a random rooted binary tree with ``n_taxa`` leaves.

    When ``sigma == 0``, the tree obeys a strict molecular clock (ultrametric) with
    every root-to-leaf path summing to ``height``. When ``sigma > 0``, each branch
    length is scaled by an independent ``LogNormal(0, sigma^2)`` rate multiplier
    normalized to mean 1.0 across all edges.
    """
    if n_taxa < 2:
        raise ValueError(f"n_taxa must be >= 2, got {n_taxa}.")
    if height <= 0.0:
        raise ValueError(f"height must be > 0, got {height}.")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}.")

    gen = _resolve_rng(rng, seed)
    width = len(str(n_taxa))
    active: list[TreeNode] = [
        TreeNode(name=f"T{i:0{width}d}", children=[], height=0.0, is_leaf=True)
        for i in range(1, n_taxa + 1)
    ]

    curr_height = 0.0
    step = 0
    while len(active) > 1:
        step += 1
        k = len(active)
        dt = max(float(gen.exponential(1.0 / float(k))), 1e-12)
        curr_height += dt

        pair = gen.choice(k, size=2, replace=False)
        i, j = int(pair[0]), int(pair[1])
        if i > j:
            i, j = j, i
        node_i = active[i]
        node_j = active[j]
        merged = TreeNode(
            name=f"Anc{step}",
            children=[
                (node_i, curr_height - node_i.height),
                (node_j, curr_height - node_j.height),
            ],
            height=curr_height,
            is_leaf=False,
        )
        active = [nd for idx, nd in enumerate(active) if idx not in (i, j)]
        active.append(merged)

    root = active[0]
    if root.height > 0.0:
        _scale_tree_heights(root, height / root.height)

    if sigma > 0.0:
        num_edges = 2 * n_taxa - 2
        raw_rates = gen.lognormal(mean=0.0, sigma=sigma, size=num_edges)
        rates = raw_rates / float(np.mean(raw_rates))
        _collect_and_apply_rates(root, rates, [0])

    return root


def simulate_sequences(
    root: TreeNode,
    seq_length: int,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> list[SequenceRecord]:
    """Simulate aligned DNA sequences along ``root`` under the JC69 substitution model."""
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}.")

    gen = _resolve_rng(rng, seed)
    ancestral = gen.integers(0, 4, size=seq_length, dtype=np.int8)
    leaf_seqs: dict[str, np.ndarray] = {}

    def _evolve(node: TreeNode, parent_seq: np.ndarray) -> None:
        if node.is_leaf or not node.children:
            leaf_seqs[node.name] = parent_seq
            return
        for child, branch_len in node.children:
            if branch_len < 0.0:
                raise ValueError(
                    f"Branch length must be non-negative for sequence simulation, got {branch_len}."
                )
            p_mut = -0.75 * math.expm1(-(4.0 / 3.0) * branch_len)
            child_seq = parent_seq.copy()
            if p_mut > 0.0:
                mutate_mask = gen.random(seq_length) < p_mut
                n_mut = int(mutate_mask.sum())
                if n_mut > 0:
                    shifts = gen.integers(1, 4, size=n_mut, dtype=np.int8)
                    child_seq[mutate_mask] = (child_seq[mutate_mask] + shifts) & 3
            _evolve(child, child_seq)

    _evolve(root, ancestral)
    return [
        SequenceRecord(
            id=name,
            description="simulated JC69",
            sequence=_BASE_ASCII[leaf_seqs[name]].tobytes().decode("ascii"),
        )
        for name in sorted(leaf_seqs.keys())
    ]
