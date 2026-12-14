"""Phylogenetic tree utilities: Newick export, unrooted splits, patristic distances, midpoint rooting."""

from collections import deque

import numpy as np

from phylo.models import TreeNode

_NEWICK_SPECIAL = set(" \t\r\n:;(),[]'")


def _format_newick_label(label: str) -> str:
    """Format a taxon label for Newick, single-quoting only if special characters appear."""
    if not label:
        return "''"
    if any(ch in _NEWICK_SPECIAL for ch in label):
        escaped = label.replace("'", "''")
        return f"'{escaped}'"
    return label


def _clean_zero(value: float) -> float:
    """Normalize signed negative zero to +0.0."""
    return 0.0 if value == 0.0 else float(value)


def to_newick(node: TreeNode, precision: int = 6) -> str:
    """Serialize a TreeNode hierarchy into a standard Newick string ending with ';'."""
    if precision < 0:
        raise ValueError(f"precision must be non-negative, got {precision}.")

    def _format_subtree(current: TreeNode) -> str:
        if current.is_leaf or not current.children:
            return _format_newick_label(current.name)
        parts: list[str] = []
        for child, length in current.children:
            clean_len = _clean_zero(length)
            if abs(clean_len) < 0.5 * (10.0 ** (-precision)):
                clean_len = 0.0
            parts.append(f"{_format_subtree(child)}:{clean_len:.{precision}f}")
        return f"({','.join(parts)})"

    return f"{_format_subtree(node)};"


def _build_undirected_graph(
    root: TreeNode,
) -> tuple[list[TreeNode], list[list[tuple[int, float]]], dict[str, int]]:
    """Build an indexed undirected weighted adjacency list from a TreeNode tree."""
    nodes: list[TreeNode] = []
    adj: list[list[tuple[int, float]]] = []
    leaf_to_idx: dict[str, int] = {}

    def _visit(current: TreeNode, parent_idx: int | None, branch_len: float) -> None:
        idx = len(nodes)
        nodes.append(current)
        adj.append([])
        if parent_idx is not None:
            w = float(branch_len)
            adj[idx].append((parent_idx, w))
            adj[parent_idx].append((idx, w))
        if current.is_leaf or not current.children:
            if current.name in leaf_to_idx:
                raise ValueError(f"Duplicate leaf label '{current.name}' in tree.")
            leaf_to_idx[current.name] = idx
        else:
            for child, length in current.children:
                _visit(child, idx, length)

    _visit(root, None, 0.0)
    if not leaf_to_idx:
        raise ValueError("Tree contains no leaves.")
    return nodes, adj, leaf_to_idx


def extract_unrooted_splits(root: TreeNode) -> set[frozenset[frozenset[str]]]:
    """Extract all nontrivial unrooted bipartitions from a rooted or unrooted tree.

    Degree-2 root nodes are effectively suppressed because both incident edges yield
    the same bipartition, which collapses in the returned set. Trivial splits where
    either side has fewer than 2 leaves are excluded.
    """
    nodes, adj, leaf_to_idx = _build_undirected_graph(root)
    all_leaves = frozenset(leaf_to_idx.keys())
    if len(all_leaves) < 4:
        return set()

    idx_to_leaf: dict[int, str] = {idx: name for name, idx in leaf_to_idx.items()}
    splits: set[frozenset[frozenset[str]]] = set()

    for u in range(len(nodes)):
        for v, _ in adj[u]:
            if u >= v:
                continue
            # Collect leaves reachable from u without crossing edge (u, v)
            side_u: set[str] = set()
            queue: deque[int] = deque([u])
            visited = {u, v}
            while queue:
                curr = queue.popleft()
                if curr in idx_to_leaf:
                    side_u.add(idx_to_leaf[curr])
                for nxt, _ in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

            side_u_frozen = frozenset(side_u)
            side_v_frozen = all_leaves - side_u_frozen
            if len(side_u_frozen) >= 2 and len(side_v_frozen) >= 2:
                splits.add(frozenset((side_u_frozen, side_v_frozen)))

    return splits


def patristic_distance_matrix(root: TreeNode, labels: list[str]) -> np.ndarray:
    """Compute pairwise patristic (path-length) distances between leaves in ``labels``."""
    nodes, adj, leaf_to_idx = _build_undirected_graph(root)
    n = len(labels)
    if n == 0:
        raise ValueError("labels must be non-empty.")

    missing = [lbl for lbl in labels if lbl not in leaf_to_idx]
    if missing:
        raise ValueError(f"Labels not found in tree: {', '.join(missing)}.")

    mat = np.zeros((n, n), dtype=np.float64)
    num_nodes = len(nodes)

    for i, lbl_i in enumerate(labels):
        start_idx = leaf_to_idx[lbl_i]
        dists = np.full(num_nodes, np.nan, dtype=np.float64)
        dists[start_idx] = 0.0
        queue: deque[int] = deque([start_idx])
        while queue:
            curr = queue.popleft()
            curr_d = dists[curr]
            for nxt, w in adj[curr]:
                if np.isnan(dists[nxt]):
                    dists[nxt] = curr_d + w
                    queue.append(nxt)

        for j in range(i + 1, n):
            d_ij = float(dists[leaf_to_idx[labels[j]]])
            mat[i, j] = mat[j, i] = d_ij

    return mat


def _clone_tree(node: TreeNode) -> TreeNode:
    """Deep-copy a TreeNode hierarchy without mutating the original."""
    return TreeNode(
        name=node.name,
        children=[(_clone_tree(child), float(length)) for child, length in node.children],
        height=float(node.height),
        is_leaf=node.is_leaf,
    )


def midpoint_root(root: TreeNode) -> TreeNode:
    """Return a midpoint-rooted copy of a tree without mutating the input tree.

    Useful for visualizing unrooted Neighbor-Joining trees in rectangular layouts while
    leaving the underlying unrooted topology (splits) and patristic distances unchanged.
    """
    nodes, adj, leaf_to_idx = _build_undirected_graph(root)
    if len(leaf_to_idx) <= 1:
        return _clone_tree(root)

    leaf_indices = list(leaf_to_idx.values())
    num_nodes = len(nodes)

    # Find diameter pair of leaves using effective non-negative traversal for path finding,
    # while recording actual path distances for midpoint placement.
    best_dist = -1.0
    best_pair = (leaf_indices[0], leaf_indices[0])
    best_parent: list[int] = [-1] * num_nodes

    for src in leaf_indices:
        dists = [-1.0] * num_nodes
        parent = [-1] * num_nodes
        dists[src] = 0.0
        queue: deque[int] = deque([src])
        while queue:
            curr = queue.popleft()
            for nxt, w in adj[curr]:
                if parent[curr] != nxt:
                    dists[nxt] = dists[curr] + max(0.0, w)
                    parent[nxt] = curr
                    queue.append(nxt)
        for dst in leaf_indices:
            if dst != src and dists[dst] > best_dist:
                best_dist = dists[dst]
                best_pair = (src, dst)
                best_parent = parent

    src_leaf, dst_leaf = best_pair
    if src_leaf == dst_leaf:
        return _clone_tree(root)

    # Reconstruct path from src_leaf to dst_leaf
    path: list[int] = []
    curr = dst_leaf
    while curr != -1:
        path.append(curr)
        if curr == src_leaf:
            break
        curr = best_parent[curr]
    path.reverse()

    edge_weights: list[float] = []
    for k in range(len(path) - 1):
        u, v = path[k], path[k + 1]
        w_uv = next(w for nxt, w in adj[u] if nxt == v)
        edge_weights.append(max(0.0, w_uv))

    total_len = sum(edge_weights)
    half_len = total_len / 2.0

    # Locate edge (path[split_idx], path[split_idx + 1]) containing half_len
    cum = 0.0
    split_idx = 0
    d_left = 0.0
    d_right = 0.0
    for idx, w in enumerate(edge_weights):
        if cum + w >= half_len or idx == len(edge_weights) - 1:
            split_idx = idx
            d_left = half_len - cum
            d_right = (cum + w) - half_len
            break
        cum += w

    left_anchor = path[split_idx]
    right_anchor = path[split_idx + 1]

    def _collapse_degree2_chain(
        start_idx: int,
        blocked_idx: int,
        initial_branch: float,
    ) -> tuple[int, int, float]:
        """Advance past internal degree-2 vertices while accumulating branch length."""
        acc_w = float(initial_branch)
        prev_i = blocked_idx
        target_i = start_idx
        while True:
            target_neighbors = [(n2, w2) for n2, w2 in adj[target_i] if n2 != prev_i]
            if len(target_neighbors) == 1 and not nodes[target_i].is_leaf:
                next_i, w2 = target_neighbors[0]
                acc_w += w2
                prev_i = target_i
                target_i = next_i
            else:
                break
        return target_i, prev_i, float(acc_w)

    def _build_directed_subtree(curr_idx: int, blocked_idx: int) -> TreeNode:
        orig = nodes[curr_idx]
        neighbors = [(nxt, w) for nxt, w in adj[curr_idx] if nxt != blocked_idx]
        if not neighbors:
            return TreeNode(name=orig.name, children=[], height=0.0, is_leaf=True)
        built_children: list[tuple[TreeNode, float]] = []
        for nxt_idx, w_nxt in neighbors:
            target_i, prev_i, acc_w = _collapse_degree2_chain(nxt_idx, curr_idx, w_nxt)
            child_node = _build_directed_subtree(target_i, prev_i)
            built_children.append((child_node, acc_w))
        height = max(c.height + bl for c, bl in built_children)
        return TreeNode(name=orig.name, children=built_children, height=height, is_leaf=False)

    def _build_side(anchor_idx: int, blocked_idx: int, initial_branch: float) -> tuple[TreeNode, float]:
        target_i, prev_i, acc_w = _collapse_degree2_chain(anchor_idx, blocked_idx, initial_branch)
        return _build_directed_subtree(target_i, prev_i), acc_w

    left_child, left_len = _build_side(left_anchor, right_anchor, d_left)
    right_child, right_len = _build_side(right_anchor, left_anchor, d_right)
    root_height = max(left_child.height + left_len, right_child.height + right_len)
    return TreeNode(
        name="MidpointRoot",
        children=[(left_child, left_len), (right_child, right_len)],
        height=root_height,
        is_leaf=False,
    )
