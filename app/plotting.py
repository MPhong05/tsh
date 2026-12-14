"""Interactive Plotly visualizations for genetic distances, phylogenetic trees, and benchmarks."""

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from phylo.models import TreeNode
from phylo.tree_utils import midpoint_root

Split = frozenset[frozenset[str]]

_ALGO_COLORS: dict[str, str] = {
    "UPGMA": "#0078D4",
    "WPGMA": "#D83B01",
    "NJ": "#107C10",
}

_LIGHT_FONT: dict[str, Any] = {
    "family": "'Segoe UI', Inter, -apple-system, sans-serif",
    "color": "#1A1A1A",
    "size": 12,
}

_ALGO_LABELS: dict[str, str] = {
    "UPGMA": "UPGMA",
    "WPGMA": "WPGMA",
    "NJ": "Neighbor-Joining (NJ)",
}

_ALGO_LINE_STYLES: dict[str, dict[str, Any]] = {
    "UPGMA": {"dash": "solid", "symbol": "circle", "size": 7},
    "WPGMA": {"dash": "dash", "symbol": "diamond", "size": 7},
    "NJ": {"dash": "solid", "symbol": "square", "size": 7},
}


def get_plotly_config(
    filename: str = "phylo_chart",
    image_format: str = "svg",
) -> dict[str, Any]:
    """Return Plotly modebar configuration supporting browser-side SVG/PNG export."""
    fmt = image_format.lower()
    if fmt not in {"svg", "png"}:
        fmt = "svg"
    return {
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": {
            "format": fmt,
            "filename": filename,
            "height": 650,
            "width": 1100,
            "scale": 2,
        },
    }


def plot_distance_heatmap(
    labels: list[str],
    matrix: np.ndarray,
    title: str = "Ma trận khoảng cách di truyền",
) -> go.Figure:
    """Create an interactive Plotly heatmap of a pairwise distance matrix, handling NaNs."""
    dm = np.asarray(matrix, dtype=np.float64)
    n = len(labels)
    cell_text_grid: list[list[str]] = []
    hover_grid: list[list[str]] = []
    has_nan = bool(np.isnan(dm).any())

    if n <= 8:
        cell_fmt: str | None = ".3f"
        text_font_size = 11
    elif n <= 12:
        cell_fmt = ".2f"
        text_font_size = 10
    else:
        cell_fmt = None
        text_font_size = 10

    for i in range(n):
        cell_row: list[str] = []
        hover_row: list[str] = []
        for j in range(n):
            val = dm[i, j]
            if np.isnan(val):
                cell_row.append("NaN")
                hover_row.append("NaN")
            else:
                hover_row.append(f"{val:.4f}")
                cell_row.append(format(val, cell_fmt) if cell_fmt is not None else f"{val:.4f}")
        cell_text_grid.append(cell_row)
        hover_grid.append(hover_row)

    heatmap_kwargs: dict[str, Any] = {
        "z": dm,
        "x": labels,
        "y": labels,
        "text": cell_text_grid,
        "customdata": hover_grid,
        "colorscale": "Blues",
        "xgap": 1,
        "ygap": 1,
        "colorbar": {"thickness": 12},
        "hoverongaps": True,
        "hovertemplate": (
            "Chuỗi 1: <b>%{y}</b><br>"
            "Chuỗi 2: <b>%{x}</b><br>"
            "Khoảng cách: <b>%{customdata}</b><extra></extra>"
        ),
    }
    if cell_fmt is not None:
        heatmap_kwargs["texttemplate"] = "%{text}"
        heatmap_kwargs["textfont"] = {"size": text_font_size}

    fig = go.Figure(data=[go.Heatmap(**heatmap_kwargs)])

    full_title = title
    if has_nan:
        full_title = f"{title}<br><sup>Ô trống (NaN): p ≥ 0.75 (vượt ngưỡng bão hòa Jukes–Cantor)</sup>"

    fig.update_layout(
        title={
            "text": full_title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        xaxis={
            "side": "bottom",
            "tickangle": -35,
            "automargin": True,
            "constrain": "domain",
        },
        yaxis={
            "autorange": "reversed",
            "scaleanchor": "x",
            "scaleratio": 1,
            "automargin": True,
            "constrain": "domain",
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=max(460, min(720, 180 + n * 34)),
        margin={"l": 70, "r": 30, "t": 64 if has_nan else 44, "b": 75},
    )
    return fig


def _collect_subtree_info(
    node: TreeNode,
) -> tuple[dict[int, frozenset[str]], dict[int, int], dict[int, int]]:
    """Collect leaf sets, leaf counts, and hop heights keyed by object id."""
    leaf_sets: dict[int, frozenset[str]] = {}
    leaf_counts: dict[int, int] = {}
    hop_heights: dict[int, int] = {}

    def _visit(curr: TreeNode) -> None:
        nid = id(curr)
        if curr.is_leaf or not curr.children:
            leaf_sets[nid] = frozenset({curr.name})
            leaf_counts[nid] = 1
            hop_heights[nid] = 0
            return
        combined: set[str] = set()
        total_leaves = 0
        max_child_hop = 0
        for child, _ in curr.children:
            _visit(child)
            cid = id(child)
            combined.update(leaf_sets[cid])
            total_leaves += leaf_counts[cid]
            max_child_hop = max(max_child_hop, hop_heights[cid])
        leaf_sets[nid] = frozenset(combined)
        leaf_counts[nid] = total_leaves
        hop_heights[nid] = max_child_hop + 1

    _visit(node)
    return leaf_sets, leaf_counts, hop_heights


def _classify_edge(
    child: TreeNode,
    leaf_sets: dict[int, frozenset[str]],
    all_leaves: frozenset[str],
    highlight_splits: set[Split] | None,
) -> tuple[str, str]:
    """Return (category_key, status_label) for an edge leading to ``child``."""
    if highlight_splits is None:
        return "default", "Nhánh cây"

    side_a = leaf_sets[id(child)]
    side_b = all_leaves - side_a
    if len(side_a) >= 2 and len(side_b) >= 2:
        split = frozenset((side_a, side_b))
        if split in highlight_splits:
            return "diff", "Split khác biệt"
        return "shared", "Split trùng khớp"
    return "leaf", "Nhánh lá"


def _build_edge_traces(
    edges_by_cat: dict[str, tuple[list[float | None], list[float | None]]],
    has_highlights: bool,
) -> list[go.Scatter]:
    """Convert grouped coordinate segments into Plotly Scatter line traces."""
    styles: dict[str, tuple[str, float, str]] = {
        "default": ("#323130", 2.0, "Nhánh cây"),
        "shared": ("#107C10", 2.4, "Split trùng khớp"),
        "diff": ("#D13438", 3.2, "Split khác biệt"),
        "leaf": ("#8A8886", 1.6, "Nhánh lá"),
    }
    order = ("shared", "diff", "leaf") if has_highlights else ("default",)
    traces: list[go.Scatter] = []
    for cat in order:
        xs, ys = edges_by_cat.get(cat, ([], []))
        if not xs:
            continue
        color, width, label = styles[cat]
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": color, "width": width},
                name=label,
                hoverinfo="skip",
                showlegend=has_highlights,
            )
        )
    return traces


def _plot_rectangular_tree(
    display_root: TreeNode,
    full_title: str,
    mode: str,
    highlight_splits: set[Split] | None,
    height: int | None = None,
) -> go.Figure:
    """Build a rectangular orthogonal phylogram or cladogram Plotly figure."""
    leaf_sets, _, hop_heights = _collect_subtree_info(display_root)
    all_leaves = leaf_sets[id(display_root)]
    max_hop = hop_heights[id(display_root)]

    coords: dict[int, tuple[float, float]] = {}
    leaf_order: list[TreeNode] = []

    def _collect_leaves(curr: TreeNode) -> None:
        if curr.is_leaf or not curr.children:
            leaf_order.append(curr)
            return
        for child, _ in curr.children:
            _collect_leaves(child)

    _collect_leaves(display_root)
    y_map: dict[int, float] = {id(leaf): float(idx) for idx, leaf in enumerate(leaf_order)}

    def _assign_coords(curr: TreeNode, cum_x: float) -> float:
        nid = id(curr)
        x_val = cum_x if mode == "phylogram" else float(max_hop - hop_heights[nid])
        if curr.is_leaf or not curr.children:
            y_val = y_map[nid]
            coords[nid] = (x_val, y_val)
            return y_val
        child_ys: list[float] = []
        for child, length in curr.children:
            next_x = cum_x + max(0.0, float(length))
            child_ys.append(_assign_coords(child, next_x))
        y_val = sum(child_ys) / len(child_ys)
        coords[nid] = (x_val, y_val)
        return y_val

    _assign_coords(display_root, 0.0)

    edges_by_cat: dict[str, tuple[list[float | None], list[float | None]]] = {}
    leaf_x: list[float] = []
    leaf_y: list[float] = []
    leaf_names: list[str] = []
    leaf_hover: list[str] = []

    internal_x: list[float] = []
    internal_y: list[float] = []
    internal_hover: list[str] = []

    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_mid_hover: list[str] = []

    def _traverse_draw(
        curr: TreeNode,
        incoming_len: float | None,
        parent_name: str | None,
    ) -> None:
        nid = id(curr)
        cx, cy = coords[nid]
        if curr.is_leaf or not curr.children:
            leaf_x.append(cx)
            leaf_y.append(cy)
            leaf_names.append(f" {curr.name}")
            len_txt = f"{incoming_len:.6f}" if incoming_len is not None else "0.000000"
            neg_note = " (nhánh âm)" if (incoming_len is not None and incoming_len < 0) else ""
            leaf_hover.append(
                f"<b>Lá: {curr.name}</b><br>"
                f"Độ dài nhánh: {len_txt}{neg_note}<br>"
                f"Tọa độ X: {cx:.6f}"
            )
            return

        internal_x.append(cx)
        internal_y.append(cy)
        node_lbl = curr.name or "Nút nội bộ"
        if incoming_len is None:
            internal_hover.append(f"<b>Gốc cây: {node_lbl}</b><br>Số nhánh con: {len(curr.children)}")
        else:
            neg_note = " (nhánh âm)" if incoming_len < 0 else ""
            internal_hover.append(
                f"<b>Nút nội bộ: {node_lbl}</b><br>"
                f"Từ nút cha: {parent_name or 'Gốc'}<br>"
                f"Độ dài nhánh: {incoming_len:.6f}{neg_note}<br>"
                f"Tọa độ X: {cx:.6f}"
            )

        for child, length in curr.children:
            cid = id(child)
            ch_x, ch_y = coords[cid]
            cat, status_lbl = _classify_edge(child, leaf_sets, all_leaves, highlight_splits)
            xs, ys = edges_by_cat.setdefault(cat, ([], []))
            xs.extend([cx, cx, ch_x, None])
            ys.extend([cy, ch_y, ch_y, None])

            edge_mid_x.append(0.5 * (cx + ch_x))
            edge_mid_y.append(ch_y)
            neg_note = " (nhánh âm)" if length < 0 else ""
            edge_mid_hover.append(
                f"<b>Nhánh: {node_lbl} → {child.name or 'Nút'}</b><br>"
                f"Độ dài nhánh: {length:.6f}{neg_note}<br>"
                f"Trạng thái: {status_lbl}"
            )

            _traverse_draw(child, float(length), node_lbl)

    _traverse_draw(display_root, None, None)

    traces = _build_edge_traces(edges_by_cat, highlight_splits is not None)
    traces.append(
        go.Scatter(
            x=edge_mid_x,
            y=edge_mid_y,
            mode="markers",
            marker={"size": 8, "color": "rgba(0,0,0,0)"},
            hovertext=edge_mid_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    traces.append(
        go.Scatter(
            x=internal_x,
            y=internal_y,
            mode="markers",
            marker={"size": 5, "color": "#605E5C"},
            hovertext=internal_hover,
            hoverinfo="text",
            name="Nút nội bộ",
            showlegend=False,
        )
    )
    traces.append(
        go.Scatter(
            x=leaf_x,
            y=leaf_y,
            mode="markers+text",
            marker={"size": 6, "color": "#1A1A1A"},
            text=leaf_names,
            textposition="middle right",
            textfont={"size": 12, "color": "#1A1A1A"},
            hovertext=leaf_hover,
            hoverinfo="text",
            name="Đơn vị phân loại (Lá)",
            showlegend=False,
        )
    )

    all_x = [pt[0] for pt in coords.values()]
    x_max = max(all_x) if all_x else 1.0
    x_span = max(x_max, 0.05)
    max_name_len = max((len(leaf.name) for leaf in leaf_order), default=4)
    right_pad_frac = min(0.95, max(0.28, 0.15 + 0.025 * max_name_len))
    is_phylogram = mode == "phylogram"
    has_highlights = highlight_splits is not None
    xaxis_cfg: dict[str, Any] = {
        "range": [-0.04 * x_span, x_max + right_pad_frac * x_span],
        "showgrid": is_phylogram,
        "showticklabels": is_phylogram,
        "zeroline": False,
    }
    if is_phylogram:
        xaxis_cfg["title"] = {"text": "Độ dài nhánh", "standoff": 10}
        xaxis_cfg["gridcolor"] = "#F3F2F1"

    resolved_height = (
        height if height is not None else max(380, min(740, 130 + len(leaf_order) * 28))
    )

    if has_highlights:
        legend_y = -0.28 if is_phylogram else -0.06
        bottom_margin = 104 if is_phylogram else 48
    else:
        legend_y = -0.18 if is_phylogram else -0.06
        bottom_margin = 92 if is_phylogram else 52

    top_margin = 64 if (has_highlights or "<sup>" in full_title) else 44

    fig = go.Figure(data=traces)
    fig.update_layout(
        title={
            "text": full_title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        xaxis=xaxis_cfg,
        yaxis={
            "range": [-0.7, max(len(leaf_order) - 0.3, 0.7)],
            "showticklabels": False,
            "showgrid": False,
            "zeroline": False,
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=resolved_height,
        margin={
            "l": 24,
            "r": 40,
            "t": top_margin,
            "b": bottom_margin,
        },
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": legend_y,
            "xanchor": "center",
            "x": 0.5,
        },
    )
    return fig


def _spread_radial_labels(
    items: list[tuple[float, float, float, float, str, float]],
    min_dy: float,
) -> list[tuple[float, float, float, float, str, float]]:
    """De-overlap radial labels vertically within one hemisphere while staying near nodes."""
    if len(items) <= 1 or min_dy <= 0.0:
        return items
    ordered = sorted(items, key=lambda it: (it[1], math.sin(it[5])))
    ys = [it[1] for it in ordered]
    for _ in range(len(ys)):
        changed = False
        i = 0
        while i < len(ys):
            j = i
            while j + 1 < len(ys) and ys[j + 1] - ys[j] < min_dy - 1e-12:
                j += 1
            if j > i:
                changed = True
                m = j - i + 1
                center = sum(ys[i : j + 1]) / m
                start_y = center - 0.5 * (m - 1) * min_dy
                for k in range(m):
                    ys[i + k] = start_y + k * min_dy
            i = j + 1
        if not changed:
            break
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_dy:
            ys[i] = ys[i - 1] + min_dy
    return [
        (tx, y, lx, ly, name, th) for (tx, _, lx, ly, name, th), y in zip(ordered, ys, strict=True)
    ]


def _plot_radial_tree(
    root: TreeNode,
    full_title: str,
    mode: str,
    highlight_splits: set[Split] | None,
    height: int | None = None,
) -> go.Figure:
    """Build an unrooted equal-angle radial Plotly figure."""
    leaf_sets, leaf_counts, _ = _collect_subtree_info(root)
    all_leaves = leaf_sets[id(root)]

    coords: dict[int, tuple[float, float]] = {id(root): (0.0, 0.0)}
    angles: dict[int, float] = {}
    edges_by_cat: dict[str, tuple[list[float | None], list[float | None]]] = {}

    leaf_x: list[float] = []
    leaf_y: list[float] = []
    leaf_hover: list[str] = []
    right_text_x: list[float] = []
    right_text_y: list[float] = []
    right_text_names: list[str] = []
    left_text_x: list[float] = []
    left_text_y: list[float] = []
    left_text_names: list[str] = []

    internal_x: list[float] = [0.0]
    internal_y: list[float] = [0.0]
    internal_hover: list[str] = [
        f"<b>Tâm không gốc: {root.name or 'NJ'}</b><br>Số nhánh kề: {len(root.children)}"
    ]

    edge_mid_x: list[float] = []
    edge_mid_y: list[float] = []
    edge_mid_hover: list[str] = []

    def _layout_radial(
        curr: TreeNode,
        start_angle: float,
        end_angle: float,
    ) -> None:
        curr_x, curr_y = coords[id(curr)]
        if curr.is_leaf or not curr.children:
            return
        total_sub_leaves = sum(leaf_counts[id(c)] for c, _ in curr.children)
        cursor = start_angle
        span_total = end_angle - start_angle

        for child, length in curr.children:
            cid = id(child)
            frac = leaf_counts[cid] / max(total_sub_leaves, 1)
            wedge = span_total * frac
            c_start = cursor
            c_end = cursor + wedge
            cursor = c_end
            theta = 0.5 * (c_start + c_end)
            angles[cid] = theta

            step = max(0.0, float(length)) if mode == "phylogram" else 1.0
            cx = curr_x + step * math.cos(theta)
            cy = curr_y + step * math.sin(theta)
            coords[cid] = (cx, cy)

            cat, status_lbl = _classify_edge(child, leaf_sets, all_leaves, highlight_splits)
            xs, ys = edges_by_cat.setdefault(cat, ([], []))
            xs.extend([curr_x, cx, None])
            ys.extend([curr_y, cy, None])

            edge_mid_x.append(0.5 * (curr_x + cx))
            edge_mid_y.append(0.5 * (curr_y + cy))
            neg_note = " (nhánh âm)" if length < 0 else ""
            edge_mid_hover.append(
                f"<b>Nhánh: {curr.name or 'Nút'} → {child.name or 'Nút'}</b><br>"
                f"Độ dài nhánh: {length:.6f}{neg_note}<br>"
                f"Trạng thái: {status_lbl}"
            )

            if child.is_leaf or not child.children:
                leaf_x.append(cx)
                leaf_y.append(cy)
                leaf_hover.append(
                    f"<b>Lá: {child.name}</b><br>"
                    f"Độ dài nhánh: {length:.6f}{neg_note}"
                )
            else:
                internal_x.append(cx)
                internal_y.append(cy)
                internal_hover.append(
                    f"<b>Nút nội bộ: {child.name or 'Nút'}</b><br>"
                    f"Độ dài nhánh: {length:.6f}{neg_note}"
                )
                _layout_radial(child, c_start, c_end)

    _layout_radial(root, 0.0, 2.0 * math.pi)

    leaves = _iter_leaves(root)
    radii = [math.hypot(x, y) for x, y in coords.values()]
    radii_max = max(radii) if radii else 0.0
    max_r = max(radii_max, 1e-6)
    label_offset = 0.06 * max_r

    right_items: list[tuple[float, float, float, float, str, float]] = []
    left_items: list[tuple[float, float, float, float, str, float]] = []

    for leaf in leaves:
        cid = id(leaf)
        lx, ly = coords[cid]
        theta = angles.get(cid, 0.0)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        tx = lx + label_offset * cos_t
        ty = ly + label_offset * sin_t
        item = (tx, ty, lx, ly, leaf.name, theta)
        if cos_t >= 0.0:
            right_items.append(item)
        else:
            left_items.append(item)

    resolved_height = height if height is not None else 480
    plot_h = max(resolved_height - 120, 200)
    min_dy = max(0.18 * max_r, (24.0 / plot_h) * (2.2 * max_r))
    right_spread = _spread_radial_labels(right_items, min_dy)
    left_spread = _spread_radial_labels(left_items, min_dy)

    leader_x: list[float | None] = []
    leader_y: list[float | None] = []
    for spread_group in (right_spread, left_spread):
        for tx, ty_adj, lx, ly, _, theta in spread_group:
            ty_orig = ly + label_offset * math.sin(theta)
            if abs(ty_adj - ty_orig) > 0.01 * max_r:
                leader_x.extend([lx, tx, None])
                leader_y.extend([ly, ty_adj, None])

    right_text_x = [it[0] for it in right_spread]
    right_text_y = [it[1] for it in right_spread]
    right_text_names = [it[4] for it in right_spread]
    left_text_x = [it[0] for it in left_spread]
    left_text_y = [it[1] for it in left_spread]
    left_text_names = [it[4] for it in left_spread]

    traces = _build_edge_traces(edges_by_cat, highlight_splits is not None)
    if leader_x:
        traces.append(
            go.Scatter(
                x=leader_x,
                y=leader_y,
                mode="lines",
                line={"color": "#A19F9D", "width": 1.0, "dash": "dot"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    traces.append(
        go.Scatter(
            x=edge_mid_x,
            y=edge_mid_y,
            mode="markers",
            marker={"size": 8, "color": "rgba(0,0,0,0)"},
            hovertext=edge_mid_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    traces.append(
        go.Scatter(
            x=internal_x,
            y=internal_y,
            mode="markers",
            marker={"size": 5, "color": "#605E5C"},
            hovertext=internal_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    traces.append(
        go.Scatter(
            x=leaf_x,
            y=leaf_y,
            mode="markers",
            marker={"size": 7, "color": "#1A1A1A"},
            hovertext=leaf_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    for tx_list, ty_list, tnames, tpos in (
        (right_text_x, right_text_y, right_text_names, "middle right"),
        (left_text_x, left_text_y, left_text_names, "middle left"),
    ):
        if tx_list:
            traces.append(
                go.Scatter(
                    x=tx_list,
                    y=ty_list,
                    mode="text",
                    text=tnames,
                    textposition=tpos,
                    textfont={"size": 12, "color": "#1A1A1A"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    max_name_len = max((len(lf.name) for lf in leaves), default=6)
    x_bound = max_r * (1.35 + min(max_name_len, 24) * 0.032)
    all_y = [pt[1] for pt in coords.values()] + right_text_y + left_text_y
    y_min = min(all_y, default=-max_r)
    y_max = max(all_y, default=max_r)
    y_mid = 0.5 * (y_min + y_max)
    y_half = max(0.5 * (y_max - y_min) + 0.14 * max_r, 0.9 * max_r)
    fig = go.Figure(data=traces)
    fig.update_layout(
        title={
            "text": full_title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        xaxis={
            "range": [-x_bound, x_bound],
            "showticklabels": False,
            "showgrid": False,
            "zeroline": False,
            "scaleanchor": "y",
            "scaleratio": 1,
        },
        yaxis={
            "range": [y_mid - y_half, y_mid + y_half],
            "showticklabels": False,
            "showgrid": False,
            "zeroline": False,
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=resolved_height,
        margin={"l": 32, "r": 32, "t": 64 if "<sup>" in full_title else 44, "b": 56},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.06,
            "xanchor": "center",
            "x": 0.5,
        },
    )
    return fig


def _iter_leaves(root: TreeNode) -> list[TreeNode]:
    """Return leaf nodes in deterministic traversal order."""
    leaves: list[TreeNode] = []

    def _visit(curr: TreeNode) -> None:
        if curr.is_leaf or not curr.children:
            leaves.append(curr)
            return
        for child, _ in curr.children:
            _visit(child)

    _visit(root)
    return leaves


def plot_phylo_tree(
    root: TreeNode,
    title: str,
    mode: str = "phylogram",
    is_rooted: bool = True,
    nj_display: str = "midpoint",
    highlight_splits: set[Split] | None = None,
    height: int | None = None,
) -> go.Figure:
    """Plot a phylogenetic tree in rectangular (phylogram/cladogram) or radial unrooted layout.

    For unrooted trees (``is_rooted=False``), ``nj_display="midpoint"`` applies a non-mutating
    ``midpoint_root`` strictly for visual clarity and annotates the subtitle accordingly;
    ``nj_display="radial"`` draws a true unrooted equal-angle radial layout.
    """
    mode_norm = mode.lower()
    if mode_norm not in {"phylogram", "cladogram"}:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'phylogram' or 'cladogram'.")
    nj_norm = nj_display.lower()
    if nj_norm not in {"midpoint", "radial"}:
        raise ValueError(f"Unsupported nj_display '{nj_display}'. Expected 'midpoint' or 'radial'.")

    if not is_rooted and nj_norm == "radial":
        full_title = f"{title}<br><sup>Bố cục xuyên tâm không gốc</sup>"
        return _plot_radial_tree(root, full_title, mode_norm, highlight_splits, height=height)

    if not is_rooted:
        display_root = midpoint_root(root)
        full_title = (
            f"{title}<br>"
            "<sup>Midpoint (chỉ để trực quan hóa — topology vẫn là không gốc)</sup>"
        )
    else:
        display_root = root
        full_title = title

    return _plot_rectangular_tree(
        display_root, full_title, mode_norm, highlight_splits, height=height
    )


def plot_benchmark_boxplot(raw_df: pd.DataFrame) -> go.Figure:
    """Create a Plotly boxplot comparing normalized Robinson-Foulds (nRF) by algorithm."""
    fig = go.Figure()
    for algo in ("UPGMA", "WPGMA", "NJ"):
        sub = raw_df[raw_df["algorithm"] == algo]
        if sub.empty:
            continue
        fig.add_trace(
            go.Box(
                y=sub["nrf"],
                name=_ALGO_LABELS.get(algo, algo),
                marker_color=_ALGO_COLORS.get(algo, "#323130"),
                boxmean=True,
                boxpoints="outliers",
                hovertemplate="Thuật toán: %{x}<br>nRF: %{y:.4f}<extra></extra>",
            )
        )

    fig.update_layout(
        title={
            "text": "Phân bố sai số nRF theo thuật toán",
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        xaxis={"title": "Thuật toán"},
        yaxis={"title": "Khoảng cách Robinson–Foulds chuẩn hóa (nRF)", "range": [-0.03, None]},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=420,
        margin={"l": 65, "r": 25, "t": 44, "b": 55},
        showlegend=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor="#E0E0E0")
    return fig


def plot_accuracy_curves(
    summary_df: pd.DataFrame,
    x_col: str,
    title: str,
) -> go.Figure:
    """Create side-by-side Plotly line charts of mean nRF and exact recovery rate vs ``x_col``."""
    if x_col not in summary_df.columns:
        raise ValueError(f"Column '{x_col}' not found in summary_df.")

    grouped = (
        summary_df.groupby([x_col, "algorithm"], as_index=False)[["nrf_mean", "exact_rate"]]
        .mean()
        .sort_values(x_col)
    )

    x_labels = {
        "sigma": "Mức vi phạm đồng hồ phân tử (σ)",
        "seq_length": "Độ dài chuỗi DNA (L)",
        "n_taxa": "Số lượng loài (n)",
    }
    x_title = x_labels.get(x_col, x_col)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Sai số nRF trung bình",
            "Tỷ lệ tái dựng đúng",
        ),
        horizontal_spacing=0.12,
    )

    for algo in ("UPGMA", "WPGMA", "NJ"):
        sub = grouped[grouped["algorithm"] == algo]
        if sub.empty:
            continue
        color = _ALGO_COLORS.get(algo, "#323130")
        label = _ALGO_LABELS.get(algo, algo)
        style = _ALGO_LINE_STYLES.get(algo, {"dash": "solid", "symbol": "circle", "size": 7})

        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub["nrf_mean"],
                mode="lines+markers",
                name=label,
                legendgroup=algo,
                line={"color": color, "width": 2.5, "dash": style["dash"]},
                marker={"symbol": style["symbol"], "size": style["size"]},
                hovertemplate=f"{label}<br>{x_title}: %{{x}}<br>nRF TB: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub["exact_rate"] * 100.0,
                mode="lines+markers",
                name=label,
                legendgroup=algo,
                showlegend=False,
                line={"color": color, "width": 2.5, "dash": style["dash"]},
                marker={"symbol": style["symbol"], "size": style["size"]},
                hovertemplate=f"{label}<br>{x_title}: %{{x}}<br>Đúng 100%: %{{y:.1f}}%<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text=x_title, showgrid=True, gridcolor="#E0E0E0")
    fig.update_yaxes(title_text="nRF trung bình", rangemode="tozero", showgrid=True, gridcolor="#E0E0E0", row=1, col=1)
    fig.update_yaxes(title_text="Tỷ lệ đúng (%)", range=[-2, 105], showgrid=True, gridcolor="#E0E0E0", row=1, col=2)

    fig.update_layout(
        title={
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=440,
        margin={"l": 60, "r": 25, "t": 72, "b": 88},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.26,
            "xanchor": "center",
            "x": 0.5,
        },
    )
    return fig


def plot_resource_curves(summary_df: pd.DataFrame) -> go.Figure:
    """Create Plotly line charts of mean runtime (ms) and peak memory (KB) vs ``n_taxa``."""
    grouped = (
        summary_df.groupby(["n_taxa", "algorithm"], as_index=False)[
            ["runtime_ms_mean", "peak_memory_kb_mean"]
        ]
        .mean()
        .sort_values("n_taxa")
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Thời gian chạy trung bình",
            "Bộ nhớ đỉnh trung bình",
        ),
        horizontal_spacing=0.12,
    )

    for algo in ("UPGMA", "WPGMA", "NJ"):
        sub = grouped[grouped["algorithm"] == algo]
        if sub.empty:
            continue
        color = _ALGO_COLORS.get(algo, "#323130")
        label = _ALGO_LABELS.get(algo, algo)
        style = _ALGO_LINE_STYLES.get(algo, {"dash": "solid", "symbol": "circle", "size": 7})

        fig.add_trace(
            go.Scatter(
                x=sub["n_taxa"],
                y=sub["runtime_ms_mean"],
                mode="lines+markers",
                name=label,
                legendgroup=algo,
                line={"color": color, "width": 2.5, "dash": style["dash"]},
                marker={"symbol": style["symbol"], "size": style["size"]},
                hovertemplate=f"{label}<br>n = %{{x}}<br>Thời gian: %{{y:.3f}} ms<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["n_taxa"],
                y=sub["peak_memory_kb_mean"],
                mode="lines+markers",
                name=label,
                legendgroup=algo,
                showlegend=False,
                line={"color": color, "width": 2.5, "dash": style["dash"]},
                marker={"symbol": style["symbol"], "size": style["size"]},
                hovertemplate=f"{label}<br>n = %{{x}}<br>Bộ nhớ đỉnh: %{{y:.2f}} KB<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Số lượng loài (n)", showgrid=True, gridcolor="#E0E0E0")
    fig.update_yaxes(title_text="Thời gian (ms)", rangemode="tozero", showgrid=True, gridcolor="#E0E0E0", row=1, col=1)
    fig.update_yaxes(title_text="Bộ nhớ đỉnh (KB)", rangemode="tozero", showgrid=True, gridcolor="#E0E0E0", row=1, col=2)

    fig.update_layout(
        title={
            "text": "Tài nguyên theo số lượng loài (n)",
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 14},
        },
        font=_LIGHT_FONT,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=440,
        margin={"l": 60, "r": 25, "t": 72, "b": 88},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.26,
            "xanchor": "center",
            "x": 0.5,
        },
    )
    return fig
