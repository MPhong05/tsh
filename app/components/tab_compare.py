"""Tab 3: Head-to-head algorithm comparison and unrooted split inspection."""

import numpy as np
import pandas as pd
import streamlit as st

from app.cache import cached_reconstruct, matrix_cache_key
from app.components.tab_data import format_source_name
from app.plotting import get_plotly_config, plot_phylo_tree
from phylo.distance import DistanceResult
from phylo.metrics import Split, robinson_foulds

_ALGO_OPTIONS = ["UPGMA", "WPGMA", "NJ"]


def _format_split(split: Split) -> str:
    """Format an unrooted bipartition deterministically as '{A, B} | {C, D}'."""
    sides = sorted((sorted(side) for side in split), key=lambda s: (len(s), s))
    left = ", ".join(sides[0])
    right = ", ".join(sides[1])
    return f"{{{left}}} | {{{right}}}"


def render_tab_compare() -> None:
    """Render Tab 3: Head-to-head comparison of two algorithms."""
    dist_result: DistanceResult | None = st.session_state.get("dist_result")

    if dist_result is None:
        st.warning(
            "Chưa có ma trận khoảng cách hợp lệ. Vui lòng kiểm tra dữ liệu đầu vào ở tab Dữ liệu & Khoảng cách."
        )
        return

    if len(dist_result.labels) < 2:
        st.warning("Cần ít nhất 2 đơn vị phân loại (chuỗi) để so sánh cây.")
        return

    if not np.isfinite(dist_result.matrix).all():
        st.warning(
            "Ma trận khoảng cách hiện tại chứa giá trị `NaN` hoặc không hữu hạn "
            "(do tỷ lệ khác biệt $p \\ge 0.75$ khi dùng Jukes–Cantor). "
            "Vui lòng chuyển sang **p-distance** hoặc cắt bỏ vùng nhiều đột biến ở tab Dữ liệu & Khoảng cách."
        )
        return

    with st.container(horizontal=True, vertical_alignment="bottom"):
        saved_algo1 = st.session_state.get("saved_cmp_algo1", "UPGMA")
        idx1 = _ALGO_OPTIONS.index(saved_algo1) if saved_algo1 in _ALGO_OPTIONS else 0
        algo1 = st.selectbox(
            "Trái",
            options=_ALGO_OPTIONS,
            index=idx1,
            key="cmp_algo1",
            width=150,
        )
        st.session_state["saved_cmp_algo1"] = algo1

        saved_algo2 = st.session_state.get("saved_cmp_algo2", "NJ")
        idx2 = _ALGO_OPTIONS.index(saved_algo2) if saved_algo2 in _ALGO_OPTIONS else 2
        algo2 = st.selectbox(
            "Phải",
            options=_ALGO_OPTIONS,
            index=idx2,
            key="cmp_algo2",
            width=150,
        )
        st.session_state["saved_cmp_algo2"] = algo2

        saved_tree_mode = st.session_state.get("saved_cmp_tree_mode", "phylogram")
        tree_mode = (
            st.segmented_control(
                "Hiển thị",
                options=["phylogram", "cladogram"],
                default=saved_tree_mode,
                format_func=lambda m: "Phylogram" if m == "phylogram" else "Cladogram",
                required=True,
                key="cmp_tree_mode",
            )
            or saved_tree_mode
        )
        st.session_state["saved_cmp_tree_mode"] = tree_mode

        nj_display = "midpoint"
        clamp_negative = False
        if "NJ" in {algo1, algo2}:
            saved_nj_display = st.session_state.get("saved_cmp_nj_display", "midpoint")
            nj_display = (
                st.segmented_control(
                    "Bố cục NJ",
                    options=["midpoint", "radial"],
                    default=saved_nj_display,
                    format_func=lambda d: "Midpoint" if d == "midpoint" else "Radial",
                    required=True,
                    key="cmp_nj_display",
                )
                or saved_nj_display
            )
            st.session_state["saved_cmp_nj_display"] = nj_display
            saved_clamp = bool(st.session_state.get("saved_cmp_clamp_neg", False))
            clamp_negative = st.toggle(
                "Kẹp nhánh âm",
                value=saved_clamp,
                key="cmp_clamp_neg",
            )
            st.session_state["saved_cmp_clamp_neg"] = bool(clamp_negative)

    dm_bytes, dm_shape, dm_labels = matrix_cache_key(dist_result)
    res1 = cached_reconstruct(algo1, dm_bytes, dm_shape, dm_labels, clamp_negative)
    res2 = cached_reconstruct(algo2, dm_bytes, dm_shape, dm_labels, clamp_negative)
    rf_res = robinson_foulds(res1.root, res2.root)

    total_union_splits = (
        len(rf_res.shared_splits) + len(rf_res.only_in_tree1) + len(rf_res.only_in_tree2)
    )
    match_ratio = (
        (len(rf_res.shared_splits) / total_union_splits) * 100.0
        if total_union_splits > 0
        else 100.0
    )

    source_display = format_source_name(st.session_state.get("source_label"))
    metric_short = "JC69" if dist_result.metric == "jc" else "p-distance"
    is_exact = rf_res.rf == 0
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Dữ liệu: {source_display} · {metric_short}")
        if is_exact:
            st.badge("Trùng khớp hoàn toàn", icon=":material/check_circle:", color="green")
        else:
            st.badge("Khác biệt", icon=":material/warning:", color="orange")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Khoảng cách RF", f"{rf_res.rf} / {rf_res.max_rf}", border=True, height="stretch")
    k2.metric("nRF", f"{rf_res.nrf:.4f}", border=True, height="stretch")
    k3.metric(
        "Split trùng khớp",
        f"{match_ratio:.1f}%",
        help=f"{len(rf_res.shared_splits)}/{total_union_splits} phân hoạch không tầm thường trùng nhau",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Thời gian chạy",
        f"{res1.runtime_ms:.2f} / {res2.runtime_ms:.2f} ms",
        help=(
            f"{algo1}: {res1.runtime_ms:.2f} ms ({res1.peak_memory_kb:.1f} KB) · "
            f"{algo2}: {res2.runtime_ms:.2f} ms ({res2.peak_memory_kb:.1f} KB)"
        ),
        border=True,
        height="stretch",
    )

    shared_height = max(380, min(680, 120 + len(dist_result.labels) * 28))
    plot_col1, plot_col2 = st.columns(2)
    with plot_col1:
        fig1 = plot_phylo_tree(
            res1.root,
            title=f"Cây 1: {algo1}",
            mode=tree_mode,
            is_rooted=res1.is_rooted,
            nj_display=nj_display,
            highlight_splits=rf_res.only_in_tree1,
            height=shared_height,
        )
        st.plotly_chart(
            fig1,
            theme=None,
            config=get_plotly_config(f"compare_{algo1.lower()}", "svg"),
            alt=f"Cây {algo1} với {len(rf_res.only_in_tree1)} nhánh khác biệt so với {algo2}.",
        )

    with plot_col2:
        fig2 = plot_phylo_tree(
            res2.root,
            title=f"Cây 2: {algo2}",
            mode=tree_mode,
            is_rooted=res2.is_rooted,
            nj_display=nj_display,
            highlight_splits=rf_res.only_in_tree2,
            height=shared_height,
        )
        st.plotly_chart(
            fig2,
            theme=None,
            config=get_plotly_config(f"compare_{algo2.lower()}", "svg"),
            alt=f"Cây {algo2} với {len(rf_res.only_in_tree2)} nhánh khác biệt so với {algo1}.",
        )

    with st.expander("Chi tiết phân hoạch (splits)", expanded=False):
        if total_union_splits == 0:
            st.caption("Cây có ít hơn 4 đơn vị phân loại nên không có phân hoạch nội bộ không tầm thường.")
            return

        split_rows: list[dict[str, str]] = []
        for sp in sorted(_format_split(s) for s in rf_res.shared_splits):
            split_rows.append({"Phân hoạch (Split)": sp, "Trạng thái": "Trùng khớp cả hai cây"})
        for sp in sorted(_format_split(s) for s in rf_res.only_in_tree1):
            split_rows.append({"Phân hoạch (Split)": sp, "Trạng thái": f"Chỉ có ở Cây 1 ({algo1})"})
        for sp in sorted(_format_split(s) for s in rf_res.only_in_tree2):
            split_rows.append({"Phân hoạch (Split)": sp, "Trạng thái": f"Chỉ có ở Cây 2 ({algo2})"})

        st.caption(
            f"Trùng khớp: {len(rf_res.shared_splits)} · "
            f"Chỉ có ở {algo1}: {len(rf_res.only_in_tree1)} · "
            f"Chỉ có ở {algo2}: {len(rf_res.only_in_tree2)}"
        )
        st.dataframe(
            pd.DataFrame(split_rows),
            hide_index=True,
            alt=f"Danh sách {total_union_splits} phân hoạch không gốc và trạng thái trùng khớp giữa {algo1} và {algo2}.",
        )
