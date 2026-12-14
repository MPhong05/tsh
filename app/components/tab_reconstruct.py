"""Tab 2: Phylogenetic tree reconstruction, step-by-step trace, and reference validation."""

import numpy as np
import pandas as pd
import streamlit as st

from app.cache import (
    cached_reconstruct,
    cached_reference_validation,
    matrix_cache_key,
)
from app.components.tab_data import format_source_name
from app.plotting import get_plotly_config, plot_phylo_tree
from phylo.distance import DistanceResult
from phylo.models import MergeStep, TreeResult


def _style_step_matrix(
    df: pd.DataFrame,
    merged_pair: tuple[str, str],
) -> pd.DataFrame:
    """Highlight the merged pair cells and their rows/columns in a step matrix."""
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    a, b = merged_pair
    for lbl in (a, b):
        if lbl in styles.index:
            styles.loc[lbl, :] = "background-color: #F5F5F5;"
        if lbl in styles.columns:
            styles.loc[:, lbl] = "background-color: #F5F5F5;"
    if a in styles.index and b in styles.columns:
        styles.loc[a, b] = "background-color: #DEECF9; color: #004578; font-weight: 700;"
    if b in styles.index and a in styles.columns:
        styles.loc[b, a] = "background-color: #DEECF9; color: #004578; font-weight: 700;"
    return styles


def _render_step_inspector(algo: str, step: MergeStep) -> None:
    """Render one MergeStep's Vietnamese summary and highlighted D (and Q) tables."""
    a, b = step.merged_pair
    idx_a = step.active_labels.index(a)
    idx_b = step.active_labels.index(b)
    d_ab = float(step.distance_matrix[idx_a, idx_b])
    len_a, len_b = step.branch_lengths

    if algo in {"UPGMA", "WPGMA"}:
        h_u = d_ab / 2.0
        update_rule = (
            "trung bình có trọng số theo kích thước cụm: "
            f"d({step.new_node_label}, k) = [|{a}|·d({a}, k) + |{b}|·d({b}, k)] / (|{a}| + |{b}|)"
            if algo == "UPGMA"
            else "trung bình đều giữa hai cụm: "
            f"d({step.new_node_label}, k) = [d({a}, k) + d({b}, k)] / 2"
        )
        st.markdown(
            f"**Bước {step.step_index}:** Gộp **{a}** + **{b}** → **{step.new_node_label}** "
            f"(khoảng cách d = `{d_ab:.6f}`, chiều cao nút h = `{h_u:.6f}`)"
        )
        st.caption(
            f"Độ dài nhánh: {a} → {step.new_node_label} = `{len_a:.6f}` · "
            f"{b} → {step.new_node_label} = `{len_b:.6f}` · "
            f"Cập nhật {update_rule}."
        )
    elif step.q_matrix is not None:
        q_ab = float(step.q_matrix[idx_a, idx_b])
        r_a = float(step.distance_matrix[idx_a].sum())
        r_b = float(step.distance_matrix[idx_b].sum())
        n_curr = len(step.active_labels)
        st.markdown(
            f"**Bước {step.step_index} (N = {n_curr}):** Chọn cặp có tiêu chuẩn Q nhỏ nhất: "
            f"**{a}** + **{b}** → **{step.new_node_label}** "
            f"(Q = `{q_ab:.6f}`, d = `{d_ab:.6f}`)"
        )
        st.caption(
            f"Tổng hàng r[{a}] = `{r_a:.6f}`, r[{b}] = `{r_b:.6f}` · "
            f"Độ dài nhánh: δ({a}, {step.new_node_label}) = `{len_a:.6f}`, "
            f"δ({b}, {step.new_node_label}) = `{len_b:.6f}` · "
            f"Cập nhật: d({step.new_node_label}, k) = [d({a}, k) + d({b}, k) − d({a}, {b})] / 2."
        )
    else:
        if b == step.new_node_label:
            clamp_note = (
                f" (đã kẹp từ d thô = `{d_ab:.6f}`)"
                if abs(len_a - d_ab) > 1e-12
                else ""
            )
            st.markdown(
                f"**Bước {step.step_index} (N = 2):** Nối trực tiếp **{a}** và **{b}** "
                f"với độ dài nhánh = `{len_a:.6f}`{clamp_note}."
            )
        else:
            st.markdown(
                f"**Bước {step.step_index} (N = 2):** Nối **{a}** và **{b}** qua "
                f"**{step.new_node_label}** (tổng d = `{d_ab:.6f}`, mỗi nhánh = "
                f"`{len_a:.6f}` / `{len_b:.6f}`)."
            )

    df_d = pd.DataFrame(
        step.distance_matrix,
        index=step.active_labels,
        columns=step.active_labels,
    )
    if step.q_matrix is not None:
        col_d, col_q = st.columns(2)
        with col_d:
            st.caption("Ma trận khoảng cách D")
            st.dataframe(
                df_d.style.apply(
                    _style_step_matrix,
                    merged_pair=step.merged_pair,
                    axis=None,
                ).format("{:.6f}"),
                alt=f"Ma trận khoảng cách D tại bước {step.step_index}, tô sáng cặp {a} và {b}.",
            )
        with col_q:
            st.caption("Ma trận tiêu chuẩn Q (Neighbor-Joining)")
            df_q = pd.DataFrame(
                step.q_matrix,
                index=step.active_labels,
                columns=step.active_labels,
            )
            st.dataframe(
                df_q.style.apply(
                    _style_step_matrix,
                    merged_pair=step.merged_pair,
                    axis=None,
                ).format("{:.6f}"),
                alt=f"Ma trận Q của Neighbor-Joining tại bước {step.step_index} với giá trị cực tiểu được tô sáng.",
            )
    else:
        st.caption("Ma trận khoảng cách D tại bước hiện tại")
        st.dataframe(
            df_d.style.apply(
                _style_step_matrix,
                merged_pair=step.merged_pair,
                axis=None,
            ).format("{:.6f}"),
            alt=f"Ma trận khoảng cách D tại bước {step.step_index}, tô sáng cặp được gộp {a} và {b}.",
        )


def render_tab_reconstruct() -> None:
    """Render Tab 2: Tree reconstruction, step-by-step trace, Newick, and validation."""
    dist_result: DistanceResult | None = st.session_state.get("dist_result")

    if dist_result is None:
        st.warning(
            "Chưa có ma trận khoảng cách hợp lệ. Vui lòng kiểm tra dữ liệu đầu vào ở tab Dữ liệu & Khoảng cách."
        )
        return

    if len(dist_result.labels) < 2:
        st.warning("Cần ít nhất 2 đơn vị phân loại (chuỗi) để dựng cây phát sinh chủng loại.")
        return

    if not np.isfinite(dist_result.matrix).all():
        st.warning(
            "Ma trận khoảng cách hiện tại chứa giá trị `NaN` hoặc không hữu hạn "
            "(do tỷ lệ khác biệt $p \\ge 0.75$ khi dùng công thức Jukes–Cantor). "
            "Vui lòng chuyển sang **p-distance** hoặc cắt bỏ vùng nhiều đột biến ở tab Dữ liệu & Khoảng cách."
        )
        return

    with st.container(horizontal=True, vertical_alignment="bottom"):
        saved_algo = st.session_state.get("saved_recon_algo", "UPGMA")
        algo = (
            st.segmented_control(
                "Thuật toán",
                options=["UPGMA", "WPGMA", "NJ"],
                default=saved_algo,
                required=True,
                key="recon_algo",
            )
            or saved_algo
        )
        st.session_state["saved_recon_algo"] = algo

        saved_tree_mode = st.session_state.get("saved_recon_tree_mode", "phylogram")
        tree_mode = (
            st.segmented_control(
                "Hiển thị",
                options=["phylogram", "cladogram"],
                default=saved_tree_mode,
                format_func=lambda m: "Phylogram" if m == "phylogram" else "Cladogram",
                required=True,
                key="recon_tree_mode",
            )
            or saved_tree_mode
        )
        st.session_state["saved_recon_tree_mode"] = tree_mode

        nj_display = "midpoint"
        clamp_negative = False
        if algo == "NJ":
            saved_nj_display = st.session_state.get("saved_recon_nj_display", "midpoint")
            nj_display = (
                st.segmented_control(
                    "Bố cục",
                    options=["midpoint", "radial"],
                    default=saved_nj_display,
                    format_func=lambda d: "Midpoint" if d == "midpoint" else "Radial",
                    required=True,
                    key="recon_nj_display",
                )
                or saved_nj_display
            )
            st.session_state["saved_recon_nj_display"] = nj_display
            saved_clamp = bool(st.session_state.get("saved_recon_clamp_neg", False))
            clamp_negative = st.toggle(
                "Kẹp nhánh âm",
                value=saved_clamp,
                key="recon_clamp_neg",
                help=(
                    "Ma trận không cộng tính có thể sinh độ dài nhánh âm ở NJ. "
                    "Tắt để khớp Biopython; bật để ép ≥ 0 khi trực quan hóa."
                ),
            )
            st.session_state["saved_recon_clamp_neg"] = bool(clamp_negative)
        export_pop = st.popover("Xuất", icon=":material/download:")

    dm_bytes, dm_shape, dm_labels = matrix_cache_key(dist_result)
    result: TreeResult = cached_reconstruct(
        algo, dm_bytes, dm_shape, dm_labels, clamp_negative
    )

    with export_pop:
        saved_export_fmt = st.session_state.get("saved_recon_export_fmt", "svg")
        export_fmt = (
            st.segmented_control(
                "Định dạng ảnh biểu đồ",
                options=["svg", "png"],
                default=saved_export_fmt,
                format_func=lambda f: f.upper(),
                required=True,
                key="recon_export_fmt",
            )
            or saved_export_fmt
        )
        st.session_state["saved_recon_export_fmt"] = export_fmt
        st.download_button(
            label="Tải Newick (.nwk)",
            data=result.newick.encode("utf-8"),
            file_name=f"tree_{result.algorithm.lower()}.nwk",
            mime="text/plain",
            icon=":material/download:",
            key="btn_download_newick",
            width="stretch",
        )
        st.caption("Chuỗi Newick")
        st.code(result.newick, language="text")

    validation_error: Exception | None = None
    ref_name = ""
    ref_rf = 0
    ref_nrf = 0.0
    max_pat_err = 0.0
    ref_note = ""
    try:
        ref_name, ref_rf, ref_nrf, max_pat_err, ref_note = cached_reference_validation(
            algo, dm_bytes, dm_shape, dm_labels, clamp_negative
        )
    except Exception as exc:  # noqa: BLE001
        validation_error = exc

    source_display = format_source_name(st.session_state.get("source_label"))
    metric_short = "JC69" if dist_result.metric == "jc" else "p-distance"
    root_label = "Có gốc" if result.is_rooted else "Không gốc"
    ref_short = "SciPy" if algo in {"UPGMA", "WPGMA"} else "Biopython"

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"Dữ liệu: {source_display} · {metric_short} · {root_label} · "
            f"{result.runtime_ms:.2f} ms · {result.peak_memory_kb:.1f} KB"
        )
        if validation_error is not None:
            st.badge("Chưa đối chiếu được", icon=":material/warning:", color="orange")
        elif ref_rf == 0 and max_pat_err < 1e-6:
            st.badge(f"Khớp {ref_short} · RF=0", icon=":material/check_circle:", color="green")
        elif algo == "NJ" and clamp_negative:
            st.badge(f"Kẹp nhánh âm · RF={ref_rf}", icon=":material/info:", color="blue")
        else:
            st.badge(f"Lệch {ref_short} · RF={ref_rf}", icon=":material/warning:", color="orange")

        with st.popover("Chi tiết", icon=":material/verified:"):
            if validation_error is not None:
                st.warning(f"Không thể đối chiếu tự động trên bộ dữ liệu này: {validation_error}")
            else:
                st.markdown(
                    f"- **Chuẩn đối chiếu:** {ref_short} (`{ref_name}`)\n"
                    f"- **RF / nRF:** `{ref_rf}` (`{ref_nrf:.4f}`)\n"
                    f"- **Sai số patristic tối đa:** `{max_pat_err:.2e}`"
                )
                st.caption(ref_note)

    tree_fig = plot_phylo_tree(
        result.root,
        title=f"Cây phát sinh chủng loại — {result.algorithm}",
        mode=tree_mode,
        is_rooted=result.is_rooted,
        nj_display=nj_display,
    )
    st.plotly_chart(
        tree_fig,
        theme=None,
        config=get_plotly_config(f"tree_{result.algorithm.lower()}", export_fmt),
        alt=(
            f"Cây phát sinh chủng loại dựng bằng {result.algorithm} "
            f"từ {len(dist_result.labels)} đơn vị phân loại ({tree_mode})."
        ),
    )

    with st.expander("Xem từng bước gộp cụm", expanded=False):
        max_step = max(1, len(result.steps))
        saved_step = max(1, min(int(st.session_state.get("saved_recon_step", 1)), max_step))
        if max_step > 1:
            if "recon_step_slider" in st.session_state:
                curr_step = int(st.session_state["recon_step_slider"])
                if curr_step < 1 or curr_step > max_step:
                    st.session_state["recon_step_slider"] = max(1, min(curr_step, max_step))
                step_num = st.slider(
                    "Chọn bước gộp cụm",
                    min_value=1,
                    max_value=max_step,
                    key="recon_step_slider",
                )
            else:
                step_num = st.slider(
                    "Chọn bước gộp cụm",
                    min_value=1,
                    max_value=max_step,
                    value=saved_step,
                    key="recon_step_slider",
                )
        else:
            step_num = 1
            st.caption("Chỉ có 1 bước gộp với 2 đơn vị phân loại.")
        st.session_state["saved_recon_step"] = int(step_num)
        _render_step_inspector(algo, result.steps[step_num - 1])
