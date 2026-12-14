"""Tab 1: FASTA data loading, alignment cleaning/statistics, and genetic distance matrix."""

from pathlib import Path

import pandas as pd
import streamlit as st

from app.cache import cached_distance_matrix, records_cache_key
from app.plotting import get_plotly_config, plot_distance_heatmap
from phylo.distance import DistanceResult
from phylo.io_fasta import (
    compute_alignment_stats,
    parse_fasta_file,
    parse_fasta_str,
    trim_ends,
)
from phylo.models import SequenceRecord

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"

SAMPLE_FILES: list[str] = [
    "clock_equal.fasta",
    "non_clock_fast.fasta",
    "16s_rrna_demo.fasta",
]

SAMPLE_LABELS: dict[str, str] = {
    "clock_equal.fasta": "Đồng hồ phân tử đều (6 loài)",
    "non_clock_fast.fasta": "Nhánh tiến hóa nhanh (5 loài)",
    "16s_rrna_demo.fasta": "16S rRNA mẫu (10 loài)",
}


def format_source_name(source_label: str | None) -> str:
    """Return a human-friendly Vietnamese label for built-in samples or raw filename for uploads."""
    if not source_label:
        return "Chưa rõ"
    return SAMPLE_LABELS.get(source_label, source_label)


def initialize_default_data_state() -> None:
    """Populate session_state with the default sample alignment and JC69 distance matrix."""
    st.session_state.setdefault("saved_source_mode", "Mẫu sẵn")
    st.session_state.setdefault("saved_sample_key", "clock_equal.fasta")
    st.session_state.setdefault("saved_dist_metric", "jc")
    st.session_state.setdefault("saved_dist_gap_mode", "pairwise")
    st.session_state.setdefault("saved_trim_max_gap_ratio", 0.5)

    if "active_records" not in st.session_state:
        default_sample = st.session_state["saved_sample_key"]
        default_file = SAMPLES_DIR / default_sample
        records = parse_fasta_file(default_file)
        st.session_state["raw_records"] = records
        st.session_state["active_records"] = list(records)
        st.session_state["source_label"] = default_sample
        st.session_state["loaded_sample_key"] = default_sample
        st.session_state["loaded_upload_sig"] = None
        st.session_state["is_trimmed"] = False

    if "dist_result" not in st.session_state:
        st.session_state["dist_result"] = cached_distance_matrix(
            records_cache_key(st.session_state["active_records"]),
            metric=st.session_state["saved_dist_metric"],
            gap_mode=st.session_state["saved_dist_gap_mode"],
        )


def _recompute_distance(
    records: list[SequenceRecord],
    metric: str,
    gap_mode: str,
) -> tuple[DistanceResult | None, str | None]:
    """Compute distance matrix via deterministic cache and return (result, error_message)."""
    try:
        return (
            cached_distance_matrix(
                records_cache_key(records),
                metric=metric,
                gap_mode=gap_mode,
            ),
            None,
        )
    except ValueError as exc:
        return None, str(exc)


def render_tab_data() -> None:
    """Render Tab 1: FASTA input, alignment QC/trimming, and distance heatmap."""
    initialize_default_data_state()

    with st.container(horizontal=True, vertical_alignment="bottom"):
        saved_source_mode = st.session_state.get("saved_source_mode", "Mẫu sẵn")
        source_mode = (
            st.segmented_control(
                "Nguồn",
                options=["Mẫu sẵn", "Tải tệp"],
                default=saved_source_mode,
                required=True,
                key="data_source_mode",
            )
            or saved_source_mode
        )
        st.session_state["saved_source_mode"] = source_mode

        if source_mode == "Mẫu sẵn":
            saved_sample = st.session_state.get("saved_sample_key", "clock_equal.fasta")
            sample_index = SAMPLE_FILES.index(saved_sample) if saved_sample in SAMPLE_FILES else 0
            selected_sample = st.selectbox(
                "Dữ liệu mẫu",
                options=SAMPLE_FILES,
                index=sample_index,
                format_func=lambda fname: SAMPLE_LABELS.get(fname, fname),
                width=270,
                key="sample_selector",
            )
            st.session_state["saved_sample_key"] = selected_sample
            if st.session_state.get("loaded_sample_key") != selected_sample or st.session_state.get(
                "loaded_upload_sig"
            ) is not None:
                records = parse_fasta_file(SAMPLES_DIR / selected_sample)
                st.session_state["raw_records"] = records
                st.session_state["active_records"] = list(records)
                st.session_state["source_label"] = selected_sample
                st.session_state["loaded_sample_key"] = selected_sample
                st.session_state["loaded_upload_sig"] = None
                st.session_state["is_trimmed"] = False
                st.session_state.pop("trim_noop_msg", None)

        saved_metric = st.session_state.get("saved_dist_metric", "jc")
        metric = (
            st.segmented_control(
                "Thước đo",
                options=["jc", "p"],
                default=saved_metric,
                format_func=lambda m: "JC69" if m == "jc" else "p-distance",
                required=True,
                key="dist_metric",
            )
            or saved_metric
        )
        st.session_state["saved_dist_metric"] = metric

        saved_gap_mode = st.session_state.get("saved_dist_gap_mode", "pairwise")
        gap_mode = (
            st.segmented_control(
                "Xử lý gap",
                options=["pairwise", "complete"],
                default=saved_gap_mode,
                format_func=lambda g: "Pairwise" if g == "pairwise" else "Complete",
                required=True,
                key="dist_gap_mode",
            )
            or saved_gap_mode
        )
        st.session_state["saved_dist_gap_mode"] = gap_mode

        raw_records: list[SequenceRecord] = st.session_state["raw_records"]
        active_records: list[SequenceRecord] = st.session_state["active_records"]

        with st.popover("Cắt đầu thừa", icon=":material/content_cut:"):
            saved_trim_ratio = float(st.session_state.get("saved_trim_max_gap_ratio", 0.5))
            max_gap_ratio = st.slider(
                "Ngưỡng gap tối đa ở hai đầu",
                min_value=0.0,
                max_value=1.0,
                value=saved_trim_ratio,
                step=0.05,
                key="trim_max_gap_ratio",
            )
            st.session_state["saved_trim_max_gap_ratio"] = float(max_gap_ratio)
            with st.container(horizontal=True):
                if st.button("Áp dụng", key="btn_apply_trim", width="stretch"):
                    try:
                        trimmed = trim_ends(raw_records, max_gap_ratio=max_gap_ratio)
                    except ValueError as exc:
                        st.warning(f"Không thể cắt hai đầu với ngưỡng {max_gap_ratio:.2f}: {exc}")
                    else:
                        raw_col_len = len(raw_records[0].sequence) if raw_records else 0
                        trimmed_col_len = len(trimmed[0].sequence) if trimmed else 0
                        if trimmed_col_len == raw_col_len:
                            st.session_state["active_records"] = list(raw_records)
                            st.session_state["is_trimmed"] = False
                            st.session_state["trim_noop_msg"] = (
                                "Không có cột đầu/cuối nào vượt ngưỡng gap."
                            )
                        else:
                            st.session_state["active_records"] = trimmed
                            st.session_state["is_trimmed"] = True
                            st.session_state.pop("trim_noop_msg", None)
                        st.rerun()
                if st.button("Khôi phục", key="btn_reset_trim", width="stretch"):
                    st.session_state["active_records"] = list(raw_records)
                    st.session_state["is_trimmed"] = False
                    st.session_state.pop("trim_noop_msg", None)
                    st.rerun()

        dist_result, dist_error = _recompute_distance(
            active_records, metric=metric, gap_mode=gap_mode
        )
        st.session_state["dist_result"] = dist_result
        df_dist: pd.DataFrame | None = None
        if dist_result is not None:
            df_dist = pd.DataFrame(
                dist_result.matrix, index=dist_result.labels, columns=dist_result.labels
            )
            csv_bytes = df_dist.to_csv(index=True).encode("utf-8")
            st.download_button(
                label="Tải CSV",
                data=csv_bytes,
                file_name=f"distance_matrix_{metric}_{gap_mode}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="btn_download_dist_csv",
            )

    if source_mode == "Tải tệp":
        uploaded = st.file_uploader(
            "Tệp FASTA đã gióng hàng (.fasta, .fa, .fna, .txt)",
            type=["fasta", "fa", "fna", "txt"],
            key="fasta_file_uploader",
        )
        if uploaded is not None:
            sig = (uploaded.name, uploaded.size)
            if st.session_state.get("loaded_upload_sig") != sig:
                prev_label = format_source_name(st.session_state.get("source_label"))
                try:
                    raw_bytes = uploaded.getvalue()
                    content = raw_bytes.decode("utf-8-sig")
                    parsed = parse_fasta_str(content)
                except UnicodeDecodeError:
                    st.error(
                        "Tệp tải lên không đúng mã hóa UTF-8. "
                        f"Đang giữ nguyên dữ liệu trước đó ({prev_label})."
                    )
                except ValueError as exc:
                    st.error(
                        f"Lỗi định dạng FASTA: {exc} "
                        f"Đang giữ nguyên dữ liệu trước đó ({prev_label})."
                    )
                else:
                    st.session_state["raw_records"] = parsed
                    st.session_state["active_records"] = list(parsed)
                    st.session_state["source_label"] = uploaded.name
                    st.session_state["loaded_upload_sig"] = sig
                    st.session_state["loaded_sample_key"] = None
                    st.session_state["is_trimmed"] = False
                    st.session_state.pop("trim_noop_msg", None)
                    st.rerun()

    raw_len = len(raw_records[0].sequence) if raw_records else 0
    active_len = len(active_records[0].sequence) if active_records else 0
    is_trimmed = bool(st.session_state.get("is_trimmed"))
    active_upload_sig = st.session_state.get("loaded_upload_sig")

    if is_trimmed or source_mode == "Tải tệp":
        with st.container(horizontal=True, vertical_alignment="center"):
            if source_mode == "Tải tệp":
                if active_upload_sig is not None:
                    st.caption(
                        f"Đang dùng tệp đã tải: **{active_upload_sig[0]}**. "
                        "Chọn tệp mới ở khung trên nếu muốn thay thế."
                    )
                else:
                    st.caption("Tải tệp FASTA từ máy tính ở khung trên.")
            if is_trimmed:
                st.badge(
                    f"Đã cắt đầu thừa: {raw_len} → {active_len} bp",
                    icon=":material/content_cut:",
                    color="blue",
                )

    noop_msg = st.session_state.pop("trim_noop_msg", None)
    if noop_msg:
        st.info(noop_msg)

    if dist_error is not None:
        st.error(f"Không thể tính ma trận khoảng cách: {dist_error}")
        return

    if dist_result is None or df_dist is None:
        return

    if dist_result.warnings:
        warning_lines = "\n".join(f"- {w}" for w in dist_result.warnings)
        st.warning(
            "Cảnh báo bão hòa Jukes–Cantor ($p \\ge 0.75$): "
            "Một số cặp chuỗi có khoảng cách JC69 không xác định (`NaN`). "
            "Chuyển sang **p-distance** hoặc cắt vùng biến động cao để dựng cây.\n\n"
            f"{warning_lines}"
        )

    stats = compute_alignment_stats(active_records)
    clean_cols_val = f"{dist_result.complete_columns}/{dist_result.total_columns}"
    metric_title = (
        "Ma trận khoảng cách Jukes–Cantor (JC69)"
        if metric == "jc"
        else "Ma trận khoảng cách p-distance"
    )

    col_map, col_info = st.columns([1.35, 1], gap="medium")

    with col_map:
        heatmap_fig = plot_distance_heatmap(
            dist_result.labels, dist_result.matrix, title=metric_title
        )
        st.plotly_chart(
            heatmap_fig,
            theme=None,
            config=get_plotly_config("distance_heatmap", "svg"),
            alt=(
                f"Khoảng cách di truyền giữa {len(dist_result.labels)} chuỗi "
                f"tính theo {metric.upper()} ({gap_mode})."
            ),
        )

    with col_info:
        r1c1, r1c2 = st.columns(2)
        r1c1.metric("Chuỗi", f"{stats.num_sequences}", border=True, height="stretch")
        r1c2.metric("Độ dài", f"{stats.alignment_length} bp", border=True, height="stretch")

        r2c1, r2c2 = st.columns(2)
        r2c1.metric(
            "Gap (-)",
            f"{stats.gap_ratio * 100:.2f}%",
            help=f"Tổng {stats.gap_count} ký tự '-'",
            border=True,
            height="stretch",
        )
        r2c2.metric(
            "Cột sạch",
            clean_cols_val,
            help=(
                f"Ký tự mơ hồ IUPAC/N: {stats.ambiguous_count} "
                f"({stats.ambiguous_ratio * 100:.2f}%, trong đó N: {stats.n_count})"
            ),
            border=True,
            height="stretch",
        )

        seq_rows = [
            {
                "Chuỗi": item.id,
                "Gap (%)": round(item.gap_ratio * 100.0, 2),
                "IUPAC": item.ambiguous_count,
                "N": item.n_count,
                "ACGT": item.valid_acgt_count,
            }
            for item in stats.per_sequence
        ]
        st.dataframe(
            pd.DataFrame(seq_rows),
            column_config={
                "Chuỗi": st.column_config.TextColumn(width="medium"),
                "Gap (%)": st.column_config.NumberColumn(format="%.2f", width="small"),
                "IUPAC": st.column_config.NumberColumn(format="%d", width="small"),
                "N": st.column_config.NumberColumn(format="%d", width="small"),
                "ACGT": st.column_config.NumberColumn(format="%d", width="small"),
            },
            hide_index=True,
            height=300,
            alt="Thống kê tỷ lệ gap, ký tự mơ hồ IUPAC, số N và số base ACGT hợp lệ của từng chuỗi.",
        )

    with st.expander("Xem bảng số ma trận", expanded=False):
        st.dataframe(
            df_dist.style.format("{:.6f}", na_rep="NaN"),
            alt=f"Giá trị số của ma trận khoảng cách {metric.upper()} giữa các cặp chuỗi.",
        )
