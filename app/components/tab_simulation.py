"""Tab 4: JC69 evolutionary simulation laboratory and statistical benchmark."""

from pathlib import Path

import pandas as pd
import streamlit as st

from app.plotting import (
    get_plotly_config,
    plot_accuracy_curves,
    plot_benchmark_boxplot,
    plot_resource_curves,
)
from phylo.benchmark import BenchmarkResult, run_benchmark

RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "results"


def _format_summary_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Rename summary DataFrame columns into readable Vietnamese labels."""
    return summary_df.rename(
        columns={
            "n_taxa": "Số loài (n)",
            "seq_length": "Độ dài chuỗi (L)",
            "sigma": "Độ lệch đồng hồ (σ)",
            "algorithm": "Thuật toán",
            "replicates": "Số lần lặp (R)",
            "nrf_mean": "nRF trung bình",
            "nrf_std": "Độ lệch chuẩn nRF",
            "nrf_median": "nRF trung vị",
            "nrf_iqr": "Khoảng tứ phân vị (IQR)",
            "exact_rate": "Tỷ lệ đúng tuyệt đối",
            "runtime_ms_mean": "Thời gian TB (ms)",
            "peak_memory_kb_mean": "Bộ nhớ đỉnh TB (KB)",
        }
    )


def _wilcoxon_conclusion(row: pd.Series) -> str:
    """Return a concise Vietnamese statistical conclusion for a paired Wilcoxon row."""
    if not bool(row["significant_005"]):
        return "Không khác biệt"
    median_diff = float(row["median_diff"])
    if median_diff < 0.0:
        return f"{row['algo_a']} tốt hơn"
    if median_diff > 0.0:
        return f"{row['algo_b']} tốt hơn"
    mean_diff = float(row["mean_diff"])
    if mean_diff < 0.0:
        return f"{row['algo_a']} tốt hơn"
    if mean_diff > 0.0:
        return f"{row['algo_b']} tốt hơn"
    return "Không khác biệt"


def _format_wilcoxon_df(wilcoxon_df: pd.DataFrame) -> pd.DataFrame:
    """Rename Wilcoxon test DataFrame columns and format Vietnamese conclusions."""
    formatted = wilcoxon_df.copy()
    formatted["Kết luận"] = formatted.apply(_wilcoxon_conclusion, axis=1)
    formatted["Ý nghĩa (p < 0.05)"] = formatted["significant_005"].map(
        {True: "Có ý nghĩa", False: "Không có ý nghĩa"}
    )
    formatted = formatted.drop(columns=["algo_a", "algo_b", "significant_005"])
    return formatted.rename(
        columns={
            "n_taxa": "Số loài (n)",
            "seq_length": "Độ dài chuỗi (L)",
            "sigma": "Độ lệch đồng hồ (σ)",
            "comparison": "Cặp so sánh (A vs B)",
            "statistic": "Thống kê W",
            "p_value": "Giá trị p",
            "mean_diff": "Chênh lệch nRF (A − B)",
            "median_diff": "Chênh lệch trung vị",
        }
    )


def render_tab_simulation() -> None:
    """Render Tab 4: Simulation config, benchmark execution, charts, and Wilcoxon table."""
    with st.container(border=True):
        cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
        with cfg_col1:
            saved_n_taxa = st.session_state.get("saved_sim_n_taxa", [8, 12])
            n_taxa_list = st.multiselect(
                "Số lượng loài (n)",
                options=[6, 8, 10, 12, 16, 20, 25, 30],
                default=saved_n_taxa,
                key="sim_n_taxa",
            )
            st.session_state["saved_sim_n_taxa"] = list(n_taxa_list)
        with cfg_col2:
            saved_seq_lengths = st.session_state.get("saved_sim_seq_lengths", [250, 1000])
            seq_lengths = st.multiselect(
                "Độ dài chuỗi DNA (L)",
                options=[100, 250, 500, 1000, 2000],
                default=saved_seq_lengths,
                key="sim_seq_lengths",
            )
            st.session_state["saved_sim_seq_lengths"] = list(seq_lengths)
        with cfg_col3:
            saved_sigmas = st.session_state.get("saved_sim_sigmas", [0.0, 0.5, 1.0])
            sigmas = st.multiselect(
                "Vi phạm đồng hồ phân tử (σ)",
                options=[0.0, 0.25, 0.5, 1.0, 1.5],
                default=saved_sigmas,
                key="sim_sigmas",
            )
            st.session_state["saved_sim_sigmas"] = list(sigmas)

        r_col1, r_col2, r_col3 = st.columns([1.1, 0.85, 1.15], vertical_alignment="bottom")
        with r_col1:
            saved_replicates = int(st.session_state.get("saved_sim_replicates", 10))
            replicates = st.number_input(
                "Số lần lặp (R)",
                min_value=1,
                max_value=100,
                value=saved_replicates,
                step=1,
                key="sim_replicates",
            )
            st.session_state["saved_sim_replicates"] = int(replicates)
        with r_col2, st.popover("Nâng cao", icon=":material/tune:", width="stretch"):
            saved_seed = int(st.session_state.get("saved_sim_seed", 42))
            seed = st.number_input(
                "Hạt giống (seed)",
                min_value=0,
                max_value=999999,
                value=saved_seed,
                step=1,
                key="sim_seed",
            )
            st.session_state["saved_sim_seed"] = int(seed)
            saved_tree_height = float(st.session_state.get("saved_sim_tree_height", 0.5))
            tree_height = st.number_input(
                "Chiều cao cây",
                min_value=0.05,
                max_value=5.0,
                value=saved_tree_height,
                step=0.05,
                key="sim_tree_height",
            )
            st.session_state["saved_sim_tree_height"] = float(tree_height)
            saved_metric = st.session_state.get("saved_sim_metric", "jc")
            metric = (
                st.segmented_control(
                    "Thước đo",
                    options=["jc", "p"],
                    default=saved_metric,
                    format_func=lambda m: "JC69" if m == "jc" else "p-distance",
                    required=True,
                    key="sim_metric",
                )
                or saved_metric
            )
            st.session_state["saved_sim_metric"] = metric
        with r_col3:
            run_clicked = st.button(
                "Chạy mô phỏng",
                type="primary",
                key="btn_run_benchmark",
                width="stretch",
            )

        total_trials = len(n_taxa_list) * len(seq_lengths) * len(sigmas) * int(replicates)
        st.caption(
            f"Tổng số lượt mô phỏng: {total_trials} cây × 3 thuật toán = {total_trials * 3} lần chạy."
        )

    if run_clicked:
        if not n_taxa_list or not seq_lengths or not sigmas:
            st.error("Vui lòng chọn ít nhất một giá trị cho n, L và σ trước khi chạy.")
            return

        progress_bar = st.progress(0.0)
        status_box = st.empty()

        def _on_progress(done: int, total: int, msg: str) -> None:
            ratio = min(max(done / max(total, 1), 0.0), 1.0)
            progress_bar.progress(ratio)
            status_box.caption(f"Tiến độ: {done}/{total} ({msg})")

        bench = run_benchmark(
            n_taxa_list=sorted(int(x) for x in n_taxa_list),
            seq_lengths=sorted(int(x) for x in seq_lengths),
            sigmas=sorted(float(x) for x in sigmas),
            replicates=int(replicates),
            seed=int(seed),
            tree_height=float(tree_height),
            metric=metric,
            progress_callback=_on_progress,
        )
        st.session_state["benchmark_result"] = bench
        progress_bar.empty()
        status_box.empty()
        st.toast("Đã hoàn tất mô phỏng.", icon=":material/check_circle:")

    bench_result: BenchmarkResult | None = st.session_state.get("benchmark_result")
    if bench_result is None:
        st.caption("Chọn tham số và nhấn Chạy mô phỏng.")
        return

    if bench_result.saturated_pairs > 0:
        st.caption(
            f"Lưu ý: Có {bench_result.saturated_pairs} cặp chuỗi đạt ngưỡng bão hòa Jukes–Cantor "
            "(p ≥ 0.75) và đã được giới hạn giá trị để hoàn tất đánh giá."
        )

    sub_charts, sub_stats, sub_export = st.tabs(
        ["Biểu đồ", "Kiểm định Wilcoxon", "Dữ liệu & Xuất CSV"]
    )

    with sub_charts:
        combos = (
            bench_result.raw_df[["n_taxa", "seq_length", "sigma"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        plot_raw_df = bench_result.raw_df
        if len(combos) >= 2:
            slice_map: dict[str, tuple[int, int, float]] = {
                f"n={int(row.n_taxa)} · L={int(row.seq_length)} · σ={row.sigma:g}": (
                    int(row.n_taxa),
                    int(row.seq_length),
                    float(row.sigma),
                )
                for row in combos.itertuples(index=False)
            }
            slice_options = ["Tất cả", *slice_map.keys()]
            if (
                "sim_boxplot_slice" in st.session_state
                and st.session_state["sim_boxplot_slice"] not in slice_options
            ):
                del st.session_state["sim_boxplot_slice"]
            saved_slice = st.session_state.get("saved_sim_slice", "Tất cả")
            if saved_slice not in slice_options:
                saved_slice = "Tất cả"
            selected_slice = st.selectbox(
                "Lọc cấu hình cho Boxplot",
                options=slice_options,
                index=slice_options.index(saved_slice),
                width=320,
                key="sim_boxplot_slice",
            )
            st.session_state["saved_sim_slice"] = selected_slice
            if selected_slice != "Tất cả":
                s_n, s_l, s_sig = slice_map[selected_slice]
                plot_raw_df = bench_result.raw_df[
                    (bench_result.raw_df["n_taxa"] == s_n)
                    & (bench_result.raw_df["seq_length"] == s_l)
                    & (bench_result.raw_df["sigma"] == s_sig)
                ]

        st.plotly_chart(
            plot_benchmark_boxplot(plot_raw_df),
            theme=None,
            config=get_plotly_config("benchmark_boxplot", "svg"),
            alt="Phân bố sai số topology chuẩn hóa (nRF) của ba thuật toán UPGMA, WPGMA và NJ.",
        )

        rendered_curves = 0
        if bench_result.summary_df["sigma"].nunique() >= 2:
            rendered_curves += 1
            st.plotly_chart(
                plot_accuracy_curves(
                    bench_result.summary_df,
                    x_col="sigma",
                    title="nRF theo σ",
                ),
                theme=None,
                config=get_plotly_config("accuracy_vs_sigma", "svg"),
                alt="So sánh nRF trung bình và tỷ lệ tái dựng đúng khi mức vi phạm đồng hồ σ thay đổi.",
            )
        if bench_result.summary_df["seq_length"].nunique() >= 2:
            rendered_curves += 1
            st.plotly_chart(
                plot_accuracy_curves(
                    bench_result.summary_df,
                    x_col="seq_length",
                    title="nRF theo L",
                ),
                theme=None,
                config=get_plotly_config("accuracy_vs_seq_length", "svg"),
                alt="Xu hướng giảm sai số nRF và tăng tỷ lệ tái dựng đúng khi độ dài chuỗi DNA L tăng.",
            )
        if bench_result.summary_df["n_taxa"].nunique() >= 2:
            rendered_curves += 1
            st.plotly_chart(
                plot_resource_curves(bench_result.summary_df),
                theme=None,
                config=get_plotly_config("resource_vs_n_taxa", "svg"),
                alt="Thời gian chạy trung bình và bộ nhớ đỉnh của UPGMA, WPGMA và NJ theo số lượng loài n.",
            )
        if rendered_curves == 0:
            st.caption("Chọn ít nhất 2 mức cho σ, L hoặc n để hiển thị biểu đồ đường xu hướng.")

    with sub_stats:
        wilcoxon_col_cfg = {
            "Số loài (n)": st.column_config.NumberColumn("Số loài (n)", format="%d"),
            "Độ dài chuỗi (L)": st.column_config.NumberColumn("Độ dài chuỗi (L)", format="%d"),
            "Độ lệch đồng hồ (σ)": st.column_config.NumberColumn(
                "Độ lệch đồng hồ (σ)", format="%.2f"
            ),
            "Thống kê W": st.column_config.NumberColumn("Thống kê W", format="%.2f"),
            "Giá trị p": st.column_config.NumberColumn("Giá trị p", format="%.4f"),
            "Chênh lệch nRF (A − B)": st.column_config.NumberColumn(
                "Chênh lệch nRF (A − B)", format="%.4f"
            ),
            "Chênh lệch trung vị": st.column_config.NumberColumn(
                "Chênh lệch trung vị", format="%.4f"
            ),
        }
        st.dataframe(
            _format_wilcoxon_df(bench_result.wilcoxon_df),
            column_config=wilcoxon_col_cfg,
            hide_index=True,
            alt="Kết quả kiểm định Wilcoxon ghép cặp và kết luận so sánh nRF giữa các cặp thuật toán.",
        )
        with st.expander("Bảng thống kê theo cấu hình", expanded=False):
            summary_col_cfg = {
                "Số loài (n)": st.column_config.NumberColumn("Số loài (n)", format="%d"),
                "Độ dài chuỗi (L)": st.column_config.NumberColumn("Độ dài chuỗi (L)", format="%d"),
                "Độ lệch đồng hồ (σ)": st.column_config.NumberColumn(
                    "Độ lệch đồng hồ (σ)", format="%.2f"
                ),
                "Số lần lặp (R)": st.column_config.NumberColumn("Số lần lặp (R)", format="%d"),
                "nRF trung bình": st.column_config.NumberColumn("nRF trung bình", format="%.4f"),
                "Độ lệch chuẩn nRF": st.column_config.NumberColumn(
                    "Độ lệch chuẩn nRF", format="%.4f"
                ),
                "nRF trung vị": st.column_config.NumberColumn("nRF trung vị", format="%.4f"),
                "Khoảng tứ phân vị (IQR)": st.column_config.NumberColumn(
                    "Khoảng tứ phân vị (IQR)", format="%.4f"
                ),
                "Tỷ lệ đúng tuyệt đối": st.column_config.NumberColumn(
                    "Tỷ lệ đúng tuyệt đối", format="percent"
                ),
                "Thời gian TB (ms)": st.column_config.NumberColumn(
                    "Thời gian TB (ms)", format="%.2f"
                ),
                "Bộ nhớ đỉnh TB (KB)": st.column_config.NumberColumn(
                    "Bộ nhớ đỉnh TB (KB)", format="%.1f"
                ),
            }
            st.dataframe(
                _format_summary_df(bench_result.summary_df),
                column_config=summary_col_cfg,
                hide_index=True,
                alt="Thống kê trung bình, độ lệch chuẩn, trung vị, IQR, tỷ lệ đúng và tài nguyên theo từng cấu hình.",
            )

    with sub_export, st.container(horizontal=True):
        st.download_button(
            label="Dữ liệu thô (.csv)",
            data=bench_result.raw_df.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_raw.csv",
            mime="text/csv",
            icon=":material/download:",
            key="btn_dl_raw_csv",
        )
        st.download_button(
            label="Bảng tổng hợp (.csv)",
            data=bench_result.summary_df.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_summary.csv",
            mime="text/csv",
            icon=":material/download:",
            key="btn_dl_summary_csv",
        )
        st.download_button(
            label="Bảng Wilcoxon (.csv)",
            data=bench_result.wilcoxon_df.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_wilcoxon.csv",
            mime="text/csv",
            icon=":material/download:",
            key="btn_dl_wilcoxon_csv",
        )
        if st.button(
            "Lưu vào data/results/",
            icon=":material/save:",
            key="btn_save_results_disk",
        ):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            bench_result.raw_df.to_csv(RESULTS_DIR / "benchmark_raw.csv", index=False)
            bench_result.summary_df.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
            bench_result.wilcoxon_df.to_csv(RESULTS_DIR / "benchmark_wilcoxon.csv", index=False)
            st.success(f"Đã lưu 3 tệp CSV vào `{RESULTS_DIR}`.")
