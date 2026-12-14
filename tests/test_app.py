"""Unit and Streamlit AppTest integration tests for app/ (Phase 6)."""

import sys
import tomllib
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_APP_MAIN = str(_PROJECT_ROOT / "app" / "main.py")
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from app.plotting import (  # noqa: E402
    get_plotly_config,
    plot_accuracy_curves,
    plot_benchmark_boxplot,
    plot_distance_heatmap,
    plot_phylo_tree,
    plot_resource_curves,
)
from streamlit.testing.v1 import AppTest  # noqa: E402

from phylo.algorithms import neighbor_joining, upgma  # noqa: E402
from phylo.benchmark import run_benchmark  # noqa: E402
from phylo.metrics import robinson_foulds  # noqa: E402
from phylo.tree_utils import extract_unrooted_splits, to_newick  # noqa: E402


def _sample_distance_matrix() -> tuple[np.ndarray, list[str]]:
    labels = ["A", "B", "C", "D"]
    dm = np.array(
        [
            [0.0, 0.7, 0.25, 0.75],
            [0.7, 0.0, 0.75, 1.25],
            [0.25, 0.75, 0.0, 0.7],
            [0.75, 1.25, 0.7, 0.0],
        ]
    )
    return dm, labels


def test_plotting_heatmap_handles_nan_and_config() -> None:
    labels = ["A", "B", "C"]
    dm = np.array(
        [
            [0.0, 0.2, np.nan],
            [0.2, 0.0, 0.4],
            [np.nan, 0.4, 0.0],
        ]
    )
    fig = plot_distance_heatmap(labels, dm, title="Heatmap kiểm thử")
    assert fig.data[0].type == "heatmap"
    assert "NaN" in fig.layout.title.text
    assert fig.data[0].text[0][2] == "NaN"
    assert fig.layout.xaxis.automargin is True
    assert fig.layout.yaxis.automargin is True
    assert fig.layout.xaxis.constrain == "domain"
    assert fig.layout.yaxis.constrain == "domain"
    assert fig.data[0].texttemplate == "%{text}"
    assert fig.data[0].text[0][1] == "0.200"
    assert fig.data[0].customdata[0][1] == "0.2000"

    # Adaptive precision: 9 <= n <= 12 uses 2 decimals on cells, 4 decimals in hover customdata
    labels_10 = [f"Taxon_{i}" for i in range(10)]
    dm_10 = np.full((10, 10), 0.1234)
    np.fill_diagonal(dm_10, 0.0)
    fig_10 = plot_distance_heatmap(labels_10, dm_10)
    assert fig_10.data[0].texttemplate == "%{text}"
    assert fig_10.data[0].text[0][1] == "0.12"
    assert fig_10.data[0].customdata[0][1] == "0.1234"
    assert fig_10.layout.xaxis.constrain == "domain"
    assert fig_10.layout.yaxis.constrain == "domain"

    # n > 12 omits texttemplate while keeping 4-decimal hover text
    labels_14 = [f"Taxon_{i}" for i in range(14)]
    dm_14 = np.full((14, 14), 0.1234)
    np.fill_diagonal(dm_14, 0.0)
    fig_14 = plot_distance_heatmap(labels_14, dm_14)
    assert fig_14.data[0].texttemplate is None
    assert fig_14.data[0].customdata[0][1] == "0.1234"

    cfg_svg = get_plotly_config("my_plot", "svg")
    assert cfg_svg["toImageButtonOptions"]["format"] == "svg"
    cfg_png = get_plotly_config("my_plot", "png")
    assert cfg_png["toImageButtonOptions"]["format"] == "png"


def test_plotting_tree_modes_midpoint_non_mutating_and_highlights() -> None:
    dm, labels = _sample_distance_matrix()
    u_res = upgma(dm, labels)
    nj_res = neighbor_joining(dm, labels)

    orig_newick = to_newick(nj_res.root)
    orig_splits = extract_unrooted_splits(nj_res.root)

    fig_phy = plot_phylo_tree(u_res.root, "UPGMA Phylogram", mode="phylogram", is_rooted=True)
    fig_cla = plot_phylo_tree(
        u_res.root, "UPGMA Cladogram", mode="cladogram", is_rooted=True, height=500
    )
    assert len(fig_phy.data) >= 3
    assert len(fig_cla.data) >= 3
    assert fig_cla.layout.height == 500
    assert fig_cla.layout.xaxis.showticklabels is False
    assert fig_phy.layout.xaxis.showticklabels is True
    assert fig_phy.layout.legend.y < 0
    assert fig_cla.layout.legend.y < 0

    fig_mid = plot_phylo_tree(
        nj_res.root,
        "NJ Midpoint",
        mode="phylogram",
        is_rooted=False,
        nj_display="midpoint",
    )
    assert "Midpoint (chỉ để trực quan hóa — topology vẫn là không gốc)" in fig_mid.layout.title.text
    assert fig_mid.layout.legend.y < 0
    assert to_newick(nj_res.root) == orig_newick
    assert extract_unrooted_splits(nj_res.root) == orig_splits

    fig_rad = plot_phylo_tree(
        nj_res.root,
        "NJ Radial",
        mode="phylogram",
        is_rooted=False,
        nj_display="radial",
    )
    assert "không gốc" in fig_rad.layout.title.text.lower()
    assert fig_rad.layout.legend.y < 0

    rf_res = robinson_foulds(u_res.root, nj_res.root)
    fig_cmp = plot_phylo_tree(
        nj_res.root,
        "NJ Diff",
        mode="phylogram",
        is_rooted=False,
        nj_display="midpoint",
        highlight_splits=rf_res.only_in_tree2,
    )
    trace_names = {tr.name for tr in fig_cmp.data if tr.name}
    assert "Split khác biệt" in trace_names
    assert fig_cmp.layout.legend.y <= -0.25
    assert fig_cmp.layout.margin.t == 64
    assert fig_cmp.layout.margin.b == 104

    fig_cmp_clad = plot_phylo_tree(
        u_res.root,
        "UPGMA Diff",
        mode="cladogram",
        is_rooted=True,
        highlight_splits=rf_res.only_in_tree1,
    )
    assert fig_cmp_clad.layout.margin.t == 64
    assert fig_cmp_clad.layout.margin.b == 48
    assert fig_cmp_clad.layout.legend.y == -0.06

    # Radial tree scales proportionally to max_r on small distances (not floored at 0.5)
    small_nj = neighbor_joining(dm * 0.02, labels)
    fig_small_rad = plot_phylo_tree(
        small_nj.root, "Small NJ Radial", is_rooted=False, nj_display="radial"
    )
    assert fig_small_rad.layout.xaxis.range[1] < 0.1
    text_positions = {tr.textposition for tr in fig_small_rad.data if tr.mode == "text"}
    assert "middle right" in text_positions
    assert "middle left" in text_positions

    # Radial tree de-overlaps tightly clustered leaf labels in each hemisphere
    from phylo.distance import compute_distance_matrix
    from phylo.io_fasta import parse_fasta_file

    recs_16s = parse_fasta_file(_PROJECT_ROOT / "data" / "samples" / "16s_rrna_demo.fasta")
    dm_16s = compute_distance_matrix(recs_16s, metric="jc", gap_mode="pairwise")
    nj_16s = neighbor_joining(dm_16s.matrix, dm_16s.labels)
    fig_16s_rad = plot_phylo_tree(
        nj_16s.root, "16S NJ Radial", is_rooted=False, nj_display="radial", height=400
    )
    y_span = fig_16s_rad.layout.yaxis.range[1] - fig_16s_rad.layout.yaxis.range[0]
    x_span = fig_16s_rad.layout.xaxis.range[1] - fig_16s_rad.layout.xaxis.range[0]
    assert y_span < x_span
    for tr in fig_16s_rad.data:
        if tr.mode == "text":
            ys_sorted = sorted(tr.y)
            gaps = [ys_sorted[k + 1] - ys_sorted[k] for k in range(len(ys_sorted) - 1)]
            assert all(g >= 0.02 for g in gaps)

    # Long taxon names receive wider x-axis / radial bounds to prevent label clipping
    long_labels = [f"Very_Long_Bacterial_Taxon_Name_{i}" for i in range(4)]
    long_nj = neighbor_joining(dm, long_labels)
    fig_long_rect = plot_phylo_tree(long_nj.root, "Long Rect", is_rooted=False, nj_display="midpoint")
    fig_short_rect = plot_phylo_tree(nj_res.root, "Short Rect", is_rooted=False, nj_display="midpoint")
    assert fig_long_rect.layout.xaxis.range[1] > fig_short_rect.layout.xaxis.range[1]

    fig_long_rad = plot_phylo_tree(long_nj.root, "Long Rad", is_rooted=False, nj_display="radial")
    fig_short_rad = plot_phylo_tree(nj_res.root, "Short Rad", is_rooted=False, nj_display="radial")
    assert fig_long_rad.layout.xaxis.range[1] > fig_short_rad.layout.xaxis.range[1]


def test_plotting_benchmark_charts() -> None:
    bench = run_benchmark(
        n_taxa_list=[6, 8],
        seq_lengths=[100, 200],
        sigmas=[0.0, 0.5],
        replicates=2,
        seed=7,
    )
    fig_box = plot_benchmark_boxplot(bench.raw_df)
    assert len(fig_box.data) == 3
    assert all(tr.boxmean is True for tr in fig_box.data)
    assert fig_box.layout.yaxis.range[0] == -0.03

    fig_sig = plot_accuracy_curves(bench.summary_df, "sigma", "Theo sigma")
    assert len(fig_sig.data) == 6
    assert fig_sig.layout.legend.y <= -0.25
    wpgma_sig = [tr for tr in fig_sig.data if tr.name == "WPGMA"]
    assert len(wpgma_sig) == 2
    assert all(tr.line.dash == "dash" and tr.marker.symbol == "diamond" for tr in wpgma_sig)

    fig_len = plot_accuracy_curves(bench.summary_df, "seq_length", "Theo L")
    assert len(fig_len.data) == 6
    assert fig_len.layout.legend.y <= -0.25

    fig_res = plot_resource_curves(bench.summary_df)
    assert len(fig_res.data) == 6
    assert fig_res.layout.legend.y <= -0.25
    wpgma_res = [tr for tr in fig_res.data if tr.name == "WPGMA"]
    assert len(wpgma_res) == 2
    assert all(tr.line.dash == "dash" and tr.marker.symbol == "diamond" for tr in wpgma_res)

    with pytest.raises(ValueError, match="not found"):
        plot_accuracy_curves(bench.summary_df, "missing_col", "Invalid")


def test_streamlit_config_locked_light_theme() -> None:
    cfg_path = _PROJECT_ROOT / ".streamlit" / "config.toml"
    assert cfg_path.is_file()
    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "[theme.dark]" not in raw_text
    cfg = tomllib.loads(raw_text)
    theme = cfg.get("theme", {})
    assert theme.get("base") == "light"
    assert theme.get("baseRadius") == "4px"
    assert theme.get("buttonRadius") == "4px"
    assert theme.get("primaryColor") == "#0078D4"
    assert "dark" not in theme


def test_apptest_initial_load_and_tab1_interactions() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0
    assert at.session_state["dist_result"] is not None
    assert not any(c.value.startswith("Dữ liệu:") for c in at.caption)
    assert list(at.dataframe[0].value.columns) == ["Chuỗi", "Gap (%)", "IUPAC", "N", "ACGT"]

    # Switch sample to 16s_rrna_demo.fasta and apply trim_ends
    at.selectbox(key="sample_selector").set_value("16s_rrna_demo.fasta").run()
    assert not at.exception
    assert at.session_state["loaded_sample_key"] == "16s_rrna_demo.fasta"

    at.slider(key="trim_max_gap_ratio").set_value(0.2).run()
    at.button(key="btn_apply_trim").click().run()
    assert not at.exception
    assert at.session_state["is_trimmed"] is True

    at.button(key="btn_reset_trim").click().run()
    assert not at.exception
    assert at.session_state["is_trimmed"] is False

    # Switch distance metric and gap mode
    at.segmented_control(key="dist_metric").set_value("p").run()
    at.segmented_control(key="dist_gap_mode").set_value("complete").run()
    assert not at.exception
    assert at.session_state["dist_result"].metric == "p"
    assert at.session_state["dist_result"].gap_mode == "complete"


def test_apptest_preserves_user_selections_across_page_switches() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception

    at.selectbox(key="sample_selector").set_value("non_clock_fast.fasta").run()
    at.segmented_control(key="dist_metric").set_value("p").run()
    assert not at.exception
    assert at.session_state["loaded_sample_key"] == "non_clock_fast.fasta"
    assert at.session_state["dist_result"].metric == "p"

    at.switch_page("app_pages/reconstruct.py").run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0

    at.switch_page("app_pages/data.py").run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0
    assert at.selectbox(key="sample_selector").value == "non_clock_fast.fasta"
    assert at.segmented_control(key="dist_metric").value == "p"
    assert at.session_state["dist_result"].metric == "p"


def test_apptest_tab2_and_tab3_interactions() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to non_clock_fast.fasta where UPGMA and NJ differ
    at.selectbox(key="sample_selector").set_value("non_clock_fast.fasta").run()
    assert not at.exception

    # Page 2 (reconstruct.py): test NJ, radial layout, cladogram, step slider, clamp negative
    at.switch_page("app_pages/reconstruct.py").run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0
    at.segmented_control(key="recon_algo").set_value("NJ").run()
    assert not at.exception
    at.toggle(key="recon_clamp_neg").set_value(True).run()
    at.segmented_control(key="recon_nj_display").set_value("radial").run()
    at.segmented_control(key="recon_tree_mode").set_value("cladogram").run()
    at.segmented_control(key="recon_export_fmt").set_value("png").run()
    at.slider(key="recon_step_slider").set_value(2).run()
    assert not at.exception

    # Page 2: also check WPGMA
    at.segmented_control(key="recon_algo").set_value("WPGMA").run()
    assert not at.exception

    # Page 3 (compare.py): compare WPGMA vs NJ in radial mode
    at.switch_page("app_pages/compare.py").run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0
    at.selectbox(key="cmp_algo1").set_value("WPGMA").run()
    at.selectbox(key="cmp_algo2").set_value("NJ").run()
    at.segmented_control(key="cmp_nj_display").set_value("radial").run()
    at.toggle(key="cmp_clamp_neg").set_value(True).run()
    assert not at.exception


def test_apptest_tab4_benchmark_execution() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception

    at.switch_page("app_pages/simulation.py").run()
    assert not at.exception
    assert len(at.title) == 0
    assert len(at.sidebar) == 0

    at.multiselect(key="sim_n_taxa").set_value([6]).run()
    at.multiselect(key="sim_seq_lengths").set_value([100, 250]).run()
    at.multiselect(key="sim_sigmas").set_value([0.0, 1.0]).run()
    at.number_input(key="sim_replicates").set_value(2).run()
    at.number_input(key="sim_seed").set_value(7).run()
    at.number_input(key="sim_tree_height").set_value(0.4).run()
    at.segmented_control(key="sim_metric").set_value("p").run()
    at.button(key="btn_run_benchmark").click().run()

    assert not at.exception
    bench = at.session_state["benchmark_result"]
    assert bench is not None
    assert len(bench.raw_df) == 1 * 2 * 2 * 2 * 3
    assert not bench.summary_df.empty
    assert not bench.wilcoxon_df.empty

    # Exercise Boxplot slice filter across multiple configs
    at.selectbox(key="sim_boxplot_slice").set_value("n=6 · L=100 · σ=0").run()
    assert not at.exception


def test_apptest_dataset_switch_clamps_stale_recon_step_slider() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception

    # 10-taxa dataset has 9 merge steps
    at.selectbox(key="sample_selector").set_value("16s_rrna_demo.fasta").run()
    assert not at.exception
    at.switch_page("app_pages/reconstruct.py").run()
    assert not at.exception
    at.slider(key="recon_step_slider").set_value(9).run()
    assert not at.exception
    assert at.slider(key="recon_step_slider").value == 9

    # Switching to 5-taxa dataset (4 merge steps) must clamp stale slider without crashing
    at.switch_page("app_pages/data.py").run()
    assert not at.exception
    at.selectbox(key="sample_selector").set_value("non_clock_fast.fasta").run()
    assert not at.exception
    at.switch_page("app_pages/reconstruct.py").run()
    assert not at.exception
    assert at.slider(key="recon_step_slider").value == 4


def test_apptest_nan_distance_guard_does_not_crash() -> None:
    def _run_guarded_tabs() -> None:
        import sys
        from pathlib import Path

        import numpy as np
        import streamlit as st

        root_dir = Path.cwd()
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))

        from app.components.tab_compare import render_tab_compare
        from app.components.tab_reconstruct import render_tab_reconstruct

        from phylo.distance import DistanceResult

        nan_dm = np.array(
            [
                [0.0, 0.2, np.nan],
                [0.2, 0.0, 0.3],
                [np.nan, 0.3, 0.0],
            ]
        )
        nan_res = DistanceResult(
            labels=["S1", "S2", "S3"],
            matrix=nan_dm,
            p_matrix=np.array([[0.0, 0.18, 0.80], [0.18, 0.0, 0.25], [0.80, 0.25, 0.0]]),
            valid_sites=np.full((3, 3), 100, dtype=np.int64),
            metric="jc",
            gap_mode="pairwise",
            total_columns=100,
            complete_columns=100,
            warnings=[
                "Pair (S1, S3): p-distance = 0.8000 >= 0.75 (JC69 saturation); distance set to NaN."
            ],
        )
        st.session_state["dist_result"] = nan_res
        render_tab_reconstruct()
        render_tab_compare()

    guarded_at = AppTest.from_function(_run_guarded_tabs, default_timeout=30)
    guarded_at.run()
    assert not guarded_at.exception
    assert len(guarded_at.warning) >= 2


def test_apptest_trim_noop_on_clock_equal_and_wilcoxon_median_first() -> None:
    import pandas as pd
    from app.components.tab_simulation import _wilcoxon_conclusion

    at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["loaded_sample_key"] == "clock_equal.fasta"

    at.button(key="btn_apply_trim").click().run()
    assert not at.exception
    assert at.session_state["is_trimmed"] is False
    assert any("Không có cột đầu/cuối nào vượt ngưỡng gap." in info.value for info in at.info)

    row_median = pd.Series(
        {
            "algo_a": "NJ",
            "algo_b": "UPGMA",
            "significant_005": True,
            "median_diff": -0.1,
            "mean_diff": 0.2,
        }
    )
    assert _wilcoxon_conclusion(row_median) == "NJ tốt hơn"

    row_fallback = pd.Series(
        {
            "algo_a": "NJ",
            "algo_b": "UPGMA",
            "significant_005": True,
            "median_diff": 0.0,
            "mean_diff": 0.05,
        }
    )
    assert _wilcoxon_conclusion(row_fallback) == "UPGMA tốt hơn"


def test_apptest_compare_kpi_and_reconstruct_clamped_nj_step() -> None:
    def _run_nj_clamped_step() -> None:
        import sys
        from pathlib import Path

        import numpy as np

        root_dir = Path.cwd()
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))

        from app.components.tab_reconstruct import _render_step_inspector

        from phylo.algorithms import neighbor_joining

        # Non-additive matrix producing a negative final join branch in NJ
        dm = np.array(
            [
                [0.0, 0.24, 0.96, 0.48],
                [0.24, 0.0, 0.84, 0.32],
                [0.96, 0.84, 0.0, 0.43],
                [0.48, 0.32, 0.43, 0.0],
            ]
        )
        res = neighbor_joining(dm, ["A", "B", "C", "D"], clamp_negative_branches=True)
        _render_step_inspector("NJ", res.steps[-1])

    step_at = AppTest.from_function(_run_nj_clamped_step, default_timeout=30)
    step_at.run()
    assert not step_at.exception
    assert any("0.000000" in md.value and "đã kẹp" in md.value for md in step_at.markdown)

    # Tab 3 compare page renders 4 uniform KPI cards without delta on k3
    cmp_at = AppTest.from_file(_APP_MAIN, default_timeout=30)
    cmp_at.run()
    cmp_at.switch_page("app_pages/compare.py").run()
    assert not cmp_at.exception
    assert len(cmp_at.metric) == 4
    assert all(m.delta == "" for m in cmp_at.metric)
    assert "ms" in cmp_at.metric[3].value
