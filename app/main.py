"""Entrypoint for the Phylogenetic Research Workbench (Streamlit + Plotly)."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
for _path in (str(_PROJECT_ROOT), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import streamlit as st  # noqa: E402

from app.components import initialize_default_data_state  # noqa: E402

_PAGES_DIR = Path(__file__).resolve().parent / "app_pages"


def main() -> None:
    """Configure page layout, initialize shared state, and run top navigation."""
    st.set_page_config(
        page_icon=":material/account_tree:",
        layout="wide",
    )

    initialize_default_data_state()

    pages = [
        st.Page(
            _PAGES_DIR / "data.py",
            title="Dữ liệu & Khoảng cách",
            icon=":material/table_chart:",
            url_path="data",
            default=True,
            help=(
                "Nạp dữ liệu FASTA mẫu hoặc tải tệp gióng hàng, cắt đầu thừa "
                "và tính ma trận khoảng cách JC69 hoặc p-distance."
            ),
        ),
        st.Page(
            _PAGES_DIR / "reconstruct.py",
            title="Dựng cây",
            icon=":material/account_tree:",
            url_path="reconstruct",
            help=(
                "Dựng cây phát sinh chủng loại bằng UPGMA, WPGMA hoặc Neighbor-Joining, "
                "xem từng bước gộp cụm và đối chiếu chuẩn SciPy/Biopython."
            ),
        ),
        st.Page(
            _PAGES_DIR / "compare.py",
            title="So sánh",
            icon=":material/compare_arrows:",
            url_path="compare",
            help=(
                "So sánh song song hai thuật toán dựng cây theo khoảng cách Robinson–Foulds "
                "và kiểm tra các phân hoạch (splits) khác biệt."
            ),
        ),
        st.Page(
            _PAGES_DIR / "simulation.py",
            title="Mô phỏng",
            icon=":material/science:",
            url_path="simulation",
            help=(
                "Mô phỏng tiến hóa DNA theo mô hình JC69, đánh giá độ chính xác nRF, "
                "tài nguyên tính toán và kiểm định Wilcoxon ghép cặp."
            ),
        ),
    ]

    nav = st.navigation(pages, position="top")
    nav.run()


if __name__ == "__main__":
    main()
