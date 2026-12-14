"""Streamlit tab components for the phylogenetic research workbench."""

from app.components.tab_compare import render_tab_compare
from app.components.tab_data import initialize_default_data_state, render_tab_data
from app.components.tab_reconstruct import render_tab_reconstruct
from app.components.tab_simulation import render_tab_simulation

__all__ = [
    "initialize_default_data_state",
    "render_tab_compare",
    "render_tab_data",
    "render_tab_reconstruct",
    "render_tab_simulation",
]
