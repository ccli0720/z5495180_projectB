"""Lightrade - the investor app. Entry point for Streamlit.

    streamlit run streamlit_app.py

A thin shell: it configures the page, loads the validated artifacts once, draws
the navigation, and renders the one selected view. All logic lives in
`src/app_data.py`, `src/app_logic.py`, `src/app_charts.py`, and
`src/app_views.py`.

The app only reads the precomputed CSVs under `results/`. It never runs the ETL,
the optimisers, the walk-forward backtests, VADER, or the sentiment fusion -
those run once in `scripts/run_part_b.py`.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import streamlit as st
from src import app_views as views
from src.app_data import PRODUCT_NAME, ArtifactError, load_artifacts


def main() -> None:
    st.set_page_config(
        page_title=PRODUCT_NAME,
        page_icon=":material/monitoring:",
        layout="wide",
        # "auto": expanded on desktop, collapsed on a narrow viewport so the
        # product content is what a phone user sees first.
        initial_sidebar_state="auto",
    )
    views.inject_styles()

    try:
        data = load_artifacts()
    except ArtifactError as error:
        st.error(f"{PRODUCT_NAME} could not start: {error}", icon=":material/error:")
        st.stop()
        return

    view = views.render_sidebar(data)
    views.render_active_view(data, view)
    views.sync_query_params()


if __name__ == "__main__":
    main()
