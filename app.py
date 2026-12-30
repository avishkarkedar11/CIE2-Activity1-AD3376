"""Main entry point for Laptop Price Intelligence Streamlit application."""

from pathlib import Path

import streamlit as st

from utils.data_loader import load_dataset
from utils.helpers import load_css
from utils.model import train_price_model
from views.about import render_about
from views.analytics import render_analytics
from views.dashboard import render_dashboard
from views.dataset import render_dataset_explorer
from views.performance import render_performance
from views.predictor import render_predictor

APP_DIR = Path(__file__).resolve().parent
CSS_PATH = APP_DIR / "assets" / "style.css"

NAV_ITEMS = [
    ("Dashboard", "Dashboard"),
    ("Price Predictor", "Price Predictor"),
    ("Data Analytics", "Data Analytics"),
    ("Model Performance", "Model Performance"),
    ("Dataset Explorer", "Dataset Explorer"),
    ("About Project", "About Project"),
]


def main() -> None:
    st.set_page_config(
        page_title="Laptop Price Intelligence",
        page_icon="💻",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_css(CSS_PATH)

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="2" y="3" width="20" height="14" rx="2"/>
                        <line x1="2" y1="20" x2="22" y2="20"/>
                    </svg>
                </div>
                <div>
                    <div class="sidebar-brand-title">Laptop Price<br>Intelligence</div>
                    <div class="sidebar-brand-sub">ML Analytics Suite</div>
                </div>
            </div>
            <div class="sidebar-section-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        for page_key, label in NAV_ITEMS:
            is_active = st.session_state["active_page"] == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

        st.markdown(
            """
            <div class="sidebar-footer">
                <div>Developed by <strong>Avishkar Kedar</strong></div>
                <a href="https://github.com/avishkarkedar11/CIE2-Activity1-AD3376" target="_blank">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                        <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z"/>
                    </svg>
                    GitHub Repository
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Load Dataset & Train Model
    try:
        df = load_dataset()
        model_bundle = train_price_model(df)
    except Exception as exc:
        st.error(f"Failed to initialize application data or model: {exc}")
        st.stop()

    # Route Active Page
    active_page = st.session_state["active_page"]
    if active_page == "Dashboard":
        render_dashboard(df, model_bundle)
    elif active_page == "Price Predictor":
        render_predictor(df, model_bundle)
    elif active_page == "Data Analytics":
        render_analytics(df)
    elif active_page == "Model Performance":
        render_performance(df, model_bundle)
    elif active_page == "Dataset Explorer":
        render_dataset_explorer(df)
    elif active_page == "About Project":
        render_about()


if __name__ == "__main__":
    main()
