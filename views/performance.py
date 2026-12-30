"""Model Performance and Regression Evaluation Dashboard."""

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from utils.charts import (
    chart_actual_vs_predicted,
    chart_coefficients,
    chart_residual_distribution,
    chart_residuals_vs_predicted,
    chart_single_vs_multi,
)
from utils.helpers import format_inr, render_kpi_card, render_page_header

ICON_MAE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
ICON_MSE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/></svg>'
ICON_RMSE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
ICON_R2 = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/></svg>'


def render_performance(df: pd.DataFrame, model_bundle: dict[str, Any]) -> None:
    """Render the Machine Learning Model Performance & Diagnostics page."""
    render_page_header(
        title="Model Performance & Diagnostics",
        subtitle="Dynamic evaluation of the Multiple Linear Regression pipeline on the 20% held-out test set (random_state=42).",
        badge="Scikit-Learn Pipeline",
    )

    metrics = model_bundle["metrics"]
    y_test = model_bundle["y_test"]
    y_pred = model_bundle["y_pred"]
    residuals = model_bundle["residuals"]
    X_train = model_bundle["X_train"]
    X_test = model_bundle["X_test"]

    # Four Dynamic Metric Cards
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_kpi_card(
            label="Mean Absolute Error (MAE)",
            value=format_inr(metrics["mae"], 2),
            description="Average absolute difference between actual & predicted price",
            icon_svg=ICON_MAE,
            icon_class="kpi-icon-blue",
        )
    with m2:
        render_kpi_card(
            label="Mean Squared Error (MSE)",
            value=f"{metrics['mse']:,.2f}",
            description="Average of squared prediction errors (penalizes large misses)",
            icon_svg=ICON_MSE,
            icon_class="kpi-icon-violet",
        )
    with m3:
        render_kpi_card(
            label="Root Mean Squared Error",
            value=format_inr(metrics["rmse"], 2),
            description="Typical error magnitude in INR, sensitive to outliers",
            icon_svg=ICON_RMSE,
            icon_class="kpi-icon-teal",
        )
    with m4:
        render_kpi_card(
            label="R² Score",
            value=f"{metrics['r2']:.4f}",
            description=f"{metrics['r2'] * 100:.2f}% of price variance explained by features",
            icon_svg=ICON_R2,
            icon_class="kpi-icon-emerald",
        )

    # Plain-language Metric Guide
    with st.expander("Understanding These Evaluation Metrics (Plain-Language Guide)", expanded=False):
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            st.markdown(
                """
                - **Mean Absolute Error (MAE):** On average, the model's predicted laptop price differs from the real price by this amount in INR. Lower is better.
                - **Mean Squared Error (MSE):** Squares each error before averaging, which magnifies larger prediction mistakes. Used heavily during optimization.
                """
            )
        with g2:
            st.markdown(
                """
                - **Root Mean Squared Error (RMSE):** The square root of MSE, bringing the error back into INR units. Because large errors are squared first, RMSE is slightly higher than MAE when outliers exist.
                - **R² Score (Coefficient of Determination):** Measures how much of the variation in laptop prices is explained by the model's input specifications (1.00 = perfect fit, 0.00 = no better than predicting the average price). *Note: R² is a regression goodness-of-fit metric, not classification accuracy.*
                """
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Train/Test Breakdown Banner
    st.markdown(
        f"""
        <div class="surface-card">
            <div class="section-heading">Train / Test Split Breakdown</div>
            <div class="section-caption" style="margin-bottom: 0;">
                Total Dataset: <strong>{len(df)} laptops</strong> &nbsp;|&nbsp;
                Training Set (80%): <strong>{len(X_train)} laptops</strong> &nbsp;|&nbsp;
                Testing Set (20%): <strong>{len(X_test)} laptops</strong> &nbsp;|&nbsp;
                Random State: <strong>42</strong> &nbsp;|&nbsp;
                Model Intercept: <strong>{format_inr(model_bundle['intercept'], 2)}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1: Actual vs Predicted & Feature Coefficients
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.plotly_chart(
            chart_actual_vs_predicted(y_test, y_pred),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r1c2:
        st.plotly_chart(
            chart_coefficients(model_bundle["coefficients_df"]),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 2: Residual Distribution & Residuals vs Predicted
    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.plotly_chart(
            chart_residual_distribution(residuals),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r2c2:
        st.plotly_chart(
            chart_residuals_vs_predicted(y_pred, residuals),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 3: Single-Feature vs Multiple-Feature Comparison
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    s1, s2 = st.columns([1.1, 1.0], gap="medium")
    with s1:
        st.plotly_chart(
            chart_single_vs_multi(model_bundle["single_vs_multi_df"]),
            width="stretch",
            config={"displayModeBar": False},
        )
    with s2:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Single-Feature vs Multiple-Feature Comparison</div>
                <div class="section-caption">Evaluated on the exact same 80/20 train-test split</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(
            model_bundle["single_vs_multi_df"],
            width="stretch",
            hide_index=True,
        )

    # Row 4: Actual vs Predicted Comparison Table & Error Analysis
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    t1, t2 = st.columns([1.4, 1.0], gap="medium")
    with t1:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Actual vs Predicted Test Set Results</div>
                <div class="section-caption">All 30 held-out test samples with residuals</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        comp_display = model_bundle["comparison_df"].copy()
        st.dataframe(comp_display, width="stretch", height=320)

    with t2:
        abs_errors = np.abs(residuals)
        pct_errors = (abs_errors / y_test.values) * 100.0
        st.markdown(
            f"""
            <div class="surface-card">
                <div class="section-heading">Prediction Error Analysis</div>
                <div class="section-caption">Summary of test-set residual behavior</div>
                <div class="insight-item"><strong>Minimum Absolute Error:</strong> {format_inr(abs_errors.min(), 2)}</div>
                <div class="insight-item"><strong>Median Absolute Error:</strong> {format_inr(np.median(abs_errors), 2)}</div>
                <div class="insight-item"><strong>Maximum Absolute Error:</strong> {format_inr(abs_errors.max(), 2)}</div>
                <div class="insight-item"><strong>Mean Absolute Percentage Error:</strong> {pct_errors.mean():.2f}%</div>
                <div class="insight-item"><strong>Within ±₹5,000:</strong> {int((abs_errors <= 5000).sum())} of {len(abs_errors)} test laptops ({(abs_errors <= 5000).mean() * 100:.1f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
