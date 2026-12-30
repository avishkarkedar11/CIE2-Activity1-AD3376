"""Dashboard Overview page for Laptop Price Intelligence."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from utils.charts import (
    chart_avg_price_by_brand,
    chart_graphics_vs_price,
    chart_price_distribution,
    chart_processor_gen_vs_price,
    chart_ram_vs_price,
    chart_ssd_vs_price,
)
from utils.data_loader import get_dataset_summary
from utils.helpers import format_inr, load_svg, render_kpi_card

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

ICON_LAPTOP = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="3" width="20" height="14" rx="2"/><line x1="2" y1="20" x2="22" y2="20"/></svg>'
ICON_RUPEE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h12"/><path d="M6 8h12"/><path d="m6 13 8.5 8"/><path d="M6 13h3a4 4 0 0 0 0-8"/></svg>'
ICON_BRANDS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>'
ICON_SCORE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'


def _compute_key_insights(df: pd.DataFrame) -> list[str]:
    """Dynamically compute meaningful market and pricing insights from the dataset."""
    brand_means = df.groupby("Brand")["Price_INR"].mean().sort_values(ascending=False)
    top_brand = brand_means.index[0]
    top_brand_avg = format_inr(brand_means.iloc[0], 0)
    low_brand = brand_means.index[-1]
    low_brand_avg = format_inr(brand_means.iloc[-1], 0)

    ram_means = df.groupby("RAM_GB")["Price_INR"].mean()
    ram_8 = ram_means.get(8)
    ram_16 = ram_means.get(16)
    ram_diff_text = ""
    if ram_8 is not None and ram_16 is not None:
        diff = format_inr(ram_16 - ram_8, 0)
        ram_diff_text = f"Upgrading RAM from <strong>8 GB to 16 GB</strong> increases the average price by <strong>{diff}</strong>."

    num_cols = ["RAM_GB", "SSD_GB", "Processor_Gen", "Processor_Speed_GHz", "Graphics_GB"]
    corrs = df[num_cols].corrwith(df["Price_INR"]).sort_values(ascending=False)
    strongest_feat = corrs.index[0]
    strongest_corr = corrs.iloc[0]

    ssd_means = df.groupby("SSD_GB")["Price_INR"].mean()
    ssd_min_label = f"{ssd_means.index.min()} GB"
    ssd_max_label = f"{ssd_means.index.max()} GB"
    ssd_jump = format_inr(ssd_means.loc[ssd_means.index.max()] - ssd_means.loc[ssd_means.index.min()], 0)

    insights = [
        f"<strong>Brand Positioning:</strong> <strong>{top_brand}</strong> leads the dataset with the highest average price at <strong>{top_brand_avg}</strong>, while <strong>{low_brand}</strong> averages <strong>{low_brand_avg}</strong>.",
        f"<strong>Strongest Price Driver:</strong> <strong>{strongest_feat}</strong> has the strongest linear correlation with laptop price (<strong>r = {strongest_corr:.2f}</strong>).",
    ]
    if ram_diff_text:
        insights.append(f"<strong>Memory Premium:</strong> {ram_diff_text}")
    insights.append(
        f"<strong>Storage Scaling:</strong> Moving from <strong>{ssd_min_label}</strong> to <strong>{ssd_max_label}</strong> SSD storage corresponds to an average price increase of <strong>{ssd_jump}</strong>."
    )
    return insights


def render_dashboard(df: pd.DataFrame, model_bundle: dict[str, Any]) -> None:
    """Render the main overview dashboard page."""
    summary = get_dataset_summary(df)
    r2_score_val = model_bundle["metrics"]["r2"]
    laptop_svg = load_svg(ASSETS_DIR / "laptop.svg")

    # Hero Header Card with SVG illustration and CTA button
    with st.container():
        hero_left, hero_right = st.columns([1.65, 1.0], gap="large")
        with hero_left:
            st.markdown(
                """
                <div class="badge-pill">ML Analytics &bull; Multiple Linear Regression</div>
                <h1 class="page-title" style="font-size: 1.95rem; margin-bottom: 0.45rem;">Laptop Price Intelligence</h1>
                <p class="page-subtitle" style="font-size: 0.98rem; margin-bottom: 1.1rem;">
                    Explore laptop specifications, understand pricing trends and predict laptop prices using machine learning.
                </p>
                """,
                unsafe_allow_html=True,
            )
            btn_col1, btn_col2, _ = st.columns([1.15, 1.05, 1.2])
            with btn_col1:
                if st.button(
                    "Predict Laptop Price",
                    type="primary",
                    width="stretch",
                    key="hero_predict_btn",
                ):
                    st.session_state["active_page"] = "Price Predictor"
                    st.rerun()
            with btn_col2:
                if st.button(
                    "Explore Analytics",
                    type="secondary",
                    width="stretch",
                    key="hero_analytics_btn",
                ):
                    st.session_state["active_page"] = "Data Analytics"
                    st.rerun()

        with hero_right:
            if laptop_svg:
                st.markdown(
                    f'<div style="max-width: 310px; margin: 0 auto;">{laptop_svg}</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Four Dynamic KPI Cards
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Total Laptops",
            value=f"{summary['total_records']:,}",
            description=f"Complete records across {summary['total_columns']} features",
            icon_svg=ICON_LAPTOP,
            icon_class="kpi-icon-blue",
        )
    with k2:
        render_kpi_card(
            label="Average Laptop Price",
            value=format_inr(summary["avg_price"], 0),
            description=f"Median: {format_inr(summary['median_price'], 0)}",
            icon_svg=ICON_RUPEE,
            icon_class="kpi-icon-emerald",
        )
    with k3:
        render_kpi_card(
            label="Total Brands",
            value=f"{summary['total_brands']}",
            description=", ".join(sorted(df["Brand"].unique())),
            icon_svg=ICON_BRANDS,
            icon_class="kpi-icon-violet",
        )
    with k4:
        render_kpi_card(
            label="Model R² Score",
            value=f"{r2_score_val:.4f}",
            description=f"Explains {r2_score_val * 100:.1f}% of price variance",
            icon_svg=ICON_SCORE,
            icon_class="kpi-icon-teal",
        )

    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)

    # Row 1 Charts
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.plotly_chart(
            chart_avg_price_by_brand(df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r1c2:
        st.plotly_chart(
            chart_price_distribution(df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 2 Charts
    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.plotly_chart(
            chart_ram_vs_price(df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r2c2:
        st.plotly_chart(
            chart_ssd_vs_price(df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 3 Charts
    r3c1, r3c2 = st.columns(2, gap="medium")
    with r3c1:
        st.plotly_chart(
            chart_graphics_vs_price(df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r3c2:
        st.plotly_chart(
            chart_processor_gen_vs_price(df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Key Insights Section
    st.markdown(
        """
        <div class="surface-card">
            <div class="section-heading">Key Dataset Insights</div>
            <div class="section-caption">Automatically computed observations from the training dataset</div>
        """,
        unsafe_allow_html=True,
    )
    insights = _compute_key_insights(df)
    ins_col1, ins_col2 = st.columns(2, gap="medium")
    for idx, text in enumerate(insights):
        target_col = ins_col1 if idx % 2 == 0 else ins_col2
        with target_col:
            st.markdown(f'<div class="insight-item">{text}</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
