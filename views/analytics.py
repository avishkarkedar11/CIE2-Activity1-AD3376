"""Interactive Data Analytics workspace."""

import pandas as pd
import streamlit as st

from utils.charts import (
    chart_avg_price_by_brand,
    chart_brand_market_share,
    chart_correlation_heatmap,
    chart_graphics_vs_price,
    chart_price_boxplot_by_brand,
    chart_price_distribution,
    chart_ram_vs_price,
    chart_speed_vs_price,
    chart_ssd_vs_price,
)
from utils.data_loader import get_feature_options
from utils.helpers import format_inr, render_kpi_card, render_page_header

ICON_FILTER = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>'
ICON_AVG = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>'
ICON_MEDIAN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>'
ICON_RANGE = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="17 11 12 6 7 11"/><polyline points="17 18 12 13 7 18"/></svg>'


def _init_filter_state(options: dict) -> None:
    defaults = {
        "an_brands": options["brands"],
        "an_price_range": (options["price_min"], options["price_max"]),
        "an_ram": options["ram_options"],
        "an_ssd": options["ssd_options"],
        "an_gen": options["processor_gens"],
        "an_gpu": options["graphics_options"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_filters(options: dict) -> None:
    st.session_state["an_brands"] = options["brands"]
    st.session_state["an_price_range"] = (options["price_min"], options["price_max"])
    st.session_state["an_ram"] = options["ram_options"]
    st.session_state["an_ssd"] = options["ssd_options"]
    st.session_state["an_gen"] = options["processor_gens"]
    st.session_state["an_gpu"] = options["graphics_options"]


def render_analytics(df: pd.DataFrame) -> None:
    """Render the interactive Data Analytics page."""
    render_page_header(
        title="Data Analytics Workspace",
        subtitle="Filter specifications dynamically to inspect correlations, brand distributions, and hardware pricing patterns.",
        badge="Interactive EDA",
    )

    options = get_feature_options(df)
    _init_filter_state(options)

    with st.expander("Filter Dataset", expanded=True):
        f1, f2, f3 = st.columns(3, gap="medium")
        with f1:
            selected_brands = st.multiselect(
                "Brand", options=options["brands"], key="an_brands"
            )
            selected_ram = st.multiselect(
                "RAM (GB)", options=options["ram_options"], key="an_ram"
            )
        with f2:
            selected_ssd = st.multiselect(
                "SSD (GB)", options=options["ssd_options"], key="an_ssd"
            )
            selected_gen = st.multiselect(
                "Processor Generation",
                options=options["processor_gens"],
                key="an_gen",
            )
        with f3:
            selected_gpu = st.multiselect(
                "Graphics Memory (GB)",
                options=options["graphics_options"],
                key="an_gpu",
            )
            price_range = st.slider(
                "Price Range (INR)",
                min_value=options["price_min"],
                max_value=options["price_max"],
                key="an_price_range",
            )

        _, reset_col = st.columns([4.5, 1.0])
        with reset_col:
            st.button(
                "Reset Filters",
                type="secondary",
                width="stretch",
                key="an_reset_btn",
                on_click=_reset_filters,
                args=(options,),
            )

    filtered_df = df[
        (df["Brand"].isin(selected_brands))
        & (df["RAM_GB"].isin(selected_ram))
        & (df["SSD_GB"].isin(selected_ssd))
        & (df["Processor_Gen"].isin(selected_gen))
        & (df["Graphics_GB"].isin(selected_gpu))
        & (df["Price_INR"] >= price_range[0])
        & (df["Price_INR"] <= price_range[1])
    ]

    if filtered_df.empty:
        st.warning(
            "No laptops match the selected filter combination. Click **Reset Filters** above or broaden your selection."
        )
        return

    # Dynamic Summary KPIs
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Matching Laptops",
            value=f"{len(filtered_df)}",
            description=f"{(len(filtered_df) / len(df)) * 100:.1f}% of total dataset",
            icon_svg=ICON_FILTER,
            icon_class="kpi-icon-blue",
        )
    with k2:
        render_kpi_card(
            label="Average Price",
            value=format_inr(filtered_df["Price_INR"].mean(), 0),
            description="Mean of filtered selection",
            icon_svg=ICON_AVG,
            icon_class="kpi-icon-emerald",
        )
    with k3:
        render_kpi_card(
            label="Median Price",
            value=format_inr(filtered_df["Price_INR"].median(), 0),
            description="50th percentile price",
            icon_svg=ICON_MEDIAN,
            icon_class="kpi-icon-violet",
        )
    with k4:
        render_kpi_card(
            label="Price Span",
            value=format_inr(filtered_df["Price_INR"].max() - filtered_df["Price_INR"].min(), 0),
            description=f"{format_inr(filtered_df['Price_INR'].min(), 0)} – {format_inr(filtered_df['Price_INR'].max(), 0)}",
            icon_svg=ICON_RANGE,
            icon_class="kpi-icon-teal",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Row 1: Correlation Heatmap & Brand Market Share
    c1, c2 = st.columns([1.15, 1.0], gap="medium")
    with c1:
        st.plotly_chart(
            chart_correlation_heatmap(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c2:
        st.plotly_chart(
            chart_brand_market_share(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 2: Brand-wise Price Comparison & Price Box Plots
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(
            chart_avg_price_by_brand(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c4:
        st.plotly_chart(
            chart_price_boxplot_by_brand(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 3: Price Distribution & Processor Speed vs Price
    c5, c6 = st.columns(2, gap="medium")
    with c5:
        st.plotly_chart(
            chart_price_distribution(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c6:
        st.plotly_chart(
            chart_speed_vs_price(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 4: RAM vs Price & SSD vs Price
    c7, c8 = st.columns(2, gap="medium")
    with c7:
        st.plotly_chart(
            chart_ram_vs_price(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c8:
        st.plotly_chart(
            chart_ssd_vs_price(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    # Row 5: Graphics Memory vs Price & Dynamic Statistical Summary
    c9, c10 = st.columns([1.0, 1.15], gap="medium")
    with c9:
        st.plotly_chart(
            chart_graphics_vs_price(filtered_df),
            width="stretch",
            config={"displayModeBar": False},
        )
    with c10:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Dynamic Statistical Summary</div>
                <div class="section-caption">Descriptive statistics for the currently filtered dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stats_df = filtered_df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
        stats_df.columns = ["Count", "Mean", "Std Dev", "Min", "Median", "Max"]
        st.dataframe(stats_df, width="stretch")
