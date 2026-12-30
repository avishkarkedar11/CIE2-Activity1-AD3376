"""Interactive Dataset Explorer page."""

import pandas as pd
import streamlit as st

from utils.data_loader import get_dataset_summary, get_feature_options
from utils.helpers import render_kpi_card, render_page_header

ICON_ROWS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>'
ICON_COLS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/><line x1="15" y1="3" x2="15" y2="21"/></svg>'
ICON_CHECK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
ICON_COPY = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'


def render_dataset_explorer(df: pd.DataFrame) -> None:
    """Render the Dataset Explorer page."""
    render_page_header(
        title="Dataset Explorer",
        subtitle="Inspect, search, sort, and export the underlying laptop specifications and pricing dataset.",
        badge="Data Inspection",
    )

    summary = get_dataset_summary(df)
    options = get_feature_options(df)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Total Records",
            value=f"{summary['total_records']:,}",
            description="Rows in laptop_price_dataset.csv",
            icon_svg=ICON_ROWS,
            icon_class="kpi-icon-blue",
        )
    with k2:
        render_kpi_card(
            label="Total Columns",
            value=f"{summary['total_columns']}",
            description="6 input features + 1 target",
            icon_svg=ICON_COLS,
            icon_class="kpi-icon-violet",
        )
    with k3:
        render_kpi_card(
            label="Missing Values",
            value=f"{summary['missing_values']}",
            description="Zero null entries across all columns",
            icon_svg=ICON_CHECK,
            icon_class="kpi-icon-emerald",
        )
    with k4:
        render_kpi_card(
            label="Duplicate Records",
            value=f"{summary['duplicate_records']}",
            description="Exact duplicate rows detected",
            icon_svg=ICON_COPY,
            icon_class="kpi-icon-teal",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Search, Filter, Column Selection & Sort Controls
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.0, 0.8], gap="medium")
    with c1:
        search_query = st.text_input(
            "Search Dataset",
            placeholder="Search brand, RAM, SSD, price...",
            key="ds_search",
        )
    with c2:
        selected_brands = st.multiselect(
            "Filter by Brand",
            options=options["brands"],
            default=options["brands"],
            key="ds_brand_filter",
        )
    with c3:
        sort_column = st.selectbox(
            "Sort By",
            options=df.columns.tolist(),
            index=df.columns.tolist().index("Price_INR"),
            key="ds_sort_col",
        )
    with c4:
        sort_order = st.selectbox(
            "Order",
            options=["Descending", "Ascending"],
            key="ds_sort_order",
        )

    selected_columns = st.multiselect(
        "Visible Columns",
        options=df.columns.tolist(),
        default=df.columns.tolist(),
        key="ds_cols",
    )

    view_df = df[df["Brand"].isin(selected_brands)].copy()
    if search_query.strip():
        q = search_query.strip().lower()
        mask = view_df.astype(str).apply(
            lambda col: col.str.lower().str.contains(q, na=False)
        ).any(axis=1)
        view_df = view_df[mask]

    view_df = view_df.sort_values(
        by=sort_column, ascending=(sort_order == "Ascending")
    )

    if not selected_columns:
        st.warning("Select at least one column to display the dataset table.")
    elif view_df.empty:
        st.warning("No matching records found for your current search/filter.")
    else:
        st.caption(f"Showing **{len(view_df)}** of **{len(df)}** records")
        st.dataframe(view_df[selected_columns], width="stretch", height=380)

    # Download Buttons
    d1, d2, _ = st.columns([1.1, 1.1, 1.8], gap="medium")
    with d1:
        st.download_button(
            label="Download Full Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="laptop_price_dataset.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        export_filtered = view_df[selected_columns] if selected_columns else view_df
        st.download_button(
            label="Download Filtered Data (CSV)",
            data=export_filtered.to_csv(index=False).encode("utf-8"),
            file_name="laptop_price_filtered.csv",
            mime="text/csv",
            disabled=export_filtered.empty,
            width="stretch",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Schema, Min/Max & Statistical Summary
    s1, s2 = st.columns(2, gap="medium")
    with s1:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Column Schema & Value Bounds</div>
                <div class="section-caption">Data types, non-null counts, and min/max values</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        schema_rows = []
        for col in df.columns:
            is_num = pd.api.types.is_numeric_dtype(df[col])
            schema_rows.append(
                {
                    "Column": col,
                    "Data Type": str(df[col].dtype),
                    "Non-Null": int(df[col].notnull().sum()),
                    "Unique": int(df[col].nunique()),
                    "Min": f"{df[col].min()}" if is_num else "-",
                    "Max": f"{df[col].max()}" if is_num else "-",
                }
            )
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    with s2:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Statistical Summary</div>
                <div class="section-caption">Summary statistics for numerical features</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stats = df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
        stats.columns = ["Count", "Mean", "Std Dev", "Min", "Median", "Max"]
        st.dataframe(stats, width="stretch")
