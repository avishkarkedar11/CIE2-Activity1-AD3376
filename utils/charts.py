"""Reusable interactive Plotly visualizations for Laptop Price Intelligence."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PRIMARY = "#2563EB"
SECONDARY = "#7C3AED"
SUCCESS = "#10B981"
TEAL = "#0D9488"
NAVY = "#0F172A"
SLATE = "#64748B"

BRAND_PALETTE = [
    "#2563EB",
    "#7C3AED",
    "#10B981",
    "#0D9488",
    "#F59E0B",
    "#EC4899",
]


def _apply_clean_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
) -> go.Figure:
    """Apply consistent SaaS dashboard styling to any Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=NAVY, family="Inter, sans-serif"),
            x=0.0,
            xanchor="left",
            y=0.96,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=NAVY, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            linecolor="#E2E8F0",
            tickfont=dict(color=SLATE, size=11),
            title_font=dict(color=SLATE, size=12),
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            linecolor="#E2E8F0",
            tickfont=dict(color=SLATE, size=11),
            title_font=dict(color=SLATE, size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=SLATE),
        ),
        hoverlabel=dict(
            bgcolor=NAVY,
            font_color="#FFFFFF",
            font_size=12,
            bordercolor=NAVY,
        ),
    )
    return fig


def chart_avg_price_by_brand(df: pd.DataFrame) -> go.Figure:
    """Bar chart of average laptop price by brand."""
    brand_avg = (
        df.groupby("Brand", as_index=False)["Price_INR"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=True)
    )
    fig = px.bar(
        brand_avg,
        x="mean",
        y="Brand",
        orientation="h",
        text=brand_avg["mean"].apply(lambda v: f"₹{v:,.0f}"),
        color="mean",
        color_continuous_scale=["#93C5FD", PRIMARY, SECONDARY],
        custom_data=["count"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Avg Price: ₹%{x:,.0f}<br>Models: %{customdata[0]}<extra></extra>",
        cliponaxis=False,
    )
    fig.update_coloraxes(showscale=False)
    return _apply_clean_layout(
        fig,
        title="Average Laptop Price by Brand",
        xaxis_title="Average Price (INR)",
        yaxis_title="",
    )


def chart_price_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of laptop price distribution."""
    fig = px.histogram(
        df,
        x="Price_INR",
        nbins=18,
        color_discrete_sequence=[PRIMARY],
        opacity=0.88,
    )
    avg_val = df["Price_INR"].mean()
    fig.add_vline(
        x=avg_val,
        line_dash="dash",
        line_color=SECONDARY,
        line_width=2,
        annotation_text=f"Mean: ₹{avg_val:,.0f}",
        annotation_position="top right",
        annotation_font=dict(color=SECONDARY, size=11),
    )
    fig.update_traces(
        hovertemplate="Price Range: ₹%{x:,.0f}<br>Count: %{y}<extra></extra>"
    )
    return _apply_clean_layout(
        fig,
        title="Laptop Price Distribution",
        xaxis_title="Price (INR)",
        yaxis_title="Number of Laptops",
    )


def chart_ram_vs_price(df: pd.DataFrame) -> go.Figure:
    """Scatter / box comparison of RAM vs Laptop Price."""
    work_df = df.copy()
    work_df["RAM Label"] = work_df["RAM_GB"].astype(str) + " GB"
    order = [f"{r} GB" for r in sorted(work_df["RAM_GB"].unique())]

    fig = px.box(
        work_df,
        x="RAM Label",
        y="Price_INR",
        color="RAM Label",
        points="all",
        category_orders={"RAM Label": order},
        color_discrete_sequence=BRAND_PALETTE,
    )
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(
        fig,
        title="RAM Capacity vs Laptop Price",
        xaxis_title="RAM Capacity",
        yaxis_title="Price (INR)",
    )


def chart_ssd_vs_price(df: pd.DataFrame) -> go.Figure:
    """Bar + point summary of SSD Capacity vs Laptop Price."""
    ssd_summary = (
        df.groupby("SSD_GB", as_index=False)["Price_INR"]
        .agg(Avg_Price="mean", Min_Price="min", Max_Price="max", Count="count")
        .sort_values("SSD_GB")
    )
    ssd_summary["SSD Label"] = ssd_summary["SSD_GB"].astype(str) + " GB"

    fig = px.bar(
        ssd_summary,
        x="SSD Label",
        y="Avg_Price",
        text=ssd_summary["Avg_Price"].apply(lambda v: f"₹{v:,.0f}"),
        color_discrete_sequence=[TEAL],
        custom_data=["Count", "Min_Price", "Max_Price"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>SSD: %{x}</b><br>"
            "Avg Price: ₹%{y:,.0f}<br>"
            "Range: ₹%{customdata[1]:,.0f} – ₹%{customdata[2]:,.0f}<br>"
            "Count: %{customdata[0]}<extra></extra>"
        ),
        cliponaxis=False,
    )
    return _apply_clean_layout(
        fig,
        title="SSD Storage Capacity vs Average Price",
        xaxis_title="SSD Storage",
        yaxis_title="Average Price (INR)",
    )


def chart_graphics_vs_price(df: pd.DataFrame) -> go.Figure:
    """Graphics memory vs Price chart."""
    gpu_summary = (
        df.groupby("Graphics_GB", as_index=False)["Price_INR"]
        .agg(Avg_Price="mean", Count="count")
        .sort_values("Graphics_GB")
    )
    gpu_summary["GPU Label"] = gpu_summary["Graphics_GB"].apply(
        lambda g: "Integrated (0 GB)" if g == 0 else f"{g} GB Dedicated"
    )

    fig = px.bar(
        gpu_summary,
        x="GPU Label",
        y="Avg_Price",
        text=gpu_summary["Avg_Price"].apply(lambda v: f"₹{v:,.0f}"),
        color_discrete_sequence=[SECONDARY],
        custom_data=["Count"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg Price: ₹%{y:,.0f}<br>Laptops: %{customdata[0]}<extra></extra>",
        cliponaxis=False,
    )
    return _apply_clean_layout(
        fig,
        title="Graphics Memory vs Average Price",
        xaxis_title="Graphics Memory",
        yaxis_title="Average Price (INR)",
    )


def chart_processor_gen_vs_price(df: pd.DataFrame) -> go.Figure:
    """Line + marker chart of Processor Generation vs Average Price."""
    gen_summary = (
        df.groupby("Processor_Gen", as_index=False)["Price_INR"]
        .agg(Avg_Price="mean", Count="count")
        .sort_values("Processor_Gen")
    )
    gen_summary["Gen Label"] = gen_summary["Processor_Gen"].astype(str) + "th Gen"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=gen_summary["Gen Label"],
            y=gen_summary["Avg_Price"],
            mode="lines+markers+text",
            text=gen_summary["Avg_Price"].apply(lambda v: f"₹{v:,.0f}"),
            textposition="top center",
            line=dict(color=PRIMARY, width=3),
            marker=dict(size=10, color=SUCCESS, line=dict(color="#FFFFFF", width=2)),
            customdata=gen_summary["Count"],
            hovertemplate="<b>%{x}</b><br>Avg Price: ₹%{y:,.0f}<br>Models: %{customdata}<extra></extra>",
        )
    )
    return _apply_clean_layout(
        fig,
        title="Processor Generation vs Average Price",
        xaxis_title="Processor Generation",
        yaxis_title="Average Price (INR)",
    )


def chart_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap for numerical features and Price_INR."""
    num_cols = [
        "RAM_GB",
        "SSD_GB",
        "Processor_Gen",
        "Processor_Speed_GHz",
        "Graphics_GB",
        "Price_INR",
    ]
    corr = df[num_cols].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale=["#EFF6FF", "#60A5FA", PRIMARY, NAVY],
        aspect="auto",
        zmin=-0.2,
        zmax=1.0,
    )
    fig.update_traces(
        hovertemplate="%{x} vs %{y}<br>Correlation: %{z:.2f}<extra></extra>"
    )
    return _apply_clean_layout(
        fig,
        title="Feature Correlation Heatmap",
        height=390,
    )


def chart_speed_vs_price(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of Processor Speed (GHz) vs Price colored by Brand."""
    fig = px.scatter(
        df,
        x="Processor_Speed_GHz",
        y="Price_INR",
        color="Brand",
        size="RAM_GB",
        color_discrete_sequence=BRAND_PALETTE,
        hover_data=["SSD_GB", "Processor_Gen", "Graphics_GB"],
    )
    return _apply_clean_layout(
        fig,
        title="Processor Speed (GHz) vs Price (Sized by RAM)",
        xaxis_title="Processor Speed (GHz)",
        yaxis_title="Price (INR)",
    )


def chart_brand_market_share(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing brand representation in the dataset."""
    counts = df["Brand"].value_counts().reset_index()
    counts.columns = ["Brand", "Count"]
    fig = px.pie(
        counts,
        names="Brand",
        values="Count",
        hole=0.55,
        color_discrete_sequence=BRAND_PALETTE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    )
    return _apply_clean_layout(
        fig,
        title="Brand Representation in Dataset",
        height=360,
    )


def chart_price_boxplot_by_brand(df: pd.DataFrame) -> go.Figure:
    """Box plot of Price_INR across Brands."""
    fig = px.box(
        df,
        x="Brand",
        y="Price_INR",
        color="Brand",
        color_discrete_sequence=BRAND_PALETTE,
        points="outliers",
    )
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(
        fig,
        title="Price Spread by Brand (Box Plot)",
        xaxis_title="Brand",
        yaxis_title="Price (INR)",
    )


def chart_actual_vs_predicted(y_test: pd.Series, y_pred: np.ndarray) -> go.Figure:
    """Actual vs Predicted scatter plot with ideal y=x reference line."""
    min_val = float(min(y_test.min(), y_pred.min())) * 0.95
    max_val = float(max(y_test.max(), y_pred.max())) * 1.05

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Prediction (y = x)",
            line=dict(color=SUCCESS, width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=y_test.values,
            y=y_pred,
            mode="markers",
            name="Test Samples",
            marker=dict(
                size=9,
                color=PRIMARY,
                opacity=0.85,
                line=dict(color="#FFFFFF", width=1.2),
            ),
            hovertemplate="Actual: ₹%{x:,.0f}<br>Predicted: ₹%{y:,.2f}<extra></extra>",
        )
    )
    return _apply_clean_layout(
        fig,
        title="Actual vs Predicted Laptop Prices",
        xaxis_title="Actual Price (INR)",
        yaxis_title="Predicted Price (INR)",
        height=390,
    )


def chart_residual_distribution(residuals: np.ndarray) -> go.Figure:
    """Histogram of prediction residuals."""
    fig = px.histogram(
        x=residuals,
        nbins=14,
        color_discrete_sequence=[SECONDARY],
        opacity=0.88,
    )
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=NAVY,
        line_width=1.8,
        annotation_text="Zero Error",
        annotation_position="top right",
    )
    fig.update_traces(
        hovertemplate="Residual Bin: ₹%{x:,.0f}<br>Count: %{y}<extra></extra>"
    )
    return _apply_clean_layout(
        fig,
        title="Residual Distribution (Actual − Predicted)",
        xaxis_title="Residual Error (INR)",
        yaxis_title="Frequency",
        height=360,
    )


def chart_residuals_vs_predicted(
    y_pred: np.ndarray, residuals: np.ndarray
) -> go.Figure:
    """Residuals vs Predicted values scatter plot."""
    fig = go.Figure()
    fig.add_hline(y=0, line_dash="dash", line_color=SUCCESS, line_width=2)
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            marker=dict(
                size=9,
                color=TEAL,
                opacity=0.85,
                line=dict(color="#FFFFFF", width=1.2),
            ),
            hovertemplate="Predicted: ₹%{x:,.2f}<br>Residual: ₹%{y:,.2f}<extra></extra>",
        )
    )
    return _apply_clean_layout(
        fig,
        title="Residuals vs Predicted Values",
        xaxis_title="Predicted Price (INR)",
        yaxis_title="Residual (INR)",
        height=360,
    )


def chart_coefficients(coef_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of Multiple Linear Regression coefficients."""
    plot_df = coef_df.sort_values("Coefficient", ascending=True)
    colors = [SUCCESS if v >= 0 else "#EF4444" for v in plot_df["Coefficient"]]

    fig = go.Figure(
        go.Bar(
            x=plot_df["Coefficient"],
            y=plot_df["Feature"],
            orientation="h",
            marker_color=colors,
            text=plot_df["Coefficient"].apply(lambda v: f"{v:+,.1f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Coefficient: %{x:+,.2f} INR<extra></extra>",
            cliponaxis=False,
        )
    )
    return _apply_clean_layout(
        fig,
        title="Linear Regression Feature Coefficients (Impact on Price)",
        xaxis_title="Coefficient Value (INR per unit)",
        yaxis_title="",
        height=400,
    )


def chart_single_vs_multi(single_vs_multi_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing R² score of single-feature vs multiple-feature regression."""
    plot_df = single_vs_multi_df.sort_values("R2 Score", ascending=True)
    colors = [
        PRIMARY if "Multiple Linear Regression" in m else "#94A3B8"
        for m in plot_df["Model"]
    ]
    fig = go.Figure(
        go.Bar(
            x=plot_df["R2 Score"],
            y=plot_df["Model"],
            orientation="h",
            marker_color=colors,
            text=plot_df["R2 Score"].apply(lambda v: f"{v:.4f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>R² Score: %{x:.4f}<extra></extra>",
            cliponaxis=False,
        )
    )
    return _apply_clean_layout(
        fig,
        title="Single-Feature vs Multiple-Feature Regression (R² Comparison)",
        xaxis_title="R² Score (Same 80/20 Split)",
        yaxis_title="",
        height=370,
    )
