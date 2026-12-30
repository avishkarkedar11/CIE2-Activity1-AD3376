"""Formatting, SVG/CSS loading, and shared UI helper components."""

from pathlib import Path

import pandas as pd
import streamlit as st


def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a numeric amount using Indian numbering commas (e.g., ₹70,490.62)."""
    is_negative = amount < 0
    amount = abs(float(amount))

    if decimals > 0:
        formatted = f"{amount:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
    else:
        int_part = f"{round(amount)}"
        dec_part = ""

    if len(int_part) > 3:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        grouped_int = ",".join(groups) + "," + last_three
    else:
        grouped_int = int_part

    sign = "-" if is_negative else ""
    if decimals > 0:
        return f"{sign}₹{grouped_int}.{dec_part}"
    return f"{sign}₹{grouped_int}"


def classify_price_tier(price: float, df: pd.DataFrame) -> tuple[str, str]:
    """Classify a price into Budget, Mid-Range, or Premium based on dataset percentiles."""
    p33 = float(df["Price_INR"].quantile(0.33))
    p67 = float(df["Price_INR"].quantile(0.67))

    if price <= p33:
        return "Budget Segment", "tier-budget"
    if price <= p67:
        return "Mid-Range Segment", "tier-mid"
    return "Premium Segment", "tier-premium"


def load_css(css_path: Path) -> None:
    """Inject scoped custom CSS into the Streamlit application."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def load_svg(svg_path: Path) -> str:
    """Read a local SVG file as a string."""
    if svg_path.exists():
        return svg_path.read_text(encoding="utf-8")
    return ""


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a consistent SaaS-style page header card."""
    badge_html = f'<div class="badge-pill">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="page-header-card">
            {badge_html}
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    description: str,
    icon_svg: str,
    icon_class: str = "kpi-icon-blue",
) -> None:
    """Render a styled KPI metric card with an inline SVG icon."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <div class="kpi-icon {icon_class}">{icon_svg}</div>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
