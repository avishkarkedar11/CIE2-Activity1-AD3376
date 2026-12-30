"""Interactive Laptop Price Predictor page (60/40 layout)."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from utils.data_loader import get_dataset_summary, get_feature_options
from utils.helpers import (
    classify_price_tier,
    format_inr,
    load_svg,
    render_page_header,
)
from utils.model import find_similar_laptops, predict_laptop_price

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# Default configuration matching the original notebook verification example
DEFAULT_CONFIG = {
    "Brand": "HP",
    "RAM_GB": 16,
    "SSD_GB": 512,
    "Processor_Gen": 12,
    "Processor_Speed_GHz": 3.5,
    "Graphics_GB": 2,
}


def _init_predictor_state(options: dict[str, Any]) -> None:
    """Ensure predictor session state keys exist with valid dataset values."""
    if "pred_brand" not in st.session_state:
        st.session_state["pred_brand"] = (
            DEFAULT_CONFIG["Brand"]
            if DEFAULT_CONFIG["Brand"] in options["brands"]
            else options["brands"][0]
        )
    if "pred_ram" not in st.session_state:
        st.session_state["pred_ram"] = (
            DEFAULT_CONFIG["RAM_GB"]
            if DEFAULT_CONFIG["RAM_GB"] in options["ram_options"]
            else options["ram_options"][0]
        )
    if "pred_ssd" not in st.session_state:
        st.session_state["pred_ssd"] = (
            DEFAULT_CONFIG["SSD_GB"]
            if DEFAULT_CONFIG["SSD_GB"] in options["ssd_options"]
            else options["ssd_options"][0]
        )
    if "pred_gen" not in st.session_state:
        st.session_state["pred_gen"] = (
            DEFAULT_CONFIG["Processor_Gen"]
            if DEFAULT_CONFIG["Processor_Gen"] in options["processor_gens"]
            else options["processor_gens"][0]
        )
    if "pred_speed" not in st.session_state:
        st.session_state["pred_speed"] = float(
            min(max(DEFAULT_CONFIG["Processor_Speed_GHz"], options["speed_min"]), options["speed_max"])
        )
    if "pred_gpu" not in st.session_state:
        st.session_state["pred_gpu"] = (
            DEFAULT_CONFIG["Graphics_GB"]
            if DEFAULT_CONFIG["Graphics_GB"] in options["graphics_options"]
            else options["graphics_options"][0]
        )


def _reset_predictor_state(options: dict[str, Any]) -> None:
    """Reset configuration inputs back to the default notebook benchmark specs."""
    st.session_state["pred_brand"] = (
        DEFAULT_CONFIG["Brand"]
        if DEFAULT_CONFIG["Brand"] in options["brands"]
        else options["brands"][0]
    )
    st.session_state["pred_ram"] = (
        DEFAULT_CONFIG["RAM_GB"]
        if DEFAULT_CONFIG["RAM_GB"] in options["ram_options"]
        else options["ram_options"][0]
    )
    st.session_state["pred_ssd"] = (
        DEFAULT_CONFIG["SSD_GB"]
        if DEFAULT_CONFIG["SSD_GB"] in options["ssd_options"]
        else options["ssd_options"][0]
    )
    st.session_state["pred_gen"] = (
        DEFAULT_CONFIG["Processor_Gen"]
        if DEFAULT_CONFIG["Processor_Gen"] in options["processor_gens"]
        else options["processor_gens"][0]
    )
    st.session_state["pred_speed"] = float(
        min(max(DEFAULT_CONFIG["Processor_Speed_GHz"], options["speed_min"]), options["speed_max"])
    )
    st.session_state["pred_gpu"] = (
        DEFAULT_CONFIG["Graphics_GB"]
        if DEFAULT_CONFIG["Graphics_GB"] in options["graphics_options"]
        else options["graphics_options"][0]
    )
    st.session_state["last_prediction_specs"] = None


def render_predictor(df: pd.DataFrame, model_bundle: dict[str, Any]) -> None:
    """Render the interactive Laptop Price Predictor page."""
    render_page_header(
        title="Laptop Price Predictor",
        subtitle="Configure hardware specifications to estimate laptop market price using the trained Multiple Linear Regression pipeline.",
        badge="Live Inference Engine",
    )

    options = get_feature_options(df)
    summary = get_dataset_summary(df)
    _init_predictor_state(options)

    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    # LEFT SIDE — Laptop Configuration (60%)
    with left_col:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Laptop Configuration</div>
                <div class="section-caption">All choices and numerical bounds are derived directly from the training dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            brand = st.selectbox(
                "Laptop Brand",
                options=options["brands"],
                key="pred_brand",
                help="Select the laptop manufacturer.",
            )
            ram_gb = st.selectbox(
                "RAM Capacity (GB)",
                options=options["ram_options"],
                format_func=lambda x: f"{x} GB",
                key="pred_ram",
                help="System memory capacity in gigabytes.",
            )
            processor_gen = st.selectbox(
                "Processor Generation",
                options=options["processor_gens"],
                format_func=lambda x: f"{x}th Gen",
                key="pred_gen",
                help="CPU architecture generation.",
            )

        with c2:
            ssd_gb = st.selectbox(
                "SSD Storage (GB)",
                options=options["ssd_options"],
                format_func=lambda x: f"{x} GB" if x < 1024 else f"{x} GB (1 TB)",
                key="pred_ssd",
                help="Solid-state drive storage capacity.",
            )
            graphics_gb = st.selectbox(
                "Graphics Memory (GB)",
                options=options["graphics_options"],
                format_func=lambda x: "Integrated (0 GB)" if x == 0 else f"{x} GB Dedicated",
                key="pred_gpu",
                help="Dedicated GPU VRAM in GB (0 GB = integrated graphics).",
            )
            processor_speed = st.slider(
                "Processor Speed (GHz)",
                min_value=float(options["speed_min"]),
                max_value=float(options["speed_max"]),
                step=0.1,
                key="pred_speed",
                help="Base/boost clock speed in gigahertz.",
            )

        current_specs = {
            "Brand": brand,
            "RAM_GB": int(ram_gb),
            "SSD_GB": int(ssd_gb),
            "Processor_Gen": int(processor_gen),
            "Processor_Speed_GHz": float(round(processor_speed, 2)),
            "Graphics_GB": int(graphics_gb),
        }

        b1, b2, _ = st.columns([1.1, 1.1, 0.8], gap="small")
        with b1:
            predict_clicked = st.button(
                "Predict Price",
                type="primary",
                width="stretch",
                key="predict_price_btn",
            )
        with b2:
            st.button(
                "Reset Configuration",
                type="secondary",
                width="stretch",
                key="reset_config_btn",
                on_click=_reset_predictor_state,
                args=(options,),
            )

        if predict_clicked:
            with st.spinner("Calculating estimated price..."):
                st.session_state["last_prediction_specs"] = current_specs

    # Use active specs (either newly predicted or current live selection)
    active_specs = st.session_state.get("last_prediction_specs") or current_specs
    predicted_price = predict_laptop_price(model_bundle["pipeline"], active_specs)
    tier_label, tier_css = classify_price_tier(predicted_price, df)

    avg_price = summary["avg_price"]
    diff_from_avg = predicted_price - avg_price
    pct_from_avg = (diff_from_avg / avg_price) * 100.0 if avg_price else 0.0
    direction_word = "above" if diff_from_avg >= 0 else "below"
    diff_color = "#7C3AED" if diff_from_avg >= 0 else "#10B981"

    laptop_svg = load_svg(ASSETS_DIR / "laptop.svg")
    metrics = model_bundle["metrics"]

    # RIGHT SIDE — Prediction Result (40%)
    with right_col:
        gpu_text = (
            "Integrated"
            if active_specs["Graphics_GB"] == 0
            else f"{active_specs['Graphics_GB']} GB"
        )
        svg_block = (
            f'<div style="max-width: 170px; margin: 0 auto 0.65rem auto;">{laptop_svg}</div>'
            if laptop_svg
            else ""
        )

        st.markdown(
            f"""
            <div class="prediction-card">
                {svg_block}
                <div class="prediction-price-label">Estimated Laptop Price</div>
                <div class="prediction-price-value">{format_inr(predicted_price, 2)}</div>
                <span class="tier-badge {tier_css}">{tier_label}</span>
                <div style="margin-top: 0.75rem; font-size: 0.85rem; color: #334155;">
                    <span style="font-weight: 600; color: {diff_color};">
                        {format_inr(abs(diff_from_avg), 2)} ({abs(pct_from_avg):.1f}%)
                    </span>
                    {direction_word} dataset average ({format_inr(avg_price, 0)})
                </div>
                <div class="spec-grid">
                    <div class="spec-chip">
                        <div class="spec-chip-label">Brand</div>
                        <div class="spec-chip-val">{active_specs['Brand']}</div>
                    </div>
                    <div class="spec-chip">
                        <div class="spec-chip-label">RAM</div>
                        <div class="spec-chip-val">{active_specs['RAM_GB']} GB</div>
                    </div>
                    <div class="spec-chip">
                        <div class="spec-chip-label">SSD Storage</div>
                        <div class="spec-chip-val">{active_specs['SSD_GB']} GB</div>
                    </div>
                    <div class="spec-chip">
                        <div class="spec-chip-label">Processor</div>
                        <div class="spec-chip-val">{active_specs['Processor_Gen']}th Gen &bull; {active_specs['Processor_Speed_GHz']:.1f} GHz</div>
                    </div>
                    <div class="spec-chip" style="grid-column: span 2;">
                        <div class="spec-chip-label">Graphics Memory</div>
                        <div class="spec-chip-val">{gpu_text}</div>
                    </div>
                </div>
                <div style="border-top: 1px solid #E2E8F0; padding-top: 0.75rem; font-size: 0.78rem; color: #64748B; line-height: 1.45;">
                    <strong>Model Metrics:</strong> R² = {metrics['r2']:.4f} &bull; MAE = {format_inr(metrics['mae'], 2)} &bull; RMSE = {format_inr(metrics['rmse'], 2)}<br>
                    <em>Note: This estimate is computed directly by the trained Multiple Linear Regression model from the available 150-laptop training dataset and is intended for analytical estimation.</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # CSV Download for Prediction Summary
        export_df = pd.DataFrame(
            [
                {
                    **active_specs,
                    "Estimated_Price_INR": round(predicted_price, 2),
                    "Price_Category": tier_label,
                    "Dataset_Average_INR": round(avg_price, 2),
                    "Difference_From_Average_INR": round(diff_from_avg, 2),
                    "Model_R2_Score": round(metrics["r2"], 4),
                    "Model_RMSE_INR": round(metrics["rmse"], 2),
                }
            ]
        )
        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Prediction Summary (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"laptop_price_prediction_{active_specs['Brand'].lower()}.csv",
            mime="text/csv",
            width="stretch",
        )

    # Similar Laptops from the Dataset
    st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="surface-card">
            <div class="section-heading">Similar Laptops in Dataset</div>
            <div class="section-caption">Closest matching hardware configurations from the observed dataset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    similar_df = find_similar_laptops(df, active_specs, top_n=5)
    similar_display = similar_df.copy()
    similar_display["Price_INR"] = similar_display["Price_INR"].apply(lambda v: format_inr(v, 0))
    st.dataframe(similar_display, width="stretch", hide_index=True)
