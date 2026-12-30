"""Data loading and dataset metadata utilities for Laptop Price Intelligence."""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "laptop_price_dataset.csv"


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the laptop price dataset from the local CSV file."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Ensure laptop_price_dataset.csv is in the repository root."
        )
    df = pd.read_csv(DATASET_PATH)
    if df.empty:
        raise ValueError("Loaded dataset is empty.")
    return df


def get_feature_options(df: pd.DataFrame) -> dict[str, Any]:
    """Extract valid categorical choices and numerical ranges from the dataset."""
    return {
        "brands": sorted(df["Brand"].dropna().astype(str).unique().tolist()),
        "ram_options": sorted(df["RAM_GB"].dropna().astype(int).unique().tolist()),
        "ssd_options": sorted(df["SSD_GB"].dropna().astype(int).unique().tolist()),
        "processor_gens": sorted(df["Processor_Gen"].dropna().astype(int).unique().tolist()),
        "speed_min": float(df["Processor_Speed_GHz"].min()),
        "speed_max": float(df["Processor_Speed_GHz"].max()),
        "graphics_options": sorted(df["Graphics_GB"].dropna().astype(int).unique().tolist()),
        "price_min": int(df["Price_INR"].min()),
        "price_max": int(df["Price_INR"].max()),
    }


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute high-level summary statistics for the dataset."""
    return {
        "total_records": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "total_brands": int(df["Brand"].nunique()),
        "avg_price": float(df["Price_INR"].mean()),
        "median_price": float(df["Price_INR"].median()),
        "min_price": float(df["Price_INR"].min()),
        "max_price": float(df["Price_INR"].max()),
        "p33_price": float(df["Price_INR"].quantile(0.33)),
        "p67_price": float(df["Price_INR"].quantile(0.67)),
    }
