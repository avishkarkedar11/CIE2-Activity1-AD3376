"""Multiple Linear Regression pipeline, evaluation, and similarity utilities."""

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL_FEATURES = ["Brand"]
NUMERICAL_FEATURES = [
    "RAM_GB",
    "SSD_GB",
    "Processor_Gen",
    "Processor_Speed_GHz",
    "Graphics_GB",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN = "Price_INR"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def _build_pipeline(
    cat_features: list[str], num_features: list[str]
) -> Pipeline:
    """Create a scikit-learn preprocessing + LinearRegression pipeline."""
    transformers = []
    if cat_features:
        transformers.append(
            ("brand", OneHotEncoder(handle_unknown="ignore"), cat_features)
        )
    if num_features:
        transformers.append(("numbers", "passthrough", num_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("regression", LinearRegression()),
        ]
    )


@st.cache_resource(show_spinner=False)
def train_price_model(df: pd.DataFrame) -> dict[str, Any]:
    """
    Train the Multiple Linear Regression model using the exact methodology
    from RCA_Activity01.ipynb (80/20 split, random_state=42, OneHotEncoder + LinearRegression).
    """
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    pipeline = _build_pipeline(CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    residuals = y_test.values - y_pred

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    # Extract feature names and coefficients
    preprocessor = pipeline.named_steps["preprocessing"]
    regressor = pipeline.named_steps["regression"]

    ohe = preprocessor.named_transformers_["brand"]
    brand_names = [f"Brand: {cat}" for cat in ohe.categories_[0]]
    feature_names = brand_names + NUMERICAL_FEATURES

    coefficients_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient": regressor.coef_,
            "Abs_Coefficient": np.abs(regressor.coef_),
        }
    ).sort_values("Abs_Coefficient", ascending=False)

    comparison_df = pd.DataFrame(
        {
            "Actual Price (INR)": y_test.values,
            "Predicted Price (INR)": np.round(y_pred, 2),
            "Residual (INR)": np.round(residuals, 2),
            "Absolute Error (INR)": np.round(np.abs(residuals), 2),
        }
    )

    # Single-feature vs Multiple-feature regression comparison on the same split
    single_vs_multi_rows = []
    for feat in ALL_FEATURES:
        cat_f = [feat] if feat in CATEGORICAL_FEATURES else []
        num_f = [feat] if feat in NUMERICAL_FEATURES else []
        single_pipe = _build_pipeline(cat_f, num_f)
        single_pipe.fit(X_train[[feat]], y_train)
        s_pred = single_pipe.predict(X_test[[feat]])
        s_mse = float(mean_squared_error(y_test, s_pred))
        single_vs_multi_rows.append(
            {
                "Model": f"Single Feature: {feat}",
                "R2 Score": round(float(r2_score(y_test, s_pred)), 4),
                "MAE (INR)": round(float(mean_absolute_error(y_test, s_pred)), 2),
                "RMSE (INR)": round(float(np.sqrt(s_mse)), 2),
            }
        )

    single_vs_multi_rows.append(
        {
            "Model": "Multiple Linear Regression (All 6 Features)",
            "R2 Score": round(r2, 4),
            "MAE (INR)": round(mae, 2),
            "RMSE (INR)": round(rmse, 2),
        }
    )
    single_vs_multi_df = pd.DataFrame(single_vs_multi_rows).sort_values(
        "R2 Score", ascending=False
    )

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "residuals": residuals,
        "metrics": {
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
        },
        "intercept": float(regressor.intercept_),
        "coefficients_df": coefficients_df,
        "comparison_df": comparison_df,
        "single_vs_multi_df": single_vs_multi_df,
    }


def predict_laptop_price(pipeline: Pipeline, specs: dict[str, Any]) -> float:
    """Validate configuration dictionary and return predicted laptop price in INR."""
    required_keys = set(ALL_FEATURES)
    missing = required_keys - set(specs.keys())
    if missing:
        raise ValueError(f"Missing required laptop specification keys: {missing}")

    input_df = pd.DataFrame([specs])[ALL_FEATURES]
    prediction = float(pipeline.predict(input_df)[0])
    return max(0.0, prediction)


def find_similar_laptops(
    df: pd.DataFrame, specs: dict[str, Any], top_n: int = 5
) -> pd.DataFrame:
    """Find the most similar laptops in the dataset based on normalized feature distance."""
    work_df = df.copy()
    distance = np.zeros(len(work_df), dtype=float)

    for col in NUMERICAL_FEATURES:
        col_range = float(work_df[col].max() - work_df[col].min())
        if col_range > 0:
            distance += ((work_df[col] - float(specs[col])) / col_range) ** 2

    # Penalize brand mismatch lightly so same-brand specs rank closer
    brand_mismatch = (work_df["Brand"] != specs["Brand"]).astype(float) * 0.35
    work_df["_distance"] = np.sqrt(distance + brand_mismatch)

    result = (
        work_df.sort_values("_distance")
        .head(top_n)
        .drop(columns=["_distance"])
        .reset_index(drop=True)
    )
    return result
