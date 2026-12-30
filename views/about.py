"""About Project academic documentation page."""

import streamlit as st

from utils.helpers import render_page_header


def render_about() -> None:
    """Render the About Project page."""
    render_page_header(
        title="Laptop Price Prediction Using Multiple Linear Regression",
        subtitle="Academic Activity: CIE 2 – Activity 1 | Intelligent Laptop Price Prediction & Data Analytics",
        badge="Academic Project Documentation",
    )

    # Visual ML Workflow Pipeline
    st.markdown(
        """
        <div class="surface-card">
            <div class="section-heading">End-to-End Machine Learning Workflow</div>
            <div class="section-caption">Preserved directly from RCA_Activity01.ipynb</div>
            <div class="workflow-container">
                <div class="workflow-step">1. Dataset Collection</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">2. Data Preprocessing</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">3. Feature Selection</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">4. Train-Test Split (80/20)</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">5. Multiple Linear Regression</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">6. Model Evaluation</div>
                <div class="workflow-arrow">&rarr;</div>
                <div class="workflow-step">7. Price Prediction</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Project Overview</div>
                <p style="font-size: 0.9rem; color: #334155; line-height: 1.55;">
                    <strong>Laptop Price Intelligence</strong> converts the academic Multiple Linear Regression notebook
                    (<code>RCA_Activity01.ipynb</code>) into an interactive, deployment-ready analytics and prediction platform.
                    It enables users to explore hardware pricing trends and generate real-time INR price estimates.
                </p>
                <div class="section-heading" style="margin-top: 1rem;">Problem Statement</div>
                <p style="font-size: 0.9rem; color: #334155; line-height: 1.55;">
                    Laptop pricing varies substantially across brands and hardware combinations (RAM, SSD storage, CPU generation,
                    clock speed, and dedicated graphics). Buyers and analysts need a transparent, quantitative way to estimate
                    expected market price from hardware specifications.
                </p>
                <div class="section-heading" style="margin-top: 1rem;">Objectives</div>
                <ul style="font-size: 0.88rem; color: #334155; line-height: 1.6; padding-left: 1.2rem;">
                    <li>Understand and implement Multiple Linear Regression for continuous price prediction.</li>
                    <li>Preprocess categorical and numerical features using a reproducible Scikit-learn pipeline.</li>
                    <li>Evaluate model accuracy using MAE, MSE, RMSE, and R² Score.</li>
                    <li>Compare single-feature regression against multiple-feature regression.</li>
                    <li>Visualize actual vs predicted prices and residual behavior interactively.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Dataset & Preprocessing</div>
                <ul style="font-size: 0.88rem; color: #334155; line-height: 1.6; padding-left: 1.2rem;">
                    <li><strong>Dataset:</strong> 150 laptop records with 7 columns (0 missing values, 0 duplicates).</li>
                    <li><strong>Input Features:</strong> <code>Brand</code> (categorical), <code>RAM_GB</code>, <code>SSD_GB</code>,
                        <code>Processor_Gen</code>, <code>Processor_Speed_GHz</code>, <code>Graphics_GB</code> (numerical).</li>
                    <li><strong>Target Variable:</strong> <code>Price_INR</code> (continuous price in Indian Rupees).</li>
                    <li><strong>Preprocessing:</strong> <code>ColumnTransformer</code> applying <code>OneHotEncoder(handle_unknown="ignore")</code>
                        to <code>Brand</code> and <code>passthrough</code> to numerical features.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Algorithm, Training & Evaluation</div>
                <ul style="font-size: 0.88rem; color: #334155; line-height: 1.6; padding-left: 1.2rem;">
                    <li><strong>Algorithm:</strong> Multiple Linear Regression (<code>sklearn.linear_model.LinearRegression</code>).</li>
                    <li><strong>Train-Test Split:</strong> 80% training (120 records) / 20% testing (30 records) with <code>random_state=42</code>.</li>
                    <li><strong>Evaluation Metrics:</strong> MAE (₹4,458.47), MSE (28,374,924.10), RMSE (₹5,326.81), R² Score (0.8767).</li>
                    <li><strong>Observations:</strong> Combining all six features substantially outperforms any single-feature linear model,
                        capturing 87.67% of price variance on the held-out test set.</li>
                </ul>
                <div class="section-heading" style="margin-top: 1rem;">Limitations & Future Scope</div>
                <ul style="font-size: 0.88rem; color: #334155; line-height: 1.6; padding-left: 1.2rem;">
                    <li><strong>Limitations:</strong> Small dataset size (150 rows); linear model assumes additive feature effects and
                        omits screen resolution, weight, battery life, and build quality.</li>
                    <li><strong>Future Scope:</strong> Expand dataset size, evaluate regularized or tree-based models (Ridge, Random Forest, XGBoost),
                        and incorporate display and processor tier attributes.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="surface-card">
                <div class="section-heading">Technology Stack & Credits</div>
                <p style="font-size: 0.88rem; color: #334155; line-height: 1.6;">
                    <strong>Stack:</strong> Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Custom CSS.<br>
                    <strong>Developer:</strong> Avishkar Kedar<br>
                    <strong>GitHub Profile:</strong> <a href="https://github.com/avishkarkedar11" target="_blank">github.com/avishkarkedar11</a><br>
                    <strong>Project Repository:</strong> <a href="https://github.com/avishkarkedar11/CIE2-Activity1-AD3376" target="_blank">CIE2-Activity1-AD3376</a><br>
                    <strong>Original Dataset Source:</strong> <a href="https://www.kaggle.com/datasets/anubhavgoyal10/laptop-prices-dataset" target="_blank">Kaggle – Laptop Prices Dataset</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
