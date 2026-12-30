# CIE2 – Activity 1: Laptop Price Intelligence

**Intelligent Laptop Price Prediction & Data Analytics**

Developed by **Avishkar Kedar**

## Project Overview
This project implements Multiple Linear Regression using Python and Scikit-learn to predict laptop prices (`Price_INR`) based on hardware specifications (`Brand`, `RAM_GB`, `SSD_GB`, `Processor_Gen`, `Processor_Speed_GHz`, `Graphics_GB`), and packages the complete workflow into an interactive, deployment-ready Streamlit web application.

## Objectives
- Understand and implement Multiple Linear Regression.
- Perform data preprocessing (`OneHotEncoder` + `ColumnTransformer`).
- Train and test a regression pipeline (80/20 split, `random_state=42`).
- Calculate regression evaluation metrics (MAE, MSE, RMSE, R² Score).
- Visualize actual vs predicted values, residuals, and feature relationships interactively.
- Compare single-feature and multiple-feature regression on the same train/test split.

## Technologies Used
- Python
- Streamlit
- Pandas & NumPy
- Scikit-learn
- Plotly
- Custom CSS
- Google Colab / Jupyter Notebook (`RCA_Activity01.ipynb`)

## Dataset
- **File:** `laptop_price_dataset.csv` (150 records, 7 columns, 0 missing values)
- **Source:** [Kaggle – Laptop Prices Dataset](https://www.kaggle.com/datasets/anubhavgoyal10/laptop-prices-dataset)

## Model Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 4458.47 |
| MSE | 28374924.10 |
| RMSE | 5326.81 |
| R-squared | 0.8767 |

## Decision Log
Multiple Linear Regression was selected because it incorporates multiple hardware specifications simultaneously and significantly outperforms single-feature linear regression.

## Project Structure
```text
CIE2-Activity1-AD3376/
├── app.py
├── requirements.txt
├── README.md
├── RCA_Activity01.ipynb
├── laptop_price_dataset.csv
├── .gitignore
├── .streamlit/
│   └── config.toml
├── views/
│   ├── dashboard.py
│   ├── predictor.py
│   ├── analytics.py
│   ├── performance.py
│   ├── dataset.py
│   └── about.py
├── utils/
│   ├── data_loader.py
│   ├── model.py
│   ├── charts.py
│   └── helpers.py
└── assets/
    ├── style.css
    └── laptop.svg
```

## Local Setup & Execution
1. Clone the repository:
   ```bash
   git clone https://github.com/avishkarkedar11/CIE2-Activity1-AD3376.git
   cd CIE2-Activity1-AD3376
   ```
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   python -m streamlit run app.py
   ```

## Streamlit Community Cloud Deployment
1. Push this repository to GitHub (`https://github.com/avishkarkedar11/CIE2-Activity1-AD3376`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select the repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Community Cloud will automatically install dependencies from `requirements.txt` and launch the app.
