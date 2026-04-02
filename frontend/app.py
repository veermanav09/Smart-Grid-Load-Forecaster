import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.data_loader import load_kaggle_data
from backend.preprocess import preprocess
from backend.model import get_models
from backend.train import train_models

st.title("⚡ Smart Grid Load Forecasting (EDTC-Based)")

# -----------------------------
# LOAD + TRAIN
# -----------------------------
if st.button("Load & Train Model"):
    df = load_kaggle_data()
    st.subheader("📂 Dataset Preview")
    st.write(df.head())

    # Preprocess
    X, y, scaler = preprocess(df)

    # Train models
    models = get_models()
    results, X_test, y_test = train_models(models, X, y)

    st.session_state["results"] = results
    st.session_state["X_test"] = X_test
    st.session_state["y_test"] = y_test

    # -----------------------------
    # MODEL PERFORMANCE
    # -----------------------------
    st.subheader("📊 Model Performance")

    model_names = list(results.keys())
    mse_vals = [res["MSE"] for res in results.values()]

    df_results = pd.DataFrame({
        "Model": model_names,
        "MSE": mse_vals
    })

    st.bar_chart(df_results.set_index("Model"))

    for name, res in results.items():
        st.write(f"{name} → MSE: {res['MSE']:.2f}")

# -----------------------------
# CHECK IF TRAINED
# -----------------------------
if "results" in st.session_state:

    results = st.session_state["results"]
    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]

    best_model = results["EDTC (Boosted Tree)"]["model"]

    # -----------------------------
    # ACTUAL vs PREDICTED
    # -----------------------------
    st.subheader("📉 Actual vs Predicted (EDTC)")

    preds = best_model.predict(X_test)

    fig, ax = plt.subplots()
    ax.plot(y_test.values[:100], label="Actual", linewidth=2)
    ax.plot(preds[:100], label="Predicted", linestyle='dashed')
    ax.legend()
    ax.set_title("Load Forecasting")

    st.pyplot(fig)

    # -----------------------------
    # ERROR DISTRIBUTION
    # -----------------------------
    st.subheader("📊 Error Distribution")

    errors = y_test.values - preds

    fig, ax = plt.subplots()
    ax.hist(errors, bins=30)
    ax.set_title("Prediction Errors")

    st.pyplot(fig)

    # -----------------------------
    # EDTC vs DECISION TREE
    # -----------------------------
    st.subheader("⚡ EDTC vs Decision Tree")

    dt_preds = results["Decision Tree"]["model"].predict(X_test)
    edtc_preds = preds

    fig, ax = plt.subplots()
    ax.plot(y_test.values[:100], label="Actual")
    ax.plot(dt_preds[:100], label="Decision Tree", linestyle="dotted")
    ax.plot(edtc_preds[:100], label="EDTC", linestyle="dashed")
    ax.legend()
    ax.set_title("Model Comparison")

    st.pyplot(fig)

    # -----------------------------
    # 🔮 FUTURE FORECAST (MAIN FEATURE)
    # -----------------------------
    st.subheader("🔮 Future Load Forecast (Next 24 Hours)")

    last_sample = X_test[-1]
    future_preds = []
    current_input = last_sample.copy()

    for i in range(24):
        pred = best_model.predict(current_input.reshape(1, -1))[0]
        future_preds.append(pred)

        # simulate time progression
        current_input = current_input + np.random.normal(0, 0.05, size=current_input.shape)

    fig, ax = plt.subplots()
    ax.plot(range(24), future_preds, marker='o')
    ax.set_title("Future Load Prediction")
    ax.set_xlabel("Time (Hours Ahead)")
    ax.set_ylabel("Load")

    st.pyplot(fig)

    # -----------------------------
    # ⚠️ WITHOUT ML vs WITH ML
    # -----------------------------
    st.subheader("⚖️ Traditional Grid vs Smart Grid (EDTC)")

    # Traditional baseline (naive prediction)
    naive_preds = np.full_like(y_test.values, y_test.mean())

    fig, ax = plt.subplots()
    ax.plot(y_test.values[:100], label="Actual")
    ax.plot(naive_preds[:100], label="Without ML (Traditional Grid)", linestyle="dotted")
    ax.plot(preds[:100], label="With ML (EDTC)", linestyle="dashed")

    ax.legend()
    ax.set_title("Impact of Machine Learning on Load Forecasting")

    st.pyplot(fig)

    # -----------------------------
    # 🧠 INSIGHTS (FOR VIVA)
    # -----------------------------
    st.subheader("🧠 Key Insights")

    best_model_name = min(results, key=lambda x: results[x]["MSE"])

    st.write(f"✅ Best Performing Model: {best_model_name}")

    st.write("""
- Traditional power grids rely on static or average-based predictions, leading to inefficiencies.
- Machine Learning models improve forecasting accuracy significantly.
- EDTC (Boosted Trees) enhances Decision Trees by minimizing prediction errors iteratively.
- Lower MSE indicates more accurate load prediction.
- This system can reduce energy waste, prevent overloads, and optimize grid performance.
""")