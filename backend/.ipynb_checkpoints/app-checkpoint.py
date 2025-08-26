#!/usr/bin/env python
# coding: utf-8

# In[3]:


# streamlit_app.py
import os
import io
import base64
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from utils import fetch_recent_data_for_ga, preprocess_data

# -----------------------------
# Helpers (cached loaders)
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model_for_ga(ga_code: str):
    model_path = f"rmodels/gru_model_{ga_code}_retrained.keras"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model: {model_path}")
    return load_model(model_path)

@st.cache_resource(show_spinner=False)
def load_scaler_for_ga(ga_code: str):
    scaler_path = f"rmodels/scaler_{ga_code}.pkl"
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Missing scaler: {scaler_path}")
    return joblib.load(scaler_path)

def to_png_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def predict_series(
    ga_code: str,
    start_month: str,
    horizon_days: int = 180,
    time_steps: int = 30,
    planned_rsp: float = 80.0,
):
    """
    Rolls out predictions day-by-day using your GRU.
    Assumes scaler was fit on columns [sales, rsp] in that order.
    Returns a pandas DataFrame with 'date' and 'predicted_sales'.
    """
    model = load_model_for_ga(ga_code)
    scaler = load_scaler_for_ga(ga_code)

    # fetch + preprocess
    df = fetch_recent_data_for_ga(ga_code)
    X_new, _, _ = preprocess_data(df, ga_code, time_steps=time_steps)
    if X_new is None or len(X_new) == 0:
        raise ValueError("Not enough data to make prediction (X_new is empty).")

    # scale planned RSP with same scaler (pad a zero sales)
    # IMPORTANT: this assumes scaler expects [sales, rsp]
    dummy_input = np.array([[0.0, planned_rsp]], dtype=float)
    scaled_rsp = scaler.transform(dummy_input)[0][1]

    # last window
    last_sequence = X_new[-1]  # shape: (time_steps, 2)

    # dates
    start_date = datetime.strptime(start_month + "-01", "%Y-%m-%d")
    end_date = start_date + timedelta(days=horizon_days - 1)

    dates = []
    preds_scaled = []

    current_date = start_date
    while current_date <= end_date:
        # predict next day
        inp = last_sequence.reshape(1, time_steps, 2)
        pred_scaled = model.predict(inp, verbose=0)[0][0]

        preds_scaled.append(pred_scaled)
        dates.append(current_date)

        # slide window: append [pred_scaled, scaled_rsp]
        new_step = np.array([[pred_scaled, scaled_rsp]], dtype=float)
        last_sequence = np.vstack([last_sequence[1:], new_step])

        current_date += timedelta(days=1)

    # inverse-transform sales only (pad dummy rsp=0 for inverse)
    padded = np.hstack([
        np.array(preds_scaled, dtype=float).reshape(-1, 1),
        np.zeros((len(preds_scaled), 1), dtype=float)
    ])
    predicted_sales = scaler.inverse_transform(padded)[:, 0]

    out = pd.DataFrame({"date": dates, "predicted_sales": predicted_sales})
    return out

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Gas Sales Forecast", layout="centered")
# --- Theme: off-white bg + dark-green text ---
st.markdown("""
<style>
:root { --bg: #FAF9F6; --green: #0B3D2E; }
.stApp, [data-testid="stAppViewContainer"] { background-color: var(--bg); }
h1, h2, h3, h4, h5, h6, p, label, div, span { color: var(--green) !important; }
[data-baseweb="select"] * { color: var(--green) !important; }  /* inputs */
</style>
""", unsafe_allow_html=True)
st.title("Gas Sales Forecast (Streamlit)")

col1, col2 = st.columns(2)
with col1:
    ga_code = st.text_input("GA Code", "GA_9004")
    start_month = st.text_input("Start Month (YYYY-MM)", "2025-08")
    planned_rsp = st.number_input("Planned RSP (₹)", min_value=0.0, value=80.0, step=0.5)
with col2:
    time_steps = st.number_input("Time Steps", min_value=5, max_value=120, value=30, step=1)
    horizon_days = st.number_input("Horizon (days)", min_value=1, max_value=365, value=180, step=1)

go = st.button("Generate Forecast")

if go:
    try:
        with st.spinner("Predicting..."):
            df_pred = predict_series(
                ga_code=ga_code,
                start_month=start_month,
                horizon_days=horizon_days,
                time_steps=time_steps,
                planned_rsp=planned_rsp,
            )

        # quick stats
        st.success(f"Forecast ready: {len(df_pred)} days from {df_pred.date.min().date()} to {df_pred.date.max().date()}")
        st.write(
            f"Min: **{df_pred.predicted_sales.min():.2f}** · "
            f"Max: **{df_pred.predicted_sales.max():.2f}** · "
            f"Mean: **{df_pred.predicted_sales.mean():.2f}**"
        )

                # --- Total for the selected month ---
        month_period = pd.Period(start_month, freq="M")
        this_month = df_pred[df_pred["date"].dt.to_period("M") == month_period]
        total_month_sales = this_month["predicted_sales"].sum()
        
        st.markdown(
            f"### Total predicted sales for **{month_period.strftime('%B %Y')}**: "
            f"**{total_month_sales:,.2f}**"
        )


        # chart (matplotlib)
        fig = plt.figure(figsize=(10, 4.5))
        plt.plot(df_pred["date"], df_pred["predicted_sales"], linestyle="--", label=f"Forecast @ ₹{planned_rsp}")
        plt.title(f"GA: {ga_code} — Forecast starting {start_month}")
        plt.xlabel("Date")
        plt.ylabel("Predicted Quantity Sold")
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        st.pyplot(fig)

        # table (first 30 rows)
        st.subheader("Sample (first 30 rows)")
        st.dataframe(df_pred.head(30), use_container_width=True)

        # download CSV
        csv = df_pred.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, file_name=f"{ga_code}_{start_month}_forecast.csv", mime="text/csv")

    except Exception as e:
        st.error(str(e))
        st.stop()

st.caption("Tip: models/scalers are cached per GA for speed. If you retrain, press **Rerun** from the menu.")



# In[ ]:




