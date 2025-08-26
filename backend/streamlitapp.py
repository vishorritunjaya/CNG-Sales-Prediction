#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8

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
    horizon_days: int = 30,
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
st.set_page_config(page_title="Gas Sales Forecast", layout="wide", page_icon="⛽")

# ---- THEME ----
st.markdown("""
<style>
:root {
  --bg: #EAF6EA;             /* light green background */
  --panel: #F6FFF6;          /* card bg */
  --accent: #FFF5B8;         /* light yellow buttons */
  --accent-hover: #FFE97A;   /* hover */
  --border: #DADFD9;
  --green: #0B3D2E;          /* deep green for headings */
  --text: #111111;           /* near-black text */
}

.stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg);
}

h1, h2, h3, h4, h5, h6 { color: var(--green) !important; }
p, label, div, span { color: var(--text) !important; }

section.main > div { padding-top: 10px; }

.block-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px 18px 8px 18px;
  box-shadow: 0 2px 14px rgba(0,0,0,0.04);
}

/* Buttons */
.stButton > button {
  background: var(--accent);
  color: var(--green);
  border: 1px solid #E9E2A6;
  border-radius: 12px;
  padding: 10px 16px;
  font-weight: 600;
}
.stButton > button:hover {
  background: var(--accent-hover);
  border-color: #E0D57E;
}

/* Inputs (text/number/select) */
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  background: white;
  color: var(--text);
}
[data-baseweb="select"] * { color: var(--text); }
.css-1x8cf1d, .e1f1d6gn3 { color: var(--text) !important; }

/* Dataframe tweaks */
[data-testid="stDataFrame"] {
  background: white;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 8px;
}

/* Download button alignment */
.download-row { display: flex; gap: 12px; align-items: center; }
.small-caption { color: #355F52 !important; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ---- HEADER ----
st.markdown(
    """
    <div class="block-card" style="display:flex; align-items:center; gap:14px;">
      <div style="font-size:28px;">⛽</div>
      <div>
        <h1 style="margin:0;">Gas Sales Forecast</h1>
        <div class="small-caption">Plan inventory and pricing with a clean, focused dashboard.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")

# ---- CONTROL BAR ----
with st.container():
    bar = st.columns([1,1,1,1,1,1])
    with bar[0]:
        ga_code = st.text_input("GA Code", "GA_9004")
    with bar[1]:
        start_month = st.text_input("Start Month (YYYY-MM)", "2025-08")
    with bar[2]:
        planned_rsp = st.number_input("Planned RSP (₹)", min_value=0.0, value=80.0, step=0.5)
    with bar[3]:
        time_steps = st.number_input("Time Steps", min_value=5, max_value=120, value=30, step=1)
    with bar[4]:
        horizon_days = st.number_input("Horizon (days)", min_value=1, max_value=365, value=30, step=1)
    with bar[5]:
        go = st.button("Generate Forecast", use_container_width=True)

st.write("")

# ---- OUTPUT ----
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

        # Summary card
        st.markdown('<div class="block-card">', unsafe_allow_html=True)
        st.success(
            f"Forecast ready: {len(df_pred)} days from "
            f"{df_pred.date.min().date()} to {df_pred.date.max().date()}"
        )

        # Metric deck
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Min (Qty)", f"{df_pred.predicted_sales.min():.2f}")
        with c2:
            st.metric("Max (Qty)", f"{df_pred.predicted_sales.max():.2f}")
        with c3:
            st.metric("Mean (Qty)", f"{df_pred.predicted_sales.mean():.2f}")
        # Total for the selected month
        month_period = pd.Period(start_month, freq="M")
        this_month = df_pred[df_pred["date"].dt.to_period("M") == month_period]
        total_month_sales = this_month["predicted_sales"].sum()
        with c4:
            st.metric(f"Total {month_period.strftime('%b %Y')}", f"{total_month_sales:,.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

        st.write("")

        # Chart card
        st.markdown('<div class="block-card">', unsafe_allow_html=True)
        fig = plt.figure(figsize=(11, 4.6))
        plt.plot(
            df_pred["date"],
            df_pred["predicted_sales"],
            linestyle="--",
            label=f"Forecast @ ₹{planned_rsp}",
        )
        plt.title(f"GA: {ga_code} — Forecast starting {start_month}")
        plt.xlabel("Date")
        plt.ylabel("Predicted Quantity Sold")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

        st.write("")

        # Table + download card
        st.markdown('<div class="block-card">', unsafe_allow_html=True)
        st.subheader("Preview (first 30 rows)")
        st.dataframe(df_pred.head(30), use_container_width=True)

        csv = df_pred.to_csv(index=False).encode("utf-8")
        st.markdown('<div class="download-row">', unsafe_allow_html=True)
        st.download_button(
            "⬇️ Download CSV",
            csv,
            file_name=f"{ga_code}_{start_month}_forecast.csv",
            mime="text/csv",
        )
        st.markdown(
            f'<span class="small-caption">File name: {ga_code}_{start_month}_forecast.csv</span>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(str(e))
        st.stop()

st.caption("Tip: models & scalers are cached per GA for speed. If you retrain, use **Rerun** from the menu.")


# In[ ]:




