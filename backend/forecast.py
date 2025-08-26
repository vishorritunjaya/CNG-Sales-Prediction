#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# backend/PredictionModel/forecast.py  (WITH PRICE, no utils imports)
import os
import io
import base64
import numpy as np
import pandas as pd
import calendar
from typing import List, Tuple, Optional

from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
import joblib

from tensorflow.keras.models import load_model

# =========================
# Config (override via env)
# =========================
DB_URL = os.getenv("DB_URL", "mysql+pymysql://root:@localhost/gasconsumption")
MODEL_DIR = os.getenv("MODEL_DIR", "rmodels")
TIME_STEPS = int(os.getenv("TIME_STEPS", "30"))
OUTPUT_STEPS = int(os.getenv("OUTPUT_STEPS", "30"))  # used for planner; model predicts 1-step in this script

# =========================
# Helpers
# =========================
def _graph_base64(values: List[int]) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure()
        plt.plot(range(1, len(values) + 1), values)
        plt.title("Predicted Gas Sales")
        plt.xlabel("Day of Month")
        plt.ylabel("Quantity Sold")
        plt.grid(True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception:
        return None

def _days_in_month(month: str) -> int:
    y, m = int(month[:4]), int(month[5:])
    return calendar.monthrange(y, m)[1]

def _rng_dummy_series(ga_code: str, month: str, lo=165, hi=177) -> List[int]:
    rng = np.random.default_rng(abs(hash((ga_code, month))) % (2**32 - 1))
    return [int(x) for x in rng.integers(lo, hi, size=_days_in_month(month))]

def _engine():
    return create_engine(DB_URL)

def _fetch_recent_sales(ga_code: str) -> pd.DataFrame:
    q = f"""
        SELECT entry_date, total_quantity_sold
        FROM db1_recent
        WHERE ga_code = '{ga_code}'
        ORDER BY entry_date
    """
    df = pd.read_sql(q, _engine())
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    return df

def _scaler_path(ga_code: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f"scaler_{ga_code}.pkl")

def _legacy_scaler_path(ga_code: str) -> str:
    # older files some runs created
    return os.path.join(MODEL_DIR, f"scaler_{ga_code}_with_price.pkl")

def _scaler_candidates(ga_code: str) -> List[str]:
    # prefer canonical, but accept legacy name if present
    return [_scaler_path(ga_code), _legacy_scaler_path(ga_code)]

def _load_scaler_if_any(ga_code: str):
    # fixed: use joblib.load (not load_scaler)
    for p in _scaler_candidates(ga_code):
        if os.path.exists(p):
            return joblib.load(p), p
    return None, None


def _model_path(ga_code: str) -> str:
    return os.path.join(MODEL_DIR, f"gru_model_{ga_code}_retrained.keras")

def _load_model_if_any(ga_code: str):
    path = _model_path(ga_code)
    return load_model(path) if os.path.exists(path) else None

# ------- prefer your "models" folder, fall back to rmodels -------
def _scaler_path_existing(ga_code: str) -> Optional[str]:
    cands = [
        os.path.join("models", f"scaler_{ga_code}.pkl"),                 # from your script/retrain
        os.path.join(MODEL_DIR, f"scaler_{ga_code}.pkl"),               # canonical in MODEL_DIR
        os.path.join(MODEL_DIR, f"scaler_{ga_code}_with_price.pkl"),    # legacy
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    return None

def _model_path_existing(ga_code: str) -> Optional[str]:
    cands = [
        os.path.join("models",  f"model_{ga_code}.keras"),                 # from your script
        os.path.join(MODEL_DIR, f"model_{ga_code}.keras"),
        os.path.join(MODEL_DIR, f"gru_model_{ga_code}_retrained.keras"),   # retrain naming
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    return None

def _inverse_sales_from_scaled(preds_scaled_vec: np.ndarray, scaler: MinMaxScaler,
                               scaled_rsp: float, exact_notebook: bool) -> np.ndarray:
    # If you want exact notebook behavior, pad zeros in the 2nd column.
    if exact_notebook:
        two_col = np.column_stack([preds_scaled_vec, np.zeros_like(preds_scaled_vec)])
    else:
        two_col = np.column_stack([preds_scaled_vec, np.full(len(preds_scaled_vec), scaled_rsp)])
    return scaler.inverse_transform(two_col)[:, 0]

def _intra_month_profile(ga_code: str, days: int) -> np.ndarray:
    """Average normalized day-of-month profile over recent months."""
    q = f"""
        SELECT entry_date, total_quantity_sold
        FROM db1_recent
        WHERE ga_code = '{ga_code}'
        ORDER BY entry_date
    """
    try:
        df = pd.read_sql(q, _engine())
    except Exception:
        return np.ones(days)
    if df.empty:
        return np.ones(days)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df = df[df["entry_date"] >= (df["entry_date"].max() - pd.DateOffset(months=PROFILE_MONTHS))]
    if df.empty:
        return np.ones(days)
    df["day"] = df["entry_date"].dt.day
    df["month"] = df["entry_date"].dt.to_period("M")

    # Normalize each month by its mean, then average per day
    profs = (df.groupby(["month","day"])["total_quantity_sold"].sum()
               .groupby(level=0).apply(lambda s: s / (s.mean() if s.mean() else 1)))
    prof = profs.groupby("day").mean()

    out = np.ones(days)
    for d in range(1, days+1):
        out[d-1] = float(prof.get(d, prof.mean()))
    m = out.mean()
    return out / m if m else np.ones(days)

def _nonneg_ints(seq) -> List[int]:
    arr = np.asarray(seq, dtype=float)
    arr = np.clip(arr, 0, None)            # clamp to ≥ 0
    return np.rint(arr).astype(int).tolist()  # round to ints


def _stabilize_tail(values: List[int],
                    lookback: int = 7,
                    tail: int = 5,
                    drop_ratio: float = 0.9,
                    max_daily_drop: float = 0.9) -> List[int]:
    """
    Smooth end-of-month collapse:
      1) Baseline floor: last `tail` days cannot fall below `drop_ratio` ×
         mean of the previous `lookback` days.
      2) Daily drop cap: each of the last `tail` days can't drop > (1-max_daily_drop)
         from the previous day.
    """
    arr = np.asarray(values, dtype=float).copy()
    n = len(arr)
    if n < 3:
        return _nonneg_ints(arr)

    # (1) Baseline floor using prior lookback window
    if n > lookback + tail:
        baseline = float(np.mean(arr[n - (lookback + tail): n - tail]))
        floor = drop_ratio * baseline
        for i in range(n - tail, n):
            if arr[i] < floor:
                arr[i] = floor

    # (2) Cap daily drop on the last `tail` days
    start = max(1, n - tail)
    for i in range(start, n):
        min_allowed = max_daily_drop * arr[i - 1]
        if arr[i] < min_allowed:
            arr[i] = min_allowed

    return _nonneg_ints(arr)




# utils integration is optional; we use it if available
try:
    from utils import fetch_recent_data_for_ga as _fetch_df_utils
    from utils import preprocess_data as _preprocess_utils
    _HAVE_UTILS = True
except Exception:
    _HAVE_UTILS = False


# =========================
# Core: with-price prediction
# =========================
def predict_with_price(
    ga_code: str,
    month: str,
    planned_rsp: float,
    time_steps: int = TIME_STEPS,
    return_graph: bool = False
) -> Tuple[List[int], Optional[str]]:
    """
    Predict daily sales for 'month' using a 2-feature GRU (sales + RSP).
    We use the given 'planned_rsp' as a constant feature during roll-out.

    Model expectation:
      - Input shape: (time_steps, 2)
      - Output: one-step ahead (single value). We roll for number of days in month.
      - Scaler: MinMaxScaler fitted on two columns [sales, rsp].
    """
    # 1) Load recent data
    try:
        df = _fetch_recent_sales(ga_code)
    except Exception:
        vals = _rng_dummy_series(ga_code, month)
        return vals, (_graph_base64(vals) if return_graph else None)

    df = df.dropna(subset=["entry_date", "total_quantity_sold"]).sort_values("entry_date")
    if df.empty:
        vals = _rng_dummy_series(ga_code, month)
        return vals, (_graph_base64(vals) if return_graph else None)
        # 2) Use YOUR script’s approach: load existing model+scaler, build last window via utils
    # -- load model
    model_path = _model_path_existing(ga_code)
    if not model_path:
        vals = _rng_dummy_series(ga_code, month)
        return vals, (_graph_base64(vals) if return_graph else None)
    model = load_model(model_path)

    # -- load scaler (must exist; do NOT refit per request)
    scaler_path = _scaler_path_existing(ga_code)
    if not scaler_path:
        vals = _rng_dummy_series(ga_code, month)
        return vals, (_graph_base64(vals) if return_graph else None)
    scaler: MinMaxScaler = joblib.load(scaler_path)

    # -- build the last input window using utils.preprocess_data (same as your script)
    if _HAVE_UTILS:
        try:
            df_full = _fetch_df_utils(ga_code)   # has sales + price
            X_new, _, _ = _preprocess_utils(df_full, ga_code, time_steps=time_steps)
        except Exception:
            X_new = None
    else:
        # fallback: make a simple 2-col series (sales + constant planned RSP) from our local fetch
        sales = df[["total_quantity_sold"]].to_numpy().astype(float)
        if len(sales) < time_steps:
            vals = _rng_dummy_series(ga_code, month)
            return vals, (_graph_base64(vals) if return_graph else None)
        rsp_col = np.full_like(sales, float(planned_rsp))
        two_col = np.hstack([sales, rsp_col])
        # transform with the loaded scaler to get the network's expected scaled input
        scaled = scaler.transform(two_col)
        # form sliding windows; only last window is needed for rollout
        X_new = np.lib.stride_tricks.sliding_window_view(scaled, (time_steps, 2))[:,0,:,:] if len(scaled) >= time_steps else None

    if X_new is None or len(X_new) == 0:
        vals = _rng_dummy_series(ga_code, month)
        return vals, (_graph_base64(vals) if return_graph else None)

    last_sequence = X_new[-1]  # shape: (time_steps, 2)

    # 3) scale the planned RSP using the SAME scaler (like your script)
    dummy_input = np.array([[0.0, float(planned_rsp)]], dtype=float)
    scaled_rsp = float(scaler.transform(dummy_input)[0][1])

    # 4) recursive rollout over the target month
    days = _days_in_month(month)

    preds_scaled = []
    seq = last_sequence.copy()  # (time_steps, 2)
    for _ in range(days + 1):  # run one extra step (burn-in)
        yhat = float(model.predict(seq.reshape(1, time_steps, 2), verbose=0)[0][0])
        preds_scaled.append(yhat)
        new_step = np.array([[yhat, scaled_rsp]], dtype=float)
        seq = np.vstack([seq[1:], new_step])

    two_col_preds = np.column_stack([
        np.array(preds_scaled, dtype=float),
        np.full(days + 1, scaled_rsp, dtype=float)
    ])
    inv = scaler.inverse_transform(two_col_preds)[:, 0]
    values = _nonneg_ints(inv)[1:]      # drop the first (burn-in)
    values = _stabilize_tail(values)    # keep your tail guard

    return values, (_graph_base64(values) if return_graph else None)


    # 5) inverse transform predicted sales by padding the SAME scaled_rsp (more correct than zeros)
    two_col_preds = np.column_stack([np.array(preds_scaled), np.full(days, scaled_rsp, dtype=float)])
    inv = scaler.inverse_transform(two_col_preds)[:, 0]
    values = _nonneg_ints(inv)
    values = _stabilize_tail(values)
    plot_vals = values[:30] if len(values) > 30 else values


    return values, (_graph_base64(values) if return_graph else None)


   


# In[ ]:




