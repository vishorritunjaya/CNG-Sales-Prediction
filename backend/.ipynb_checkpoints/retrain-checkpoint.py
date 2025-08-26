#!/usr/bin/env python
# coding: utf-8

# In[21]:


import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model
from utils import fetch_recent_data_for_ga, preprocess_data

# --- Config ---
ga_code = 'GA_9004'
time_steps = 30
planned_rsp = 80.0  # Set the planned retail selling price here

# --- Load model and scaler ---
model_path = f"rmodels/gru_model_{ga_code}_retrained.keras"
scaler_path = f"rmodels/scaler_{ga_code}.pkl"

model = load_model(model_path)
scaler = joblib.load(scaler_path)

# --- Fetch recent data and preprocess ---
df = fetch_recent_data_for_ga(ga_code)
X_new, _, _ = preprocess_data(df, ga_code, time_steps=time_steps)

if X_new is None or len(X_new) == 0:
    print(" Not enough data to make prediction.")
    exit()

# --- Scale the planned RSP using existing scaler ---
dummy_input = np.array([[0, planned_rsp]])
scaled_rsp = scaler.transform(dummy_input)[0][1]

# --- Start with the last known input window ---
last_sequence = X_new[-1]  # shape: (7, 2)
predictions_scaled = []
prediction_dates = []

# --- Predict for next 6 months ---
start_date = datetime(2025, 8, 1)
end_date = start_date + timedelta(days=180)  # ~6 months
current_date = start_date

while current_date <= end_date:
    input_seq = last_sequence.reshape(1, time_steps, 2)
    pred = model.predict(input_seq, verbose=0)[0][0]
    predictions_scaled.append(pred)
    prediction_dates.append(current_date)

    new_step = np.array([[pred, scaled_rsp]])
    last_sequence = np.vstack([last_sequence[1:], new_step])

    current_date += timedelta(days=1)

    # Append [predicted sales, constant RSP] to the input
    new_step = np.array([[pred, scaled_rsp]])
    last_sequence = np.vstack([last_sequence[1:], new_step])  # keep shape (7, 2)

    current_date += timedelta(days=1)

# --- Inverse transform predicted sales (pad with dummy column) ---
padded = np.hstack([np.array(predictions_scaled).reshape(-1, 1), np.zeros((len(predictions_scaled), 1))])
predicted_sales = scaler.inverse_transform(padded)[:, 0]

# --- Plot forecast only ---
plt.figure(figsize=(10, 5))
plt.plot(prediction_dates, predicted_sales, linestyle='--', color='orange', label=f'August Forecast @ ₹{planned_rsp}')
plt.title(f"August Sales Forecast - GA: {ga_code} (RSP: ₹{planned_rsp})")
plt.xlabel("Date")
plt.ylabel("Predicted Quantity Sold")
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# In[7]:


from datetime import datetime
import calendar

def is_last_day_of_month():
    today = datetime.today().date()
    last_day = calendar.monthrange(today.year, today.month)[1]
    #return today.day == last_day
    return True

def retrain_all_models():
    from tensorflow.keras.models import load_model
    from tensorflow.keras.callbacks import EarlyStopping
    from keras.optimizers import Adam
    from keras.losses import MeanSquaredError
    import importlib
    import utils
    importlib.reload(utils)
    from utils import fetch_recent_data_for_ga, preprocess_data, get_all_ga_codes
    import joblib
    import os

    retrained_models_dir = "rmodels"
    os.makedirs(retrained_models_dir, exist_ok=True)

    ga_codes = get_all_ga_codes()

    for ga_code in ga_codes:
        print(f"\n🔁 Starting retraining for GA: {ga_code}")
        recent_df = fetch_recent_data_for_ga(ga_code)

        if len(recent_df) < 7:
            print(f"⚠️ Not enough data for {ga_code}, skipping...")
            continue

        # Preprocess
        X_new, y_new, scaler = preprocess_data(recent_df, ga_code, time_steps=30)

        base_model_path = f"models/model_{ga_code}.keras"
        model = load_model(base_model_path, compile=False)
        model.compile(optimizer=Adam(learning_rate=1e-4), loss=MeanSquaredError())

        es = EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
        model.fit(X_new, y_new, epochs=20, batch_size=4, validation_split=0.1, callbacks=[es], verbose=1)

        retrained_model_path = os.path.join(retrained_models_dir, f"gru_model_{ga_code}_retrained.keras")
        model.save(retrained_model_path)
        print(f"✅ Retrained model saved: {retrained_model_path}")

        scaler_path = os.path.join(retrained_models_dir, f"scaler_{ga_code}.pkl")
        joblib.dump(scaler, scaler_path)
        print(f"✅ Scaler saved: {scaler_path}")

if __name__ == "__main__":
    if is_last_day_of_month():
        print("📅 Today is the last day of the month. Starting retraining...")
        retrain_all_models()
    else:
        print("⏩ Not the last day of the month. Skipping retraining.")


# In[ ]:




