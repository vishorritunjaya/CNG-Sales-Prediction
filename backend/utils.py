#!/usr/bin/env python
# coding: utf-8

# In[2]:


# --- utils.py ---
import pandas as pd
from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os
import joblib

# --- DB engine ---
def get_engine():
    return create_engine("mysql+pymysql://root:@localhost/gasconsumption")

# --- Fetch recent data for a specific GA ---
def fetch_recent_data_for_ga(ga_code):
    engine = get_engine()
    query = f"""
    SELECT entry_date, total_quantity_sold, retail_selling_price
    FROM db1_recent
    WHERE ga_code = '{ga_code}'
    ORDER BY entry_date
    """
    df = pd.read_sql(query, engine)
    df['entry_date'] = pd.to_datetime(df['entry_date'])
    return df

# ✅ Return all GA codes present
def get_all_ga_codes():
    engine = get_engine()
    query = "SELECT DISTINCT ga_code FROM db1_recent"
    df = pd.read_sql(query, engine)
    return df['ga_code'].tolist()

# ✅ Preprocess: uses existing scaler if found
def preprocess_data(df, ga_code, time_steps=30, scaler_dir="models",output_steps=30):
    df = df.dropna(subset=['entry_date', 'total_quantity_sold'])
    df = df.sort_values('entry_date')

    scaler_path = os.path.join(scaler_dir, f"scaler_{ga_code}.pkl")

    # Load existing scaler or fit new
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        scaler = MinMaxScaler()
        scaler.fit(df[['total_quantity_sold', 'retail_selling_price']])
        joblib.dump(scaler, scaler_path)

    scaled_series = scaler.transform(df[['total_quantity_sold', 'retail_selling_price']])

    X, y = [], []
    for i in range(len(scaled_series)):
        if i + time_steps + output_steps > len(scaled_series):
            break 
        X.append(scaled_series[i:i + time_steps])
        y.append(scaled_series[i+time_steps:i+time_steps+output_steps, 0])

    X = np.array(X)
    y = np.array(y)
    return X, y, scaler

def delete_oldest_month():
    engine = get_engine()
    with engine.begin() as conn:
        query = "SELECT MIN(entry_date) FROM db1_recent"
        oldest_date = pd.read_sql(query, conn).iloc[0, 0]
        if oldest_date:
            month_start = pd.to_datetime(oldest_date).replace(day=1)
            month_end = (month_start + pd.offsets.MonthEnd(1)).date()
            delete_query = f"""
            DELETE FROM db1_recent
            WHERE entry_date >= '{month_start.date()}' AND entry_date <= '{month_end}'
            """
            conn.execute(delete_query)


# In[1]:


#!jupyter nbconvert --to script utils.ipynb


# In[ ]:





# In[ ]:





# In[ ]:




