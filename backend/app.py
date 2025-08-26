#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# backend/app.py
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict

# your module paths may vary:
from forecast import predict_with_price
from utils import get_all_ga_codes

# ---------- FastAPI + CORS ----------
app = FastAPI(title="Gas Sales Prediction API")
ALLOWED_ORIGINS = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
    "http://localhost:4201",
    "http://127.0.0.1:4201",
    # add any other dev origins you actually use:
    # "http://localhost:5173",
]
@app.get("/debug/ga/{ga_code}")
def debug_ga(ga_code: str) -> Dict:
    import os
    try:
        # lazy import internal helpers
        from forecast import _model_path, _scaler_path, _fetch_recent_sales, TIME_STEPS, MODEL_DIR, DB_URL
        model_path = _model_path(ga_code)
        scaler_path = _scaler_path(ga_code)
        rows = 0
        db_err = None
        try:
            df = _fetch_recent_sales(ga_code)
            rows = len(df)
        except Exception as e:
            db_err = str(e)
        return {
            "ga_code": ga_code,
            "model_path": model_path,
            "model_exists": os.path.exists(model_path),
            "scaler_path": scaler_path,
            "scaler_exists": os.path.exists(scaler_path),
            "rows_in_db1_recent": rows,
            "time_steps_needed": int(TIME_STEPS),
            "model_dir_env": MODEL_DIR,
            "db_url_env": DB_URL,
            "db_error": db_err,
        }
    except Exception as e:
        return {"error": str(e)}
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],   # <-- explicitly include OPTIONS
    allow_headers=["*"],                        # allow Content-Type, etc.
    max_age=86400,                              # cache preflight for a day (optional)
)
# ---------- Schemas ----------
class PredictWithPriceRequest(BaseModel):
    ga_code: str = Field(..., examples=["GA_9004"])
    month: str = Field(..., pattern=r"^\d{4}-\d{2}$", examples=["2025-08"])
    planned_rsp: float = Field(..., examples=[95.25])
    return_graph: bool = True

class PredictResponse(BaseModel):
    message: str
    values: List[int]
    graph_base64: Optional[str] = None

# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/gas-codes", response_model=List[str])
def gas_codes():
    try:
        return get_all_ga_codes()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-with-price", response_model=PredictResponse)
def predict_with_price_endpoint(req: PredictWithPriceRequest):
    try:
        values, graph_b64 = predict_with_price(
            ga_code=req.ga_code,
            month=req.month,
            planned_rsp=req.planned_rsp,
            return_graph=req.return_graph,
        )
        return {
            "message": f"Prediction for GA={req.ga_code}, month={req.month}",
            "values": values,
            "graph_base64": graph_b64,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------- Run ----------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "5000"))
    uvicorn.run(app, host="0.0.0.0", port=port)


# In[ ]:




