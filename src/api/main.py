from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import os

from src.predictor import StockPredictor
from src.data_loader import engineer_features

app = FastAPI(title="Tradify Stock Predictor API")

# Global predictor instance
predictor = None
MODEL_PATH = os.getenv("MODEL_PATH", "/Users/adhilabubacker/Projects/ai-projects/tradify-stock/models/stock_predictor_colab.joblib")

class StockRecord(BaseModel):
    # flexible schema to accept various columns, 
    # but practically should include: date, open, high, low, close, volume etc.
    # forcing strict schema relies on knowing exact feature requirements.
    # For now, we use a dict to allow flexibility matching the dynamic feature engineering.
    # In a real app, strict typing like `close: float` is better.
    date: str
    close: float
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    volume: Optional[float] = None
    # Allow extra fields
    extra: Dict[str, Any] = {}

    class Config:
        extra = "allow"

class PredictionRequest(BaseModel):
    data: List[Dict[str, Any]] # List of records

class PredictionResponse(BaseModel):
    predictions: List[float]

@app.on_event("startup")
def load_predictor():
    global predictor
    # Check if model exists, if not, warn but don't crash startup (unless critical)
    # Ideally training should happen before API starts.
    path = Path(MODEL_PATH)
    if path.exists():
        predictor = StockPredictor(path)
        print(f"Loaded model from {path}")
    else:
        print(f"Warning: Model not found at {path}. /predict endpoint will fail until model is trained.")

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": predictor is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame
        df = pd.DataFrame(request.data)
        
        # Ensure we have enough data for feature engineering if needed, 
        # or assume features are pre-calculated if the user sends them?
        # The plan said "run preprocessing".
        # Note: Feature engineering (lag, moving averages) requires history. 
        # If the request contains only the latest row, this might fail or return NaNs.
        # We assume the user sends a window of data.
        
        # Preprocess / Feature Engineering
        # We reuse the logic from data_loader
        # Note: this might drop rows with NaNs (the first few rows due to lags)
        # If we rely on returning predictions for all rows, we should handle this.
        # For now, we follow the simple pipeline.
        
        processed_df = engineer_features(df)
        
        if processed_df.empty:
             raise HTTPException(status_code=400, detail="Data insufficient for feature engineering (all rows dropped due to NaN). Provide more historical context.")

        # Drop non-feature columns if necessary. 
        # The training pipeline usually expects specific columns.
        # For this generic rewrite, we'll try to predict on the processed df.
        # Ideally we filter to `X` columns used in training.
        # Since we don't have the feature list saved, we assume `engineer_features` 
        # outputs exactly what's needed plus maybe metadata.
        # We might need to drop 'date' or 'target' if they exist.
        
        cols_to_drop = [c for c in ['date', 'target'] if c in processed_df.columns]
        X = processed_df.drop(columns=cols_to_drop)
        
        predictions = predictor.predict(X)
        
        return {"predictions": predictions.tolist()}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
