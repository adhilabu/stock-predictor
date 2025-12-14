import joblib
import pandas as pd
from pathlib import Path
import numpy as np

class StockPredictor:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.model = self._load_model()

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        return joblib.load(self.model_path)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate predictions for the given input data.
        
        Args:
            X: Input features dataframe or array.
            
        Returns:
            Predictions array.
        """
        return self.model.predict(X)
