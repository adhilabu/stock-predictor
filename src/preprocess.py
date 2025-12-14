from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
import numpy as np

from src.data_loader import load_and_prepare
from src.utils.time_series_cv import time_series_train_test_split

def get_train_test_data(
    data_path: str | Path,
    target_col: str = "target",
    test_size: float = 0.2,
    gap: int = 0,
    file_type: str = "csv",
    **loader_kwargs
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load data, engineer features, and split into train/test sets.
    
    Args:
        data_path: Path to the source data file.
        target_col: Name of the target column.
        test_size: Proportion or number of samples for the test set.
        gap: Gap between train and test sets.
        file_type: "csv" or "excel".
        **loader_kwargs: Extra args for data loading.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Load and feature engineer
    df = load_and_prepare(data_path, file_type=file_type, **loader_kwargs)
    
    # Ensure target column exists
    if target_col not in df.columns:
        # For demonstration, if target doesn't exist, we might create a dummy one or raise error
        # Here we raise error generally, but for 'trade_data.ipynb' compatibility check if we need to generate it.
        # Assuming the input file has the target or we generated it in feature engineering.
        # If not, let's create a dummy shift target for example purposes if allowed, 
        # but better to raise specific error.
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    # Separation of features X and target y
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # Split
    X_train, X_test, y_train, y_test = time_series_train_test_split(
        X.values, y.values, test_size=test_size, gap=gap
    )
    
    # Convert back to DataFrame/Series for convenience if needed, 
    # but scikit-learn handles numpy arrays fine.
    # We'll return them as pandas objects for easier inspection if the inputs were pandas.
    # Re-attaching index/columns might be tricky with numpy arrays returned by split,
    # so let's stick to the split indices or just wrap them back if feasible.
    # The current utility returns arrays.
    
    return X_train, X_test, y_train, y_test
