import pandas as pd
import numpy as np
from pathlib import Path


def load_csv(path: str | Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        path: File path to the CSV.
        parse_dates: Columns to parse as dates.
    """
    df = pd.read_csv(path, parse_dates=parse_dates)
    return df


def load_excel(path: str | Path, sheet_name: str | int = 0, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Load an Excel file into a DataFrame.

    Args:
        path: File path to the Excel file.
        sheet_name: Sheet to read.
        parse_dates: Columns to parse as dates.
    """
    df = pd.read_excel(path, sheet_name=sheet_name, parse_dates=parse_dates)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create basic technical indicator features.

    This is a placeholder implementation; you can extend it with more sophisticated
    indicators (e.g., SMA, EMA, RSI). The function returns a new DataFrame with the
    original columns plus the engineered features.
    """
    df = df.copy()
    # Example: simple moving average of a column named 'close'
    if "close" in df.columns:
        df["close_sma_5"] = df["close"].rolling(window=5, min_periods=1).mean()
        df["close_sma_10"] = df["close"].rolling(window=10, min_periods=1).mean()
    # Lag features
    for lag in range(1, 4):
        df[f"close_lag_{lag}"] = df["close"].shift(lag) if "close" in df.columns else np.nan
    df = df.dropna().reset_index(drop=True)
    return df


def load_and_prepare(path: str | Path, file_type: str = "csv", **kwargs) -> pd.DataFrame:
    """Convenience function to load a file and apply feature engineering.

    Args:
        path: Path to the data file.
        file_type: Either "csv" or "excel".
        **kwargs: Additional arguments passed to the loader functions.
    """
    if file_type == "csv":
        df = load_csv(path, **kwargs)
    elif file_type == "excel":
        df = load_excel(path, **kwargs)
    else:
        raise ValueError(f"Unsupported file_type: {file_type}")
    df = engineer_features(df)
    return df
