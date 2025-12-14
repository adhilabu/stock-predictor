import pandas as pd
import numpy as np
from typing import Tuple, Optional, List, Dict, Any
import pandas_ta as ta
from pathlib import Path
import joblib
import os

from src.config import config

class DataProcessor:
    """Class for loading, processing, and engineering features from stock data."""
    
    def __init__(self, data: Optional[pd.DataFrame] = None):
        """Initialize the DataProcessor.
        
        Args:
            data: Optional pandas DataFrame containing the stock data.
        """
        self.data = data
        self.feature_columns = None
        self.scaler = None
        
    def load_data(self, filepath: str) -> 'DataProcessor':
        """Load data from a CSV file.
        
        Args:
            filepath: Path to the CSV file.
            
        Returns:
            self: Returns the instance for method chaining.
        """
        self.data = pd.read_csv(filepath, parse_dates=['timestamp'], index_col='timestamp')
        return self
    
    def clean_data(self) -> 'DataProcessor':
        """Clean the loaded data.
        
        Returns:
            self: Returns the instance for method chaining.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        # Forward fill missing values for short gaps
        self.data.ffill(inplace=True)
        
        # Drop any remaining NA values
        self.data.dropna(inplace=True)
        
        return self
    
    def add_technical_indicators(self) -> 'DataProcessor':
        """Add technical indicators to the data.
        
        Returns:
            self: Returns the instance for method chaining.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        # Ensure we have the required columns
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in self.data.columns for col in required_columns):
            raise ValueError(f"Data must contain the following columns: {required_columns}")
        
        # Add RSI
        self.data['rsi'] = ta.rsi(self.data['close'], length=config.data.rsi_window)
        
        # Add EMAs
        for window in config.data.ema_windows:
            self.data[f'ema_{window}'] = ta.ema(self.data['close'], length=window)
        
        # Add MACD
        macd = ta.macd(
            self.data['close'], 
            fast=config.data.macd_fast, 
            slow=config.data.macd_slow, 
            signal=config.data.macd_signal
        )
        self.data = pd.concat([self.data, macd], axis=1)
        
        # Add ATR
        atr = ta.atr(
            self.data['high'], 
            self.data['low'], 
            self.data['close'], 
            length=config.data.atr_window
        )
        self.data['atr'] = atr
        
        # Add Bollinger Bands
        bbands = ta.bbands(self.data['close'], length=20, std=2)
        self.data = pd.concat([self.data, bbands], axis=1)
        
        # Add Volume indicators
        self.data['volume_ma'] = self.data['volume'].rolling(window=20).mean()
        self.data['volume_pct_change'] = self.data['volume'].pct_change()
        
        return self
    
    def create_lagged_features(self) -> 'DataProcessor':
        """Create lagged features for the time series data.
        
        Returns:
            self: Returns the instance for method chaining.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        # Columns to create lags for
        price_cols = ['open', 'high', 'low', 'close', 'volume']
        indicator_cols = ['rsi', 'atr', 'MACD_12_26_9', 'MACDs_12_26_9', 'MACDh_12_26_9']
        
        # Create a new DataFrame to store lagged features
        lagged_features = {}
        
        # Create lags for each column
        for col in price_cols + indicator_cols:
            if col in self.data.columns:
                for lag in range(1, config.data.lookback_window + 1):
                    lagged_features[f'{col}_lag{lag}'] = self.data[col].shift(lag)
        
        # Create percentage changes
        for col in ['close', 'volume']:
            if col in self.data.columns:
                for lag in [1, 5, 10, 20]:
                    lagged_features[f'{col}_pct_change_{lag}'] = self.data[col].pct_change(lag)
        
        # Concatenate all new features at once
        if lagged_features:
            lagged_df = pd.DataFrame(lagged_features, index=self.data.index)
            self.data = pd.concat([self.data, lagged_df], axis=1)
        
        return self
    
    def create_target(self) -> 'DataProcessor':
        """Create the target variable (price movement).
        
        The target is 1 if the price goes up in the next N minutes, 0 otherwise.
        
        Returns:
            self: Returns the instance for method chaining.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        # Create target: 1 if price goes up in the next N minutes, 0 otherwise
        self.data[config.data.target_col] = (
            self.data['close'].shift(-config.data.prediction_window) > self.data['close']
        ).astype(int)
        
        # Drop rows with NaN values (last N rows where we don't have future data)
        self.data.dropna(subset=[config.data.target_col], inplace=True)
        
        return self
    
    def prepare_features_and_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features (X) and target (y) for model training.
        
        Returns:
            Tuple containing:
                - X: DataFrame of features
                - y: Series of target values
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        # Get all feature columns (exclude target and non-feature columns)
        non_feature_cols = [config.data.target_col, 'stock']
        self.feature_columns = [col for col in self.data.columns if col not in non_feature_cols]
        
        # Split into features and target
        X = self.data[self.feature_columns].copy()
        y = self.data[config.data.target_col].copy()
        
        # Drop rows with any remaining NaN values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        return X, y
    
    def process_pipeline(self, filepath: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Run the complete data processing pipeline.
        
        Args:
            filepath: Path to the CSV file containing the stock data.
            
        Returns:
            Tuple containing:
                - X: DataFrame of features
                - y: Series of target values
        """
        return (
            self.load_data(filepath)
                .clean_data()
                .add_technical_indicators()
                .create_lagged_features()
                .create_target()
                .prepare_features_and_target()
        )
    
    def save_processor(self, filepath: str) -> None:
        """Save the data processor to disk.
        
        Args:
            filepath: Path where to save the processor.
        """
        # Ensure the directory exists
        os.makedirs(Path(filepath).parent, exist_ok=True)
        
        # Save the processor
        joblib.dump({
            'feature_columns': self.feature_columns,
            'config': config.to_dict()
        }, filepath)
    
    @classmethod
    def load_processor(cls, filepath: str) -> 'DataProcessor':
        """Load a data processor from disk.
        
        Args:
            filepath: Path to the saved processor.
            
        Returns:
            A new DataProcessor instance with the loaded configuration.
        """
        data = joblib.load(filepath)
        processor = cls()
        processor.feature_columns = data['feature_columns']
        return processor
