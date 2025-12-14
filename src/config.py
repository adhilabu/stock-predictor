from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import os
from pathlib import Path

@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    # Data paths
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"
    features_path: str = "data/features/"
    models_path: str = "models/"
    
    # Data parameters
    target_col: str = "target"
    prediction_window: int = 5  # Predict 5 minutes ahead
    test_size: float = 0.2  # 20% of data for testing
    val_size: float = 0.1  # 10% of training data for validation
    
    # Feature engineering
    lookback_window: int = 10  # Number of past periods to use for features
    
    # Technical indicators
    rsi_window: int = 14
    ema_windows: List[int] = field(default_factory=lambda: [9, 20, 50])
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_window: int = 14

@dataclass
class ModelConfig:
    """Configuration for the XGBoost model."""
    # Model parameters
    objective: str = "binary:logistic"
    eval_metric: str = "logloss"
    use_label_encoder: bool = False
    n_estimators: int = 1000
    learning_rate: float = 0.01
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 1
    gamma: float = 0
    scale_pos_weight: float = 1.0  # Adjust based on class imbalance
    early_stopping_rounds: int = 50
    random_state: int = 42
    
    # Training parameters
    n_jobs: int = -1  # Use all available cores
    verbose: int = 1

@dataclass
class TrainingConfig:
    """Configuration for the training process."""
    # Walk-forward validation
    initial_train_size: float = 0.7  # Initial training set size
    step_size: int = 1  # Number of periods to move forward in each iteration
    
    # Evaluation metrics
    metrics: List[str] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

@dataclass
class Config:
    """Main configuration class that holds all configurations."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create Config from a dictionary."""
        return cls(
            data=DataConfig(**config_dict.get("data", {})),
            model=ModelConfig(**config_dict.get("model", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Config to a dictionary."""
        return {
            "data": self.data.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
        }

# Create a global config instance
config = Config()

# Create necessary directories
os.makedirs(config.data.raw_data_path, exist_ok=True)
os.makedirs(config.data.processed_data_path, exist_ok=True)
os.makedirs(config.data.features_path, exist_ok=True)
os.makedirs(config.data.models_path, exist_ok=True)
