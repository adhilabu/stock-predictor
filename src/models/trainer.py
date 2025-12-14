import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

from ..config import config

class StockPredictor:
    """Class for training and evaluating the XGBoost stock prediction model."""
    
    def __init__(self, model: Optional[xgb.XGBClassifier] = None):
        """Initialize the StockPredictor.
        
        Args:
            model: Optional pre-trained XGBoost model.
        """
        self.model = model or xgb.XGBClassifier(
            objective=config.model.objective,
            eval_metric=config.model.eval_metric,
            use_label_encoder=config.model.use_label_encoder,
            n_estimators=config.model.n_estimators,
            learning_rate=config.model.learning_rate,
            max_depth=config.model.max_depth,
            subsample=config.model.subsample,
            colsample_bytree=config.model.colsample_bytree,
            min_child_weight=config.model.min_child_weight,
            gamma=config.model.gamma,
            scale_pos_weight=config.model.scale_pos_weight,
            n_jobs=config.model.n_jobs,
            random_state=config.model.random_state,
            verbosity=config.model.verbose
        )
        self.feature_importance_ = None
        self.eval_results_ = {}
        self.best_iteration_ = 0
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        eval_metric: Optional[str] = None,
        early_stopping_rounds: Optional[int] = None
    ) -> 'StockPredictor':
        """Train the XGBoost model.
        
        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Optional validation features.
            y_val: Optional validation target.
            eval_metric: Evaluation metric to use for early stopping.
            early_stopping_rounds: Number of rounds to wait before early stopping.
            
        Returns:
            self: Returns the instance for method chaining.
        """
        eval_set = None
        eval_metric = eval_metric or [config.model.eval_metric]
        
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            
            if early_stopping_rounds is None:
                early_stopping_rounds = config.model.early_stopping_rounds
        
        self.model.fit(
            X_train, 
            y_train,
            eval_set=eval_set,
            eval_metric=eval_metric,
            early_stopping_rounds=early_stopping_rounds,
            verbose=config.model.verbose > 0
        )
        
        # Store feature importances
        self.feature_importance_ = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Store evaluation results if available
        if eval_set is not None:
            self.eval_results_ = self.model.evals_result()
            self.best_iteration_ = self.model.best_iteration
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data.
        
        Args:
            X: Input features.
            
        Returns:
            Array of predicted probabilities.
        """
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            X: Test features.
            y: True labels.
            threshold: Probability threshold for classification.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        # Get predictions
        y_pred_proba = self.predict(X)
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_pred_proba),
            'logloss': -np.mean(y * np.log(y_pred_proba + 1e-15) + 
                               (1 - y) * np.log(1 - y_pred_proba + 1e-15))
        }
        
        return metrics
    
    def plot_feature_importance(self, max_num_features: int = 20, **kwargs):
        """Plot feature importance.
        
        Args:
            max_num_features: Maximum number of features to display.
            **kwargs: Additional arguments to pass to the plot.
        """
        if self.feature_importance_ is None:
            raise ValueError("Model has not been trained yet.")
            
        plt.figure(figsize=(10, 8))
        sns.barplot(
            x='importance',
            y='feature',
            data=self.feature_importance_.head(max_num_features),
            **kwargs
        )
        plt.title('Feature Importance')
        plt.tight_layout()
        return plt.gcf()
    
    def plot_learning_curves(self):
        """Plot learning curves from the training process."""
        if not self.eval_results_:
            raise ValueError("No evaluation results available.")
            
        results = self.eval_results_
        n_estimators = len(results['validation_0'][config.model.eval_metric])
        
        plt.figure(figsize=(10, 6))
        
        # Plot training and validation curves
        for i, metric in enumerate([config.model.eval_metric], 1):
            plt.plot(
                range(1, n_estimators + 1), 
                results['validation_0'][metric], 
                label=f'Training {metric}'
            )
            
            if 'validation_1' in results:
                plt.plot(
                    range(1, n_estimators + 1), 
                    results['validation_1'][metric], 
                    label=f'Validation {metric}'
                )
                
                # Mark the best iteration
                best_iter = self.best_iteration_
                best_score = results['validation_1'][metric][best_iter]
                plt.axvline(x=best_iter + 1, color='r', linestyle='--', 
                           label=f'Best Iteration: {best_iter + 1}')
                plt.scatter(
                    best_iter + 1, best_score, 
                    s=100, color='red', zorder=5
                )
        
        plt.title('Learning Curves')
        plt.xlabel('Number of Trees')
        plt.ylabel(config.model.eval_metric)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return plt.gcf()
    
    def save_model(self, filepath: str) -> None:
        """Save the model to disk.
        
        Args:
            filepath: Path where to save the model.
        """
        # Ensure the directory exists
        os.makedirs(Path(filepath).parent, exist_ok=True)
        
        # Save the model and metadata
        joblib.dump({
            'model': self.model,
            'feature_importance': self.feature_importance_.to_dict(),
            'eval_results': self.eval_results_,
            'best_iteration': self.best_iteration_,
            'config': config.to_dict()
        }, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'StockPredictor':
        """Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model.
            
        Returns:
            A new StockPredictor instance with the loaded model.
        """
        data = joblib.load(filepath)
        predictor = cls(model=data['model'])
        predictor.feature_importance_ = pd.DataFrame(data['feature_importance'])
        predictor.eval_results_ = data['eval_results']
        predictor.best_iteration_ = data['best_iteration']
        
        return predictor
