import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def train_model(
    X_train, 
    y_train, 
    X_val=None, 
    y_val=None, 
    n_estimators=100, 
    max_depth=None, 
    random_state=42
):
    """Train a Random Forest model using a pipeline.

    Args:
        X_train: Training features.
        y_train: Training target.
        X_val: Validation features (optional) for evaluation.
        y_val: Validation target (optional).
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of the tree.
        random_state: Seed for reproducibility.

    Returns:
        pipeline: The trained scikit-learn pipeline.
        metrics: Dictionary of evaluation metrics (if X_val provided).
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    print("Fitting model...")
    pipeline.fit(X_train, y_train)
    
    metrics = {}
    if X_val is not None and y_val is not None:
        print("Evaluating on validation set...")
        preds = pipeline.predict(X_val)
        mse = mean_squared_error(y_val, preds)
        mae = mean_absolute_error(y_val, preds)
        metrics['mse'] = mse
        metrics['rmse'] = np.sqrt(mse)
        metrics['mae'] = mae
        print(f"Validation Metrics: {metrics}")
        
    return pipeline, metrics

def save_model(model, output_path: str | Path):
    """Save the model to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Model saved to {output_path}")

if __name__ == "__main__":
    # Example usage (would typically be called by a main orchestration script)
    pass
