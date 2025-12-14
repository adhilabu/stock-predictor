import os
import argparse
import joblib
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

from src.config import config
from src.preprocessing.data_processor import DataProcessor
from src.models.trainer import StockPredictor

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train XGBoost model for stock prediction')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to the input CSV file')
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Directory to save the trained model and artifacts')
    parser.add_argument('--model-name', type=str, default='stock_predictor',
                        help='Name for the saved model files')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of data to use for testing')
    parser.add_argument('--val-size', type=float, default=0.1,
                        help='Proportion of training data to use for validation')
    parser.add_argument('--random-state', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--early-stopping-rounds', type=int, default=50,
                        help='Number of rounds to wait before early stopping')
    
    return parser.parse_args()

def prepare_output_dir(base_dir: str, model_name: str) -> str:
    """Create a timestamped output directory for the model.
    
    Args:
        base_dir: Base directory for model outputs.
        model_name: Name of the model.
        
    Returns:
        Path to the created directory.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(base_dir) / f"{model_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(output_dir)

def save_plots(predictor: StockPredictor, output_dir: str) -> None:
    """Save evaluation plots.
    
    Args:
        predictor: Trained StockPredictor instance.
        output_dir: Directory to save the plots.
    """
    # Feature importance plot
    fig = predictor.plot_feature_importance()
    fig.savefig(Path(output_dir) / 'feature_importance.png')
    plt.close(fig)
    
    # Learning curves
    fig = predictor.plot_learning_curves()
    fig.savefig(Path(output_dir) / 'learning_curves.png')
    plt.close(fig)

def save_evaluation_metrics(metrics: dict, output_path: str) -> None:
    """Save evaluation metrics to a JSON file.
    
    Args:
        metrics: Dictionary of evaluation metrics.
        output_path: Path to save the metrics.
    """
    import json
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Update config with command line arguments
    config.data.test_size = args.test_size
    config.data.val_size = args.val_size
    config.model.random_state = args.random_state
    config.model.early_stopping_rounds = args.early_stopping_rounds
    
    # Prepare output directory
    output_dir = prepare_output_dir(args.output_dir, args.model_name)
    
    # Initialize data processor
    print("Loading and processing data...")
    processor = DataProcessor()
    
    try:
        # Process the data
        X, y = processor.process_pipeline(args.data)
        
        # Split into train, validation, and test sets
        from sklearn.model_selection import train_test_split
        
        # First split: training + validation vs test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, 
            test_size=config.data.test_size,
            random_state=config.model.random_state,
            shuffle=False  # Important for time series data
        )
        
        # Second split: training vs validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=config.data.val_size / (1 - config.data.test_size),
            random_state=config.model.random_state,
            shuffle=False  # Important for time series data
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Validation set size: {len(X_val)}")
        print(f"Test set size: {len(X_test)}")
        
        # Train the model
        print("Training the model...")
        predictor = StockPredictor()
        predictor.train(
            X_train, y_train,
            X_val, y_val,
            early_stopping_rounds=config.model.early_stopping_rounds
        )
        
        # Evaluate on test set
        print("Evaluating on test set...")
        test_metrics = predictor.evaluate(X_test, y_test)
        
        # Print metrics
        print("\nTest Set Metrics:")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # Save model and artifacts
        print(f"\nSaving model and artifacts to {output_dir}...")
        
        # Save the trained model
        model_path = Path(output_dir) / f"{args.model_name}.joblib"
        predictor.save_model(model_path)
        
        # Save the data processor
        processor_path = Path(output_dir) / "data_processor.joblib"
        processor.save_processor(processor_path)
        
        # Save evaluation metrics
        metrics_path = Path(output_dir) / "test_metrics.json"
        save_evaluation_metrics(test_metrics, metrics_path)
        
        # Save plots
        save_plots(predictor, output_dir)
        
        # Save config
        config_path = Path(output_dir) / "config.json"
        import json
        with open(config_path, 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
        
        print(f"\nTraining completed successfully. Model and artifacts saved to {output_dir}")
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    main()
