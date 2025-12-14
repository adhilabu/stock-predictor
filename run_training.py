import os
import sys
import pandas as pd
from pathlib import Path

# Add the project root to the Python path
sys.path.append(str(Path(__file__).parent))

from src.preprocessing.data_processor import DataProcessor
from src.models.trainer import StockPredictor
from src.config import config

def main():
    # Paths
    data_path = "/Users/adhilabubacker/Projects/ai-projects/tradify-stock/data/processed/cleaned_stock_data.csv"
    output_dir = "models"
    model_name = "stock_predictor"
    
    # Create output directory
    output_dir = Path(output_dir) / f"{model_name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize data processor
    print("Loading and processing data...")
    processor = DataProcessor()
    
    try:
        # Load and preprocess data
        processor.load_data(data_path)
        processor.clean_data()
        
        # Add technical indicators
        processor.add_technical_indicators()
        
        # Prepare features and target
        X, y = processor.prepare_features_and_target(
            target_col='close',
            prediction_window=config.data.prediction_window
        )
        
        # Split data
        X_train, X_test, y_train, y_test = processor.train_test_split(
            X, y, 
            test_size=config.data.test_size,
            random_state=config.model.random_state
        )
        
        # Initialize and train model
        print("Training model...")
        predictor = StockPredictor()
        model = predictor.train(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=config.model.early_stopping_rounds
        )
        
        # Save model and artifacts
        print(f"Saving model and artifacts to {output_dir}")
        predictor.save_model(output_dir / "model.joblib")
        processor.save_processor(output_dir / "data_processor.joblib")
        
        # Evaluate model
        print("Evaluating model...")
        metrics = predictor.evaluate(X_test, y_test)
        print("\nModel Evaluation Metrics:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # Save metrics
        pd.DataFrame([metrics]).to_csv(output_dir / "evaluation_metrics.csv", index=False)
        
        print(f"\nTraining completed successfully! Model saved to {output_dir}")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
