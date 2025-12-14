# Tradify Stock Prediction

A machine learning project for predicting stock price movements using XGBoost, specifically designed for high-frequency trading data.

## Features

- **Data Processing**: Clean and preprocess high-frequency stock data
- **Feature Engineering**: Technical indicators, lagged features, and time-based features
- **Model Training**: XGBoost-based classifier for predicting price movements
- **Walk-Forward Validation**: Time-series aware cross-validation
- **Model Evaluation**: Comprehensive metrics and visualizations

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/tradify-stock.git
   cd tradify-stock
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

```
tradify-stock/
├── data/                   # Data directory
│   ├── raw/                # Raw data files
│   ├── processed/          # Processed data
│   └── features/           # Extracted features
├── models/                 # Trained models and artifacts
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code
│   ├── config.py           # Configuration settings
│   ├── preprocessing/      # Data preprocessing modules
│   ├── models/             # Model training and evaluation
│   └── utils/              # Utility functions
├── tests/                  # Unit tests
├── .gitignore
├── requirements.txt        # Python dependencies
└── README.md
```

## Usage

### Data Preparation

Prepare your stock data in CSV format with the following columns:
- `timestamp`: Datetime of the observation
- `open`: Opening price
- `high`: Highest price during the interval
- `low`: Lowest price during the interval
- `close`: Closing price
- `volume`: Trading volume
- `stock`: Stock symbol (optional)

### Training the Model

To train the model, run:

```bash
python -m src.train --data /path/to/your/data.csv --output-dir models --model-name my_stock_model

# python -m src.train --data historical_data_20251211_163332.csv --output-dir models --model-name stock_predictor
```

Arguments:
- `--data`: Path to the input CSV file (required)
- `--output-dir`: Directory to save the trained model and artifacts (default: 'models')
- `--model-name`: Name for the saved model files (default: 'stock_predictor')
- `--test-size`: Proportion of data to use for testing (default: 0.2)
- `--val-size`: Proportion of training data to use for validation (default: 0.1)
- `--random-state`: Random seed for reproducibility (default: 42)
- `--early-stopping-rounds`: Number of rounds to wait before early stopping (default: 50)

### Model Evaluation

After training, the following artifacts will be saved in the output directory:
- `model.joblib`: The trained XGBoost model
- `data_processor.joblib`: The data processor with feature engineering logic
- `test_metrics.json`: Evaluation metrics on the test set
- `feature_importance.png`: Plot of feature importances
- `learning_curves.png`: Learning curves from training
- `config.json`: Configuration used for training

## Model Architecture

The model uses the following features:

1. **Price and Volume**: Raw OHLCV data
2. **Technical Indicators**:
   - RSI (Relative Strength Index)
   - EMA (Exponential Moving Averages)
   - MACD (Moving Average Convergence Divergence)
   - ATR (Average True Range)
   - Bollinger Bands
3. **Lagged Features**: Past values of prices and indicators
4. **Time-based Features**: Hour, minute, day of week, etc.

## Performance Metrics

The model is evaluated using the following metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Log Loss

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- XGBoost: https://xgboost.ai/
- pandas-ta: https://github.com/twopirllc/pandas-ta
- scikit-learn: https://scikit-learn.org/
