import pandas as pd
from pathlib import Path
import os

def clean_historical_data(input_path: str, output_path: str) -> None:
    """Clean and preprocess the historical stock data.
    
    Args:
        input_path: Path to the raw CSV file
        output_path: Path to save the cleaned CSV file
    """
    # Read the raw data
    with open(input_path, 'r') as f:
        lines = f.readlines()
    
    # Process the header
    header = lines[0].strip().split(',')
    
    # Process the data rows
    data = []
    for line in lines[1:]:
        # Skip empty lines
        if not line.strip():
            continue
            
        # Split the line and clean up values
        parts = line.strip().split(',')
        if len(parts) < 7:  # Not enough columns
            continue
            
        # Reconstruct the row
        row = {
            'timestamp': parts[0],
            'stock': parts[1],
            'open': parts[2],
            'high': parts[3],
            'low': parts[4],
            'close': parts[5],
            'ltp': parts[6],
            'volume': parts[7] if len(parts) > 7 else ''
        }
        data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Convert data types
    numeric_cols = ['open', 'high', 'low', 'close', 'ltp', 'volume']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Drop rows with missing values
    df = df.dropna()
    
    # Sort by stock and timestamp
    df = df.sort_values(['stock', 'timestamp'])
    
    # Save the cleaned data
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")

if __name__ == "__main__":
    # Define paths
    input_path = "/Users/adhilabubacker/Projects/ai-projects/tradify-stock/historical_data_20251211_163332.csv"
    output_path = "/Users/adhilabubacker/Projects/ai-projects/tradify-stock/data/processed/cleaned_stock_data.csv"
    
    # Clean the data
    clean_historical_data(input_path, output_path)
