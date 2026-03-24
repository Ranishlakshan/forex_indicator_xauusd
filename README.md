# Forex Candlestick Pattern Prediction

This Python script connects to MetaTrader 5 (MT5) platform, fetches historical data for major currency pairs, analyzes candlestick patterns using TA-Lib, and uses an LSTM neural network to predict the direction of the next candle (UP or DOWN).

## Requirements

- MetaTrader 5 installed and running
- Python 3.7+
- Dependencies listed in requirements.txt

## Installation

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Ensure MT5 is running on your machine.

## Usage

Run the script:
```
python main.py
```

This will train models (if not already trained) and predict the next candle direction for each pair.

For live testing (continuous predictions on new candles):
```
python main.py live
```

This mode checks for new hourly candles every minute and prints predictions when a new candle forms. Ensure models are trained first by running without 'live'.

## Notes

- Models are saved as .h5 files and scalers as .pkl files for each symbol to avoid retraining.
- For "super accuracy", the LSTM model is used with dropout for regularization.
- Predictions are binary: UP if next close > current close, DOWN otherwise.