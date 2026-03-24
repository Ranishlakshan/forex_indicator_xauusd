import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import os
import pickle

# List of major currency pairs + XAUUSD
#symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD', 'XAUUSD']
symbols = ['XAUUSD']
# MT5 connection
def connect_mt5():
    if not mt5.initialize():
        print("initialize() failed")
        mt5.shutdown()
        return False
    return True

# Fetch historical data
def fetch_data(symbol, timeframe=mt5.TIMEFRAME_H1, n_candles=10000):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_candles)
    if rates is None:
        print(f"Failed to get rates for {symbol}")
        return None
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    return df[['open', 'high', 'low', 'close', 'tick_volume']]

# Add candlestick patterns as features (simple implementations)
def add_patterns(df):
    # Doji: body is very small compared to range
    body = abs(df['close'] - df['open'])
    range_ = df['high'] - df['low']
    df['doji'] = (body / range_ < 0.1).astype(int)
    
    # Hammer: small body, long lower wick, no upper wick
    upper_wick = df['high'] - df[['open', 'close']].max(axis=1)
    lower_wick = df[['open', 'close']].min(axis=1) - df['low']
    df['hammer'] = ((body / range_ < 0.3) & (lower_wick > 2 * body) & (upper_wick < 0.1 * range_)).astype(int)
    
    # Shooting Star: small body, long upper wick, no lower wick
    df['shooting_star'] = ((body / range_ < 0.3) & (upper_wick > 2 * body) & (lower_wick < 0.1 * range_)).astype(int)
    
    # Bullish Engulfing: current candle engulfs previous
    prev_body = body.shift(1)
    prev_high = df['high'].shift(1)
    prev_low = df['low'].shift(1)
    df['bullish_engulfing'] = ((df['close'] > df['open']) & (df['open'] < prev_low) & (df['close'] > prev_high)).astype(int)
    
    # Bearish Engulfing: similar but bearish
    df['bearish_engulfing'] = ((df['close'] < df['open']) & (df['open'] > prev_high) & (df['close'] < prev_low)).astype(int)
    
    return df

# Prepare data for LSTM
def prepare_data(df, lookback=60):
    # Target: 1 if next close > current close, else 0
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    df.dropna(inplace=True)
    
    # Features: close, volume, patterns
    features = ['close', 'tick_volume', 'doji', 'hammer', 'shooting_star', 'bullish_engulfing', 'bearish_engulfing']
    data = df[features].values
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(lookback, len(data_scaled)):
        X.append(data_scaled[i-lookback:i])
        y.append(df['target'].iloc[i])
    
    return np.array(X), np.array(y), scaler

# Build LSTM model
def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Train model
def train_model(X, y, symbol, scaler):
    model = build_model((X.shape[1], X.shape[2]))
    model.fit(X, y, epochs=10, batch_size=32, validation_split=0.1, verbose=0)
    model.save(f'{symbol}_model.h5')
    with open(f'{symbol}_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    return model

# Predict next direction and confidence
def predict_next(df, model, scaler, lookback=60):
    features = ['close', 'tick_volume', 'doji', 'hammer', 'shooting_star', 'bullish_engulfing', 'bearish_engulfing']
    data = df[features].values[-lookback:]
    data_scaled = scaler.transform(data)
    X_pred = np.array([data_scaled])
    pred = model.predict(X_pred)[0][0]

    prob_up = float(pred)
    prob_down = 1.0 - prob_up

    if prob_up >= prob_down:
        direction = 'UP'
        confidence = prob_up * 100
    else:
        direction = 'DOWN'
        confidence = prob_down * 100

    return direction, round(confidence, 2)

def main():
    if not connect_mt5():
        return
    
    predictions = {}
    for symbol in symbols:
        df = fetch_data(symbol)
        if df is None:
            continue
        df = add_patterns(df)
        
        X, y, scaler = prepare_data(df)
        
        model_path = f'{symbol}_model.h5'
        scaler_path = f'{symbol}_scaler.pkl'
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = tf.keras.models.load_model(model_path)
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        else:
            model = train_model(X, y, symbol, scaler)
        
direction, confidence = predict_next(df, model, scaler)
        predictions[symbol] = (direction, confidence)

    print("Predictions for next candle direction:")
    for sym, (dir, conf) in predictions.items():
        print(f"{sym}: {dir} ({conf}%)")
    
    mt5.shutdown()

def live_test():
    if not connect_mt5():
        return
    
    print("Starting live prediction mode. Press Ctrl+C to stop.")
    import time
    
    # Load models and scalers
    models = {}
    scalers = {}
    for symbol in symbols:
        model_path = f'{symbol}_model.h5'
        scaler_path = f'{symbol}_scaler.pkl'
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            models[symbol] = tf.keras.models.load_model(model_path)
            with open(scaler_path, 'rb') as f:
                scalers[symbol] = pickle.load(f)
        else:
            print(f"Model for {symbol} not found. Run main() first to train.")
            return
    
    last_time = {}
    while True:
        for symbol in symbols:
            # Get the latest candle
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 1)
            if rates is None or len(rates) == 0:
                continue
            current_time = rates[0]['time']
            if symbol not in last_time or last_time[symbol] != current_time:
                # New candle, fetch data and predict
                df = fetch_data(symbol, n_candles=1000)  # Smaller for speed
                if df is None:
                    continue
                df = add_patterns(df)
                
                direction, confidence = predict_next(df, models[symbol], scalers[symbol])
                print(f"Live prediction for {symbol}: {direction} ({confidence}%)")
                last_time[symbol] = current_time
        time.sleep(60)  # Check every minute

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'live':
        live_test()
    else:
        main()