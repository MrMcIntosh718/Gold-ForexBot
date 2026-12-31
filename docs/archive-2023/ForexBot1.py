import requests
import time
import pandas as pd
import numpy as np
from talib import abstract

def trade_forex(price_data, strategy, risk_percentage):
    position = None
    if strategy == 'Moving Average Crossover':
        position = moving_average_crossover(price_data)
    elif strategy == 'Ichimoku Kinko Hyo':
        position = ichimoku_kinko_hyo(price_data)
    elif strategy == 'Bollinger Bands':
        position = bollinger_bands(price_data)
    elif strategy == 'MACD':
        position = macd(price_data)
    elif strategy == 'Fibonacci retracements':
        position = fibonacci_retracements(price_data)
    elif strategy == 'Stochastic Oscillator':
        position = stochastic_oscillator(price_data)
    elif strategy == 'Candlestick patterns':
        position = candlestick_patterns(price_data)
    else:
        print('Invalid strategy')
        return
    
    stop_loss, take_profit = manage_risk(price_data, risk_percentage, position)
    print('Executing trade with strategy:', strategy)
    print('Position:', position)
    print('Stop Loss:', stop_loss)
    print('Take Profit:', take_profit)

def moving_average_crossover(price_data):
    close = price_data['Close']
    fast_window = 20
    slow_window = 50
    fast_mean = close.rolling(window=fast_window).mean()
    slow_mean = close.rolling(window=slow_window).mean()
    position = 'Long' if fast_mean[-1] > slow_mean[-1] else 'Short'
    return position

def ichimoku_kinko_hyo(price_data):
    # Calculate the Ichimoku Kinko Hyo technical indicators
    conversion_line = (price_data['high'] + price_data['low']) / 2
    base_line = (price_data['high'].rolling(window=9).max() + price_data['low'].rolling(window=9).min()) / 2
    leading_span_A = (conversion_line + base_line) / 2
    leading_span_B = (price_data['high'].rolling(window=26).max() + price_data['low'].rolling(window=26).min()) / 2
    
    # Check if the price is above/below the cloud
    cloud_top = leading_span_A.rolling(window=26).max()
    cloud_bottom = leading_span_B.rolling(window=26).min()
    if price_data['close'][-1] > cloud_top[-1]:
        position = "Buy"
    elif price_data['close'][-1] < cloud_bottom[-1]:
        position = "Sell"
    else:
        position = "Hold"
        
    return position


def bollinger_bands(price_data):
    close = price_data['Close']
    window = 20
    mean = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper_band = mean + 2 * std
    lower_band = mean - 2 * std
    position = 'Long' if close[-1] > upper_band[-1] else 'Short'
    return position

def macd(price_data):
    # Calculate the 26-day exponential moving average (EMA) of the closing prices
    ema_26 = price_data['Close'].ewm(span=26).mean()
    
    # Calculate the 12-day exponential moving average (EMA) of the closing prices
    ema_12 = price_data['Close'].ewm(span=12).mean()
    
    # Calculate the MACD line
    macd_line = ema_12 - ema_26
    
    # Calculate the 9-day exponential moving average of the MACD line
    signal_line = macd_line.ewm(span=9).mean()
    
    # Calculate the MACD histogram
    macd_histogram = macd_line - signal_line
    
    # Determine the trading position based on the MACD and signal line values
    if macd_line > signal_line:
        position = "Buy"
    else:
        position = "Sell"
    
    return position


def fibonacci_retracements(price_data):
    # Define the high and low values for the price data
    high = max(price_data)
    low = min(price_data)

    # Calculate the differences between the high and low values
    diff = high - low

    # Define the Fibonacci ratios to be used in the retracements
    ratios = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]

    # Create a list to hold the retracement levels
    retracements = []

    # Calculate the retracement levels
    for ratio in ratios:
        retracement = low + (diff * ratio)
        retracements.append(retracement)

    # Return the retracement levels
    return retracements


def stochastic_oscillator(price_data):
    # Create a new dataframe to store the results
    results = pd.DataFrame(index=price_data.index)
    
    # Calculate the 14-day high and low values
    high_14 = price_data['high'].rolling(window=14).max()
    low_14 = price_data['low'].rolling(window=14).min()
    
    # Calculate the stochastic oscillator
    results['%K'] = 100 * (price_data['close'] - low_14) / (high_14 - low_14)
    results['%D'] = results['%K'].rolling(window=3).mean()
    
    # Return the results
    return results

import ta

def candlestick_patterns(price_data):
    df = ta.add_all_ta_features(price_data, open="Open", high="High", low="Low", close="Close", volume="Volume")
    return df['candlestick_pattern_' + df['candlestick_bearish'].astype(int).astype(str)]


def manage_risk(price_data, risk_percentage, position):
    atr = abstract.ATR(price_data)['ATR']
    entry_price = price_data[-1]
    stop_loss = entry_price - (atr * risk_percentage)
    if position == "long" and price_data[-1] < stop_loss:
        position = "exit"
    elif position == "short" and price_data[-1] > stop_loss:
        position = "exit"
    return position
