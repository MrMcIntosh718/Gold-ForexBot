import pandas as pd
import numpy as np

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
    else:
        print('Invalid strategy')
        return

    print('Executing trade with strategy:', strategy)
    print('Position:', position)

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
    conversion_line = (price_data['High'] + price_data['Low']) / 2
    base_line = (price_data['High'].rolling(window=9).max() + price_data['Low'].rolling(window=9).min()) / 2
    leading_span_A = (conversion_line + base_line) / 2
    leading_span_B = (price_data['High'].rolling(window=26).max() + price_data['Low'].rolling(window=26).min()) / 2
    
    # Check if the price is above/below the cloud
    cloud_top = leading_span_A.rolling(window=26).max()
    cloud_bottom = leading_span_B.rolling(window=26).min()
    if price_data['Close'][-1] > cloud_top[-1]:
        position = "Buy"
    elif price_data['Close'][-1] < cloud_bottom[-1]:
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
    ema_26 = price_data['Close'].ewm(span=26

# Calculate the 12-day exponential moving average (EMA) of the closing prices
ema_12 = price_data['Close'].ewm(span=12).mean()

# Calculate the MACD line by subtracting the 26-day EMA from the 12-day EMA
macd_line = ema_12 - ema_26

# Calculate the 9-day EMA of the MACD line to obtain the signal line
signal_line = macd_line.ewm(span=9).mean()

# Check if the MACD line is above/below the signal line to determine the position
if macd_line[-1] > signal_line[-1]:
    position = "Buy"
elif macd_line[-1] < signal_line[-1]:
    position = "Sell"
else:
    position = "Hold"

return position
