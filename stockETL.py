"""
Stock Auto-ETL & Indicator Visualizer
- Downloads OHLC data, computes SMA/EMA/RSI, and plots
Usage:
  python 04_stock_etl.py AAPL 2022-01-01 2025-10-20
Dependencies: yfinance, pandas, numpy, matplotlib
"""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, yfinance as yf

def rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    down = -delta.clip(upper=0).ewm(alpha=1/period, adjust=False).mean()
    rs = up / (down + 1e-9)
    return 100 - (100 / (1 + rs))

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__); sys.exit(0)
    ticker, start, end = sys.argv[1:4]
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty: raise SystemExit("No data.")
    df['SMA50'] = df['Close'].rolling(50).mean()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['RSI14'] = rsi(df['Close'])
    fig = plt.figure()
    df[['Close','SMA50','EMA20']].plot()
    plt.title(f"{ticker} Price with Indicators")
    plt.figure()
    df['RSI14'].plot()
    plt.axhline(30); plt.axhline(70)
    plt.title("RSI(14)")
    plt.show()
