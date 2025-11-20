# src/load_data.py
"""
Load CSV datasets for trades and Fear&Greed.
Usage:
    from load_data import load_trades, load_sentiment
"""
import pandas as pd
from pathlib import Path

def load_trades(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Trades file not found: {path}")
    # Try reading with common options
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, sep=';', engine='python', encoding='utf-8', error_bad_lines=False)
    print(f"[load_trades] Loaded trades: {df.shape} from {path.name}")
    return df

def load_sentiment(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sentiment file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, sep=';', engine='python', encoding='utf-8', error_bad_lines=False)
    print(f"[load_sentiment] Loaded sentiment: {df.shape} from {path.name}")
    return df

if __name__ == "__main__":
    # quick test (adjust filenames if different)
    trades = load_trades("../data/hyperliquid_trades.csv")
    sent = load_sentiment("../data/fear_greed.csv")
    print(trades.head(2).to_string())
    print(sent.head(2).to_string())
