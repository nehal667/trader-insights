# src/preprocess.py
"""
Preprocess trades and sentiment for this assignment.
This version is tailored for the Hyperliquid export you have:
- Handles 'Timestamp IST' (day-first dd-mm-yyyy HH:MM)
- Handles numeric 'Timestamp' (epoch ms or s)
- Maps Execution Price, Size Tokens, Closed PnL, etc.
"""
import pandas as pd
import numpy as np

def _find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _parse_epoch_series(s: pd.Series) -> pd.Series:
    # s may be float/int strings in seconds or milliseconds
    s_numeric = pd.to_numeric(s, errors='coerce')
    if s_numeric.isna().all():
        return pd.Series([pd.NaT]*len(s), index=s.index)
    max_val = s_numeric.max()
    # heuristics: if > 1e12 treat as ms, else if >1e9 treat as s
    unit = 'ms' if max_val > 1e12 else ('s' if max_val > 1e9 else None)
    if unit:
        return pd.to_datetime(s_numeric, unit=unit, errors='coerce')
    # fallback: try to parse as string datetime
    return pd.to_datetime(s, errors='coerce')

def preprocess_trades(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- TIMESTAMP handling ---
    # Try more specific column names first (your file)
    if 'Timestamp IST' in df.columns:
        # strings like "02-12-2024 22:50" -> dayfirst=True
        df['time'] = pd.to_datetime(df['Timestamp IST'], dayfirst=True, errors='coerce')
    elif 'Timestamp' in df.columns:
        # numeric epoch-like column (may be ms). Try numeric conversion
        df['time'] = _parse_epoch_series(df['Timestamp'])
        # if parse failed, try as string parse (fallback)
        if df['time'].isna().all():
            df['time'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    else:
        # general search
        ts_col = _find_column(df, ['time','timestamp','date','Date','created_at','createdAt','datetime','trade_time','executed_at'])
        if ts_col:
            df['time'] = pd.to_datetime(df[ts_col], errors='coerce')
        else:
            print("[preprocess_trades] WARNING: No timestamp column found. Columns:", df.columns.tolist())

    # --- PRICE ---
    if 'Execution Price' in df.columns:
        df['price'] = pd.to_numeric(df['Execution Price'], errors='coerce')
    else:
        price_col = _find_column(df, ['execution price','execution_price','price','Price','EXECUTED_PRICE','avgPrice'])
        if price_col:
            df['price'] = pd.to_numeric(df[price_col], errors='coerce')

    # --- SIZE ---
    if 'Size Tokens' in df.columns:
        df['size'] = pd.to_numeric(df['Size Tokens'], errors='coerce')
    elif 'Size USD' in df.columns and 'Size Tokens' not in df.columns:
        # keep size as tokens if available else use USD size as fallback
        df['size'] = pd.to_numeric(df['Size USD'], errors='coerce')
    else:
        size_col = _find_column(df, ['size','quantity','qty','amount','volume'])
        if size_col:
            df['size'] = pd.to_numeric(df[size_col], errors='coerce')

    # --- PnL ---
    if 'Closed PnL' in df.columns:
        df['closedPnL'] = pd.to_numeric(df['Closed PnL'], errors='coerce')
    else:
        pnl_col = _find_column(df, ['closedPnL','pnl','PnL','profit','closed_pnl','realizedPnl'])
        if pnl_col:
            df['closedPnL'] = pd.to_numeric(df[pnl_col], errors='coerce')

    # --- LEVERAGE ---
    lev_col = _find_column(df, ['leverage','leaverge','lev'])
    if lev_col:
        df['leverage'] = pd.to_numeric(df[lev_col], errors='coerce')

    # --- SIDE ---
    if 'Side' in df.columns:
        df['side'] = df['Side'].astype(str)
    else:
        side_col = _find_column(df, ['side','Side','position_side','side_type'])
        if side_col:
            df['side'] = df[side_col].astype(str)

    # --- PROFIT FLAG ---
    if 'closedPnL' in df.columns:
        df['profitable'] = df['closedPnL'] > 0

    # --- TRADE DATE for merging to daily sentiment ---
    if 'time' in df.columns:
        # if time parsed successfully, create date
        df['trade_date'] = df['time'].dt.date
    else:
        # no time column parsed
        pass

    return df


def preprocess_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # your sentiment file has columns: timestamp, value, classification, date
    # prefer 'date' column (already YYYY-MM-DD)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.date
    else:
        date_col = _find_column(df, ['date','Date','timestamp','time'])
        if date_col:
            df['date'] = pd.to_datetime(df[date_col], errors='coerce').dt.date

    # classification -> sentiment (text)
    if 'classification' in df.columns:
        df['sentiment_raw'] = df['classification'].astype(str)
        df['sentiment'] = df['sentiment_raw'].str.lower().str.strip()
    else:
        label_col = _find_column(df, ['sentiment','Sentiment','Classification','classification','label'])
        if label_col:
            df['sentiment_raw'] = df[label_col].astype(str)
            df['sentiment'] = df['sentiment_raw'].str.lower().str.strip()

    # numeric score from 'value' column
    if 'value' in df.columns:
        df['sentiment_score'] = pd.to_numeric(df['value'], errors='coerce')
    else:
        # fallback mapping for textual sentiment
        mapping = {
            'extreme fear': -2,
            'fear': -1,
            'neutral': 0,
            'greed': 1,
            'extreme greed': 2
        }
        if 'sentiment' in df.columns:
            df['sentiment_score'] = df['sentiment'].map(mapping).fillna(0)
        else:
            df['sentiment_score'] = np.nan

    return df
