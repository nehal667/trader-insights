# src/analysis.py
"""
Exploratory analysis script.
Run from project root:
    python src/analysis.py
It will:
 - load data from ../data/
 - preprocess
 - merge daily sentiment to trades
 - produce a few plots saved in reports/figures/
"""
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.load_data import load_trades, load_sentiment
from src.preprocess import preprocess_trades, preprocess_sentiment


sns.set(style="darkgrid", rc={"figure.figsize": (10, 5)})

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def main():
    trades_path = DATA_DIR / "hyperliquid_trades.csv"
    sent_path   = DATA_DIR / "fear_greed.csv"

    trades = load_trades(trades_path)
    sent = load_sentiment(sent_path)

    trades = preprocess_trades(trades)
    sent = preprocess_sentiment(sent)

    # aggregate sentiment by date (mean score and modal label)
    if 'date' in sent.columns:
        sent_daily = sent.groupby('date').agg(
            sentiment_score=('sentiment_score', 'mean'),
            sentiment_mode=('sentiment', lambda x: x.mode().iloc[0] if len(x)>0 else pd.NA)
        ).reset_index()
    else:
        sent_daily = pd.DataFrame(columns=['date','sentiment_score','sentiment_mode'])
    # merge trades with daily sentiment
    if 'trade_date' not in trades.columns:
        print("[analysis] No trade_date column; cannot merge. Exiting.")
        return
    df = trades.merge(sent_daily, left_on='trade_date', right_on='date', how='left')

    print("[analysis] Merged shape:", df.shape)
    print(df[['trade_date','sentiment_score','sentiment_mode']].head())

    # Basic stats
    if 'closedPnL' in df.columns:
        print("ClosedPnL summary:")
        print(df['closedPnL'].describe())

        # Save histogram of closedPnL
        plt.figure(figsize=(8,4))
        sns.histplot(df['closedPnL'].dropna(), bins=80)
        plt.title("Distribution of closedPnL")
        plt.xlabel("closedPnL")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "closedPnL_hist.png")
        plt.close()
    # Boxplot of PnL by sentiment_mode (if available)
    if 'sentiment_mode' in df.columns and not df['sentiment_mode'].isna().all():
        plt.figure(figsize=(8,5))
        sns.boxplot(x='sentiment_mode', y='closedPnL', data=df)
        plt.title("closedPnL by sentiment category (daily mode)")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "pnl_by_sentiment_box.png")
        plt.close()

    # Win rate by sentiment category
    if 'profitable' in df.columns and 'sentiment_mode' in df.columns:
        grouped = df.groupby('sentiment_mode').agg(
            win_rate=('profitable', lambda x: x.mean() if len(x)>0 else 0),
            avg_pnl=('closedPnL', 'mean'),
            count=('profitable','size')
        ).reset_index().sort_values('count', ascending=False)
        print("\nWin-rate by sentiment:\n", grouped)
        # bar plot
        plt.figure(figsize=(8,4))
        sns.barplot(x='sentiment_mode', y='win_rate', data=grouped)
        plt.title("Win-rate by sentiment")
        plt.ylabel("Win rate (proportion)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "winrate_by_sentiment.png")
        plt.close()

    # Time series: daily mean PnL and sentiment_score (if trade time exists)
    if 'time' in df.columns:
        daily = df.groupby('trade_date').agg(
            mean_pnl=('closedPnL','mean'),
            median_pnl=('closedPnL','median'),
            sentiment_score=('sentiment_score','first'),
            trades_count=('closedPnL','size')
        ).reset_index().sort_values('trade_date')
        # plot mean_pnl and sentiment_score on two y-axes
        fig, ax1 = plt.subplots(figsize=(10,4))
        ax2 = ax1.twinx()
        ax1.plot(daily['trade_date'], daily['mean_pnl'], label='mean_pnl')
        ax2.plot(daily['trade_date'], daily['sentiment_score'], label='sentiment', linestyle='--')
        ax1.set_xlabel("date")
        ax1.set_ylabel("mean pnl")
        ax2.set_ylabel("sentiment score")
        plt.title("Daily mean PnL vs Sentiment score")
        fig.autofmt_xdate()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "daily_pnl_vs_sentiment.png")
        plt.close()

    print(f"[analysis] Figures saved to {FIG_DIR.resolve()}")

if __name__ == "__main__":
    main()
