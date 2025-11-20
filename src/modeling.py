# src/modeling.py
"""
Small modeling script: logistic regression to predict profitable trade.
Run:
    python src/modeling.py
It will save a small text summary of metrics in reports/figures/
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from src.load_data import load_trades, load_sentiment
from src.preprocess import preprocess_trades, preprocess_sentiment


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "reports" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    trades = load_trades(DATA_DIR / "hyperliquid_trades.csv")
    sent = load_sentiment(DATA_DIR / "fear_greed.csv")
    trades = preprocess_trades(trades)
    sent = preprocess_sentiment(sent)

    # prepare merge
    if 'date' in sent.columns:
        sent_daily = sent.groupby('date').agg(sentiment_score=('sentiment_score','mean')).reset_index()
    else:
        sent_daily = pd.DataFrame(columns=['date','sentiment_score'])
    if 'trade_date' not in trades.columns:
        print("[modeling] No trade_date column, cannot run model.")
        return
    df = trades.merge(sent_daily, left_on='trade_date', right_on='date', how='left')

    # Choose features that likely exist
    features = []
    for c in ['price','size','leverage','sentiment_score']:
        if c in df.columns:
            features.append(c)
    if 'side' in df.columns:
        df['side_buy'] = df['side'].str.lower().eq('buy').astype(int)
        features.append('side_buy')

    if not features:
        print("[modeling] No usable features found:", df.columns.tolist())
        return
    # target
    if 'profitable' not in df.columns:
        print("[modeling] No profitable column (target) found.")
        return

    df_model = df.dropna(subset=features + ['profitable'])
    X = df_model[features].astype(float)
    y = df_model['profitable'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_s, y_train)
    preds = clf.predict(X_test_s)
    proba = clf.predict_proba(X_test_s)[:,1]

    report = classification_report(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    print(report)
    print("ROC AUC:", auc)

    # save results
    with open(OUT_DIR / "model_report.txt", "w") as f:
        f.write("Features used: " + ", ".join(features) + "\n\n")
        f.write(report + "\n")
        f.write("ROC AUC: " + str(auc) + "\n")
    print(f"[modeling] Model report saved to {OUT_DIR / 'model_report.txt'}")

if __name__ == "__main__":
    main()
