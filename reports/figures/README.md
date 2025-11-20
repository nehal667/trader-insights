# 📊 Trader Behavior Insights  
### Junior Data Scientist Assignment  
**Author: Nehal Padalkar**

---

## 📌 Project Overview
This project analyzes **Hyperliquid trade data** together with the **Bitcoin Fear & Greed Index** to understand **how market sentiment affects trader performance**.

The goal is to:

- Clean and preprocess raw trades & sentiment  
- Merge datasets on daily sentiment  
- Perform Exploratory Data Analysis (EDA)  
- Visualize trader behavior patterns  
- Extract actionable insights  

---

## 📂 Project Structure



trader-insights/
│
├── data/
│ ├── hyperliquid_trades.csv # (Your downloaded trade data)
│ └── fear_greed.csv # (Fear & Greed index)
│
├── src/
│ ├── load_data.py
│ ├── preprocess.py
│ ├── analysis.py
│ └── modeling.py
│
├── reports/
│ └── figures/
│ ├── closedPnL_hist.png
│ ├── pnl_by_sentiment_box.png
│ ├── winrate_by_sentiment.png
│ └── daily_pnl_vs_sentiment.png
│
├── notebooks/
│ └── 01_analysis.ipynb # Full analysis notebook
│
└── requirements.txt