'''
Problem Statement:

You will have to work with two primary datasets:
1. Bitcoin Market Sentiment Dataset
o Columns: Date, Classification (Fear/Greed
2. Historical Trader Data from Hyperliquid
o Columns include: account, symbol, execution price, size, side, time, 
start position, event, closedPnL, leverage, etc.
Your objective is to explore the relationship between trader performance and market 
sentiment, uncover hidden patterns, and deliver insights that can drive smarter trading 
strategies.

'''




"""
Bitcoin Market Sentiment vs. Trader Performance Analysis

Objective: Uncover relationship between Fear/Greed sentiment and trader
           performance on Hyperliquid. Drive actionable trading strategies.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


# 1. LOAD & CLEAN

def load_and_clean():
    # --- Fear/Greed Index ---
    fg = pd.read_csv("fear_greed_index.csv", parse_dates=["date"])
    fg = fg[["date", "value", "classification"]].rename(
        columns={"value": "fg_value", "classification": "sentiment"}
    )

    # Ordered sentiment scale (used for correlation)
    sentiment_order = {
        "Extreme Fear": 1,
        "Fear": 2,
        "Neutral": 3,
        "Greed": 4,
        "Extreme Greed": 5,
    }
    fg["sentiment_score"] = fg["sentiment"].map(sentiment_order)

    # Trader Data 
    tr = pd.read_csv("historical_data.csv")

    # Parse date from "Timestamp IST" 
    tr["date"] = pd.to_datetime(
        tr["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce"
    ).dt.normalize()

    # Drop rows with unparseable dates
    tr.dropna(subset=["date"], inplace=True)

    # Numeric coerce
    tr["Closed PnL"] = pd.to_numeric(tr["Closed PnL"], errors="coerce").fillna(0)
    tr["Fee"] = pd.to_numeric(tr["Fee"], errors="coerce").fillna(0)
    tr["Size USD"] = pd.to_numeric(tr["Size USD"], errors="coerce").fillna(0)

    # Net PnL (subtract fees — real profitability)
    tr["net_pnl"] = tr["Closed PnL"] - tr["Fee"]

    # Win flag: trade is a winner if closed PnL > 0
    tr["is_win"] = (tr["Closed PnL"] > 0).astype(int)

    # Merge on date
    merged = tr.merge(fg, on="date", how="inner")
    print(f"Merged rows: {len(merged):,}  |  Date range: {merged['date'].min().date()} → {merged['date'].max().date()}")
    print(f"Unique traders: {merged['Account'].nunique()}  |  Unique sentiments: {merged['sentiment'].unique()}")
    return merged, fg, tr


# 2. SENTIMENT-LEVEL AGGREGATIONS

def sentiment_performance(merged: pd.DataFrame) -> pd.DataFrame:
    sentiment_order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

    agg = (
        merged.groupby("sentiment")
        .agg(
            total_net_pnl=("net_pnl", "sum"),
            mean_net_pnl=("net_pnl", "mean"),
            median_net_pnl=("net_pnl", "median"),
            win_rate=("is_win", "mean"),
            trade_count=("net_pnl", "count"),
            total_volume_usd=("Size USD", "sum"),
            avg_fg_value=("fg_value", "mean"),
        )
        .reindex(sentiment_order)
        .round(3)
    )

    agg["win_rate_pct"] = (agg["win_rate"] * 100).round(2)
    return agg


# 3. TRADER-LEVEL PROFILES BY SENTIMENT

def trader_sentiment_profile(merged: pd.DataFrame) -> pd.DataFrame:
    profile = (
        merged.groupby(["Account", "sentiment"])
        .agg(
            net_pnl=("net_pnl", "sum"),
            win_rate=("is_win", "mean"),
            trade_count=("net_pnl", "count"),
        )
        .reset_index()
    )
    return profile



# 4. CONTRARIAN SIGNAL DETECTION


def contrarian_analysis(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Contrarian hypothesis: Best profits when trading AGAINST crowd sentiment.
    Extreme Fear  → best time to BUY (crowd panics, smart money accumulates)
    Extreme Greed → best time to SELL (crowd euphoric, smart money exits)
    """
    buy_trades = merged[merged["Direction"] == "Buy"]
    sell_trades = merged[merged["Direction"] == "Sell"]

    buy_by_sentiment = (
        buy_trades.groupby("sentiment")["net_pnl"]
        .agg(["mean", "median", "count"])
        .rename(columns={"mean": "buy_mean_pnl", "median": "buy_median_pnl", "count": "buy_count"})
    )

    sell_by_sentiment = (
        sell_trades.groupby("sentiment")["net_pnl"]
        .agg(["mean", "median", "count"])
        .rename(columns={"mean": "sell_mean_pnl", "median": "sell_median_pnl", "count": "sell_count"})
    )

    contrarian = buy_by_sentiment.join(sell_by_sentiment, how="outer").round(3)
    return contrarian



# 5. STATISTICAL SIGNIFICANCE

def stat_tests(merged: pd.DataFrame):
    groups = [
        grp["net_pnl"].values
        for _, grp in merged.groupby("sentiment")
        if len(grp) >= 30
    ]
    f_stat, p_value = stats.f_oneway(*groups)

    # Spearman correlation: sentiment score vs net PnL
    rho, p_rho = stats.spearmanr(merged["sentiment_score"], merged["net_pnl"])

    print(f"\n[ANOVA] F={f_stat:.2f}, p={p_value:.4f} → {'SIGNIFICANT' if p_value < 0.05 else 'not significant'}")
    print(f"[Spearman] ρ={rho:.4f}, p={p_rho:.4f} → {'SIGNIFICANT' if p_rho < 0.05 else 'not significant'}")
    return f_stat, p_value, rho, p_rho

# 6. TOP TRADER ANALYSIS

def top_trader_sentiment_bias(merged: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Identify which sentiment regimes top traders exploit most."""
    trader_totals = (
        merged.groupby("Account")["net_pnl"]
        .sum()
        .nlargest(top_n)
    )
    top_accounts = trader_totals.index.tolist()

    top_df = merged[merged["Account"].isin(top_accounts)]
    bias = (
        top_df.groupby(["Account", "sentiment"])["net_pnl"]
        .sum()
        .unstack(fill_value=0)
        .round(2)
    )
    return bias



def main():
    print("=" * 60)
    print("  SENTIMENT vs. TRADER PERFORMANCE ANALYSIS")
    print("=" * 60)

    merged, fg, tr = load_and_clean()

    # ── Sentiment-level performance ──
    sent_perf = sentiment_performance(merged)
    print("\n[1] SENTIMENT-LEVEL PERFORMANCE")
    print(sent_perf[["trade_count", "win_rate_pct", "mean_net_pnl", "median_net_pnl", "total_net_pnl"]])

    # ── Statistical tests ──
    print("\n[2] STATISTICAL SIGNIFICANCE")
    stat_tests(merged)

    # ── Contrarian analysis ──
    contrarian = contrarian_analysis(merged)
    print("\n[3] CONTRARIAN SIGNAL (Buy vs Sell PnL by Sentiment)")
    print(contrarian)

    # ── Top trader sentiment bias ──
    top_bias = top_trader_sentiment_bias(merged, top_n=5)
    print("\n[4] TOP 5 TRADERS — NET PnL BY SENTIMENT")
    print(top_bias)

    # ── Key insights ──
    print("\n" + "=" * 60)
    print("  KEY INSIGHTS")
    print("=" * 60)

    best_sentiment = sent_perf["win_rate_pct"].idxmax()
    worst_sentiment = sent_perf["win_rate_pct"].idxmin()
    best_pnl_sentiment = sent_perf["mean_net_pnl"].idxmax()

    print(f"  • Highest win rate:     {best_sentiment} ({sent_perf.loc[best_sentiment, 'win_rate_pct']:.1f}%)")
    print(f"  • Lowest win rate:      {worst_sentiment} ({sent_perf.loc[worst_sentiment, 'win_rate_pct']:.1f}%)")
    print(f"  • Highest mean PnL:     {best_pnl_sentiment} (${sent_perf.loc[best_pnl_sentiment, 'mean_net_pnl']:.2f})")
    print(f"  • Total trades analyzed: {len(merged):,}")
    print(f"  • Total net PnL across all:  ${merged['net_pnl'].sum():,.2f}")

    
    


if __name__ == "__main__":
    main()
