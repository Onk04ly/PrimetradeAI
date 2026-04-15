# Bitcoin Market Sentiment vs. Trader Performance Analysis

> Explore relationship between Fear/Greed sentiment and Hyperliquid trader performance. Uncover hidden patterns. Drive smarter trading strategies.

---

## Problem Statement

**Two datasets. One question:**

> *Does market sentiment (Fear vs. Greed) influence how profitably traders perform on Hyperliquid?*

Secondary questions:
- Do traders win more often during Fear or Greed regimes?
- Do top traders exploit specific sentiment windows?
- Is there a contrarian edge — buying during Extreme Fear, selling during Extreme Greed?
- Are PnL differences across sentiment groups statistically significant?

---

## Datasets

### 1. Bitcoin Fear/Greed Index (`fear_greed_index.csv`)

| Column | Description |
|---|---|
| `date` | Date of sentiment reading |
| `value` | Numeric score (0–100) |
| `classification` | Label: `Extreme Fear`, `Fear`, `Neutral`, `Greed`, `Extreme Greed` |

### 2. Hyperliquid Historical Trader Data (`historical_data.csv`)

| Column | Description |
|---|---|
| `Account` | Trader wallet/account identifier |
| `Timestamp IST` | Trade time (`DD-MM-YYYY HH:MM`) |
| `Symbol` | Asset traded |
| `Direction` | `Buy` or `Sell` |
| `Size USD` | Trade size in USD |
| `Closed PnL` | Realized profit/loss |
| `Fee` | Trading fee paid |

---

## `solution.py`

Built as modular pipeline — each stage independent and reusable.

```
load_and_clean()
    ↓
sentiment_performance()     ← aggregate PnL/win-rate by sentiment
    ↓
stat_tests()                ← ANOVA + Spearman correlation
    ↓
contrarian_analysis()       ← Buy vs Sell PnL by sentiment regime
    ↓
top_trader_sentiment_bias() ← top 5 traders × sentiment heatmap
```

### Stage-by-Stage Breakdown

**Stage 1 — Load & Clean**
- Parse `Timestamp IST` → normalized date
- Compute `net_pnl = Closed PnL - Fee` (real profitability after costs)
- Map sentiment labels to ordinal scale for correlation (`Extreme Fear=1` → `Extreme Greed=5`)
- Inner join trader data with sentiment on date

**Stage 2 — Sentiment-Level Aggregation**
- Group by sentiment: win rate, mean/median net PnL, total volume, trade count
- Reindex in logical order (`Extreme Fear` → `Extreme Greed`)

**Stage 3 — Statistical Significance**
- **ANOVA**: Tests if mean net PnL differs significantly across sentiment groups (F-stat, p-value)
- **Spearman ρ**: Non-parametric correlation between sentiment score and net PnL (robust to outliers)

**Stage 4 — Contrarian Signal Detection**
- Split trades into Buy / Sell
- Compare mean PnL of Buy trades during Fear vs. Greed regimes
- Hypothesis: buying during Extreme Fear and selling during Extreme Greed yields alpha

**Stage 5 — Top Trader Profiling**
- Identify top 5 traders by total net PnL
- Map each trader's PnL distribution across sentiment regimes
- Reveals which sentiment regime elite traders exploit most

---

## Results

### Dataset Overview

| Metric | Value |
|---|---|
| Total trades analyzed | 211,218 |
| Date range | 2023-05-01 → 2025-05-01 |
| Unique traders | 32 |
| Total net PnL (all trades) | **$10,008,637.74** |

---

### 1. Sentiment-Level Performance

| Sentiment | Trades | Win Rate | Mean Net PnL | Median Net PnL | Total Net PnL |
|---|---|---|---|---|---|
| Extreme Fear | 21,400 | 37.1% | $33.42 | -$0.006 | $715,221.62 |
| Fear | 61,837 | 42.1% | $52.80 | -$0.006 | $3,264,698.49 |
| Neutral | 37,686 | 39.7% | $33.26 | -$0.008 | $1,253,546.41 |
| Greed | 50,303 | 38.5% | $41.49 | -$0.010 | $2,087,030.58 |
| **Extreme Greed** | 39,992 | **46.5%** | **$67.22** | -$0.001 | $2,688,140.65 |

> **Extreme Greed** dominates — highest win rate (46.5%) AND highest mean PnL ($67.22). Counter-intuitive: crowd euphoria regime = best trader performance, not worst.

---

### 2. Statistical Significance

| Test | Statistic | p-value | Result |
|---|---|---|---|
| ANOVA (F-test) | F = 9.20 | p < 0.0001 | **SIGNIFICANT** |
| Spearman Correlation | ρ = 0.0368 | p < 0.0001 | **SIGNIFICANT** |

- ANOVA confirms mean PnL **differs significantly** across sentiment groups — not random noise
- Spearman ρ = +0.037 → weak but real **positive correlation**: higher sentiment score = slightly higher PnL
- Small ρ expected — sentiment is one signal among many, not the sole driver

---

### 3. Contrarian Signal Analysis

| Sentiment | Buy Mean PnL | Buy Count | Sell Mean PnL | Sell Count |
|---|---|---|---|---|
| Extreme Fear | -$0.28 | 807 | **-$135.36** | 1,042 |
| Fear | -$0.46 | 3,207 | -$3.51 | 3,364 |
| Neutral | -$0.22 | 2,885 | +$89.06 | 2,346 |
| Greed | -$0.16 | 4,685 | +$127.73 | 5,986 |
| **Extreme Greed** | -$0.13 | 5,132 | **+$290.33** | 7,164 |

Key findings:
- **Buy trades lose across all sentiment regimes** (mean PnL negative) — long-side crowded, competitive
- **Sell trades win big during Greed/Extreme Greed** (+$127 and +$290 mean PnL) — shorting into euphoria = alpha
- **Sell trades lose during Extreme Fear** (-$135 mean PnL) — shorting into panic = high risk, negative EV
- Contrarian hypothesis **partially confirmed**: sell during Greed works; buy during Fear does not

---

### 4. Top 5 Traders — Net PnL by Sentiment

| Trader (Address) | Extreme Fear | Extreme Greed | Fear | Greed | Neutral |
|---|---|---|---|---|---|
| `0x0833...9012` | $124,625 | -$42,078 | **$1,110,128** | $275,801 | $124,349 |
| `0x513b...ff1` | -$71,659 | -$12 | $329,571 | $138,179 | **$367,920** |
| `0xb123...d23` | $8,954 | **$1,103,779** | $90,426 | $525,962 | $398,267 |
| `0xbaaa...864` | $260,020 | $0 | **$615,231** | $5 | $56,312 |
| `0xbee1...aab` | $29,045 | **$477,137** | $51,523 | $241,015 | $24,007 |

Trader behavior patterns:
- **`0x0833`** — Fear specialist. $1.1M in Fear regime. Avoids Extreme Greed (-$42K)
- **`0xb123`** — Greed/Extreme Greed player. $1.1M in Extreme Greed, $526K in Greed
- **`0xbaaa`** — Fear + Extreme Fear focused. $875K combined across fear regimes
- **`0xbee1`** — Extreme Greed opportunist. $477K concentrated in single regime
- No single trader dominates all regimes — each has a sentiment "home turf"

---

## Key Insights

| # | Insight |
|---|---|
| 1 | **Extreme Greed = best regime** — 46.5% win rate, $67.22 mean PnL. Traders perform best when crowd is most euphoric |
| 2 | **Extreme Fear = worst regime** — 37.1% win rate, lowest total PnL. High volatility hurts performance |
| 3 | **Sell into Greed works** — Short sellers earn +$290 mean PnL during Extreme Greed vs. -$135 during Extreme Fear |
| 4 | **Buy trades lose everywhere** — All buy-side mean PnLs negative across all regimes. Long-side is crowded |
| 5 | **Stats are real** — ANOVA p<0.0001 confirms sentiment-PnL link is not chance |
| 6 | **Elite traders specialize** — Top 5 each dominate 1–2 sentiment regimes, not all 5 |

---

## Setup & Run

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run analysis
python solution.py
```

Output: console tables printed to terminal.

---

## Dependencies

| Library | Purpose |
|---|---|
| `pandas` | Data loading, merging, groupby aggregations |
| `numpy` | Numerical ops, array handling |
| `scipy` | ANOVA (`f_oneway`), Spearman correlation |

---


