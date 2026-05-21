# Indian Equity Portfolio VaR Calculator

## What the app does

This Streamlit app computes Value at Risk (VaR) and Expected Shortfall (ES)
for Indian equity portfolios using historical simulation. Enter up to 5
NSE-listed stocks, assign portfolio weights, set a rupee portfolio value,
and choose a 1-year or 2-year lookback window. Click **Calculate Risk** to
fetch live price data and generate a full risk report.

The app produces four output sections: a portfolio summary table with
annualized return, volatility, Sharpe ratio, max drawdown, and all VaR/ES
figures in rupees; a return distribution histogram with VaR threshold lines;
a marginal risk contribution bar chart showing which stocks drive total
portfolio risk; and a pairwise correlation heatmap across all selected stocks.

## Methodology: Historical Simulation

There are three standard approaches to computing VaR:

**Parametric (Variance-Covariance)** assumes portfolio returns are normally
distributed. VaR is estimated analytically using the portfolio mean and
standard deviation. Fast but unreliable when returns are fat-tailed or
skewed — a common condition for equity portfolios.

**Monte Carlo Simulation** generates thousands of synthetic return paths by
sampling from a fitted distribution (or correlated random draws). Flexible
and powerful, but computationally expensive and sensitive to the choice of
distribution model.

**Historical Simulation** (used in this app) replays the actual observed
return distribution without any distributional assumptions. VaR at 95%
confidence is simply the 5th percentile of the historical portfolio return
series. It is transparent, easy to audit, and naturally captures any
skewness, kurtosis, or volatility clustering present in the data.

Historical simulation was chosen because it makes no assumptions about the
shape of the return distribution, is directly interpretable, and is the
standard method used in retail and institutional risk reporting for equity
portfolios.

**Computation steps:**
1. Fetch adjusted closing prices via yfinance for all tickers simultaneously.
2. Compute daily log returns: `r_t = ln(P_t / P_{t-1})`.
3. Construct portfolio returns as the weighted sum: `r_p = Σ w_i × r_i`.
4. 1-day VaR 95% = −percentile(r_p, 5%) × portfolio value.
5. 10-day VaR = 1-day VaR × √10 (square-root-of-time rule).
6. Expected Shortfall = mean of all returns at or below the VaR threshold, negated.

## Limitations

**1. Fat tails underestimated**
Equity return distributions have heavier tails than the historical sample
typically captures over short windows. Extreme losses occur more often than
past data implies. Models using Student-t distributions or Extreme Value
Theory produce more conservative tail estimates.

**2. Historical precedent dependency**
The model assigns zero probability to scenarios that have not occurred in the
lookback window. A novel market shock, sector crisis, or black-swan event
with no historical analogue will be completely invisible to the model.

**3. Normality assumption in 10-day scaling**
Scaling 1-day VaR to a 10-day horizon using √10 assumes returns are
independent and identically distributed across days. Volatility clustering
and autocorrelation during stress periods cause this rule to understate
multi-day risk during crises.

**4. VaR is not sub-additive**
Historical VaR is not a coherent risk measure. It can violate sub-additivity:
the VaR of a combined portfolio may exceed the sum of individual VaRs,
creating a perverse disincentive to diversify when VaR is used as a hard
risk limit. Expected Shortfall does not have this problem.

**5. No liquidity risk**
VaR is computed on mark-to-market daily returns and assumes positions can be
exited at prevailing prices. It ignores bid-ask spreads, market impact, and
the inability to close large or illiquid positions quickly — precisely the
conditions under which large VaR breaches occur.

## How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Sample tickers to test with

| Stock | NSE Ticker |
|---|---|
| Reliance Industries | `RELIANCE.NS` |
| Tata Consultancy Services | `TCS.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| Infosys | `INFY.NS` |
| ICICI Bank | `ICICIBANK.NS` |

**Example portfolio:** RELIANCE.NS 30%, TCS.NS 25%, HDFCBANK.NS 20%,
INFY.NS 15%, ICICIBANK.NS 10% — weights sum to 100%.
