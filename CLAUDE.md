# CLAUDE.md

# Indian Equity Portfolio VaR Calculator

## Project Purpose
Streamlit app that computes Value at Risk (VaR) and Expected Shortfall 
for Indian equity portfolios using historical simulation.

## Tech Stack
- Python 3.11+
- Streamlit (UI only)
- yfinance (data fetching — NSE tickers with .NS suffix)
- pandas, numpy (computation)
- matplotlib, seaborn (charts)
- NO other external libraries. Never suggest alternatives.

## Architecture Rules
- All computation in pure functions — no logic inside Streamlit callbacks
- Every function must have a docstring explaining financial meaning, not just code behavior
- Main file: app.py
- No separate pages, no multipage app

## Code Style
- Type hints on all functions
- No inline comments unless explaining a non-obvious formula
- Variable names must match finance convention: var_95, es_99, ann_vol, etc.
- Never use "value" as a variable name — use portfolio_value

## NSE Ticker Format
- Always append .NS suffix for NSE stocks
- yfinance.download() fetches all tickers simultaneously, not in a loop

## Known Gotchas
- yfinance returns MultiIndex columns when fetching multiple tickers — flatten them
- Adj Close column name changes between yfinance versions — handle both "Adj Close" and "Close"
- np.percentile(returns, 5) gives the loss threshold — negate it for VaR value

## What I Will Never Approve
- External APIs other than yfinance
- Plotly or any chart library other than matplotlib/seaborn
- st.experimental_ functions (deprecated)
- Hardcoded ticker lists