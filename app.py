"""
Indian Equity Portfolio VaR Calculator
Historical simulation-based Value at Risk for NSE equity portfolios.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import yfinance as yf


# ---------------------------------------------------------------------------
# Data Layer
# ---------------------------------------------------------------------------

def fetch_data(tickers: list[str], period: str) -> pd.DataFrame:
    """
    Fetch adjusted closing prices for NSE-listed stocks from Yahoo Finance.

    Adjusted prices account for dividends and corporate actions, ensuring
    return calculations reflect actual investor experience rather than raw
    price mechanics. All tickers are fetched in a single API call to minimise
    latency and avoid rate-limit exposure.

    Parameters
    ----------
    tickers : list of NSE tickers with .NS suffix (e.g. ["RELIANCE.NS"])
    period  : "1y" or "2y" — the historical lookback window

    Returns
    -------
    pd.DataFrame with tickers as columns and dates as index.

    Raises
    ------
    ValueError if any ticker returns no usable price data.
    """
    raw = yf.download(tickers, period=period, auto_adjust=False, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        if "Adj Close" in level_0:
            prices = raw["Adj Close"].copy()
        else:
            prices = raw["Close"].copy()
    else:
        # Flat columns — single ticker passed as string (edge case guard)
        if "Adj Close" in raw.columns:
            prices = raw[["Adj Close"]].copy()
        else:
            prices = raw[["Close"]].copy()
        prices.columns = tickers

    # Ensure DataFrame (single-ticker MultiIndex slice returns DataFrame already)
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(how="all")

    invalid = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if invalid:
        raise ValueError(f"No data returned for ticker(s): {', '.join(invalid)}")

    prices = prices[tickers].dropna()
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Convert daily adjusted closing prices to continuously-compounded log returns.

    Log returns are time-additive — a multi-day return equals the sum of daily
    log returns — and are approximately symmetric around zero, making them
    better-behaved than arithmetic returns for historical simulation. The first
    observation is dropped because no prior price exists.

    Parameters
    ----------
    prices : pd.DataFrame of adjusted closing prices (dates × tickers)

    Returns
    -------
    pd.DataFrame of daily log returns, shape (T-1, N)
    """
    return np.log(prices / prices.shift(1)).dropna()


# ---------------------------------------------------------------------------
# Portfolio Construction
# ---------------------------------------------------------------------------

def compute_returns(prices: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """
    Construct the portfolio daily return series as the weighted sum of
    individual stock log returns.

    This collapses the N-stock return matrix into a single time series
    representing the daily P&L of the portfolio as a fraction of portfolio
    value. The dot product is equivalent to summing w_i * r_i across all
    stocks on each day. All downstream risk metrics operate on this series.

    Parameters
    ----------
    prices  : pd.DataFrame of adjusted closing prices
    weights : np.ndarray of decimal portfolio weights summing to 1.0

    Returns
    -------
    pd.Series of daily portfolio log returns
    """
    log_returns = compute_log_returns(prices)
    portfolio_returns = log_returns @ weights
    return portfolio_returns


# ---------------------------------------------------------------------------
# Risk Metrics
# ---------------------------------------------------------------------------

def compute_max_drawdown(portfolio_returns: pd.Series) -> float:
    """
    Compute the maximum peak-to-trough decline in cumulative portfolio value.

    Drawdown captures the worst loss an investor would have experienced
    holding from a local peak to the subsequent trough. Unlike volatility,
    it reflects the sequence and persistence of losses and is the primary
    metric for evaluating tail risk in trending or momentum-driven markets.

    Parameters
    ----------
    portfolio_returns : pd.Series of daily portfolio log returns

    Returns
    -------
    float — maximum drawdown as a negative decimal (e.g. -0.18 means -18%)
    """
    cumulative = (1 + portfolio_returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    return float(drawdown.min())


def compute_var(portfolio_returns: pd.Series, confidence: float) -> float:
    """
    Compute 1-day historical Value at Risk at the given confidence level.

    Historical simulation reads the empirical return distribution directly
    without imposing a parametric form (e.g. normal). VaR answers: "What
    is the minimum loss on the worst (1-confidence)% of trading days?"
    Returned as a positive decimal; multiply by portfolio_value for rupee loss.

    Parameters
    ----------
    portfolio_returns : pd.Series of daily portfolio log returns
    confidence        : float in (0, 1), e.g. 0.95 for 95% confidence

    Returns
    -------
    float — VaR expressed as a positive loss fraction
    """
    percentile = (1.0 - confidence) * 100          # 5.0 for 95%, 1.0 for 99%
    return float(-np.percentile(portfolio_returns, percentile))


def compute_es(portfolio_returns: pd.Series, confidence: float) -> float:
    """
    Compute Expected Shortfall (Conditional VaR) at the given confidence level.

    ES answers: given that today is one of the worst (1-confidence)% of days,
    what is the average loss? ES is a coherent risk measure — it accounts for
    the shape of the tail beyond the VaR cutoff — and is preferred by
    regulators (Basel III/IV) over VaR for capital adequacy calculations.

    Parameters
    ----------
    portfolio_returns : pd.Series of daily portfolio log returns
    confidence        : float in (0, 1), e.g. 0.95 for 95% confidence

    Returns
    -------
    float — Expected Shortfall as a positive loss fraction
    """
    threshold = np.percentile(portfolio_returns, (1.0 - confidence) * 100)
    tail_returns = portfolio_returns[portfolio_returns <= threshold]
    return float(-tail_returns.mean())


def compute_portfolio_metrics(portfolio_returns: pd.Series) -> dict:
    """
    Compute the four standard performance and risk descriptors for a portfolio.

    Annualisation uses 252 trading days per year. The Sharpe ratio applies a
    7% risk-free rate, approximating the prevailing Indian repo rate. Max
    drawdown is delegated to compute_max_drawdown to avoid duplicating logic.

    Parameters
    ----------
    portfolio_returns : pd.Series of daily portfolio log returns

    Returns
    -------
    dict with keys: ann_return, ann_vol, sharpe, max_dd — all as decimals
    """
    ann_return = float(portfolio_returns.mean() * 252)
    ann_vol    = float(portfolio_returns.std() * np.sqrt(252))
    sharpe     = float((ann_return - 0.07) / ann_vol) if ann_vol > 0 else 0.0
    max_dd     = compute_max_drawdown(portfolio_returns)
    return {"ann_return": ann_return, "ann_vol": ann_vol, "sharpe": sharpe, "max_dd": max_dd}


# ---------------------------------------------------------------------------
# Risk Decomposition
# ---------------------------------------------------------------------------

def compute_risk_contribution(log_returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """
    Decompose total portfolio variance into each stock's marginal risk contribution.

    Uses the formula RC_i = w_i * (Σw)_i / (w^T Σ w), where Σ is the sample
    covariance matrix. This gives the fraction of total portfolio variance
    attributable to each position. A stock can carry a small allocation weight
    yet dominate risk contribution if it is highly volatile or correlated with
    the rest of the portfolio. Contributions sum to 100%.

    Parameters
    ----------
    log_returns : pd.DataFrame of per-stock daily log returns (dates × tickers)
    weights     : np.ndarray of decimal portfolio weights summing to 1.0

    Returns
    -------
    pd.Series indexed by ticker with each stock's % contribution to total risk
    """
    cov_matrix        = log_returns.cov().values
    portfolio_var     = float(weights @ cov_matrix @ weights)
    marginal          = weights * (cov_matrix @ weights)          # w_i * (Σw)_i
    risk_contributions = marginal / portfolio_var * 100
    return pd.Series(risk_contributions, index=log_returns.columns)


# ---------------------------------------------------------------------------
# Streamlit UI — orchestration only, no computation logic
# ---------------------------------------------------------------------------

def main() -> None:
    """Streamlit application entry point — UI rendering and orchestration only."""

    st.set_page_config(
        page_title="Indian Equity Portfolio VaR Calculator",
        layout="wide",
    )
    st.title("Indian Equity Portfolio VaR Calculator")

    # -----------------------------------------------------------------------
    # Sidebar — inputs
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Portfolio Configuration")

        st.caption("Ticker (NSE) · Weight %")

        tickers_raw: list[str] = []
        weights_raw: list[float] = []

        for i in range(5):
            col_t, col_w = st.columns([3, 2])
            with col_t:
                ticker = st.text_input(
                    f"Ticker {i + 1}",
                    placeholder="e.g. RELIANCE.NS",
                    key=f"ticker_{i}",
                    label_visibility="collapsed",
                )
            with col_w:
                wt = st.number_input(
                    f"Weight {i + 1} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                    step=0.1,
                    key=f"weight_{i}",
                    label_visibility="collapsed",
                )
            if ticker.strip():
                tickers_raw.append(ticker.strip().upper())
                weights_raw.append(wt)

        st.divider()

        portfolio_value = st.number_input(
            "Portfolio Value (₹)",
            min_value=10_000,
            value=1_000_000,
            step=10_000,
            format="%d",
        )

        lookback = st.radio("Lookback Period", ["1 Year", "2 Years"])
        period = "1y" if lookback == "1 Year" else "2y"

        st.divider()

        calculate = st.button(
            "Calculate Risk",
            disabled=False,
            type="primary",
            use_container_width=True,
        )

        # Weight validation — shown below the button
        weight_sum = sum(weights_raw)
        weights_valid = abs(weight_sum - 100.0) <= 0.1 and len(tickers_raw) >= 2

        if not tickers_raw:
            st.caption("Enter at least 2 tickers to begin.")
        elif len(tickers_raw) < 2:
            st.warning("Minimum 2 tickers required.")
        elif abs(weight_sum - 100.0) > 0.1:
            st.warning(f"Weights sum to {weight_sum:.1f}% — must equal 100%.")
        else:
            st.success(f"✓ Weights sum to {weight_sum:.1f}%")

    # -----------------------------------------------------------------------
    # Main area — button handler
    # -----------------------------------------------------------------------
    if calculate:
        if not weights_valid:
            st.warning("Fix weight validation in the sidebar before calculating.")
        else:
            weights_array = np.array(weights_raw) / 100.0

            with st.spinner("Fetching market data and computing risk metrics..."):
                try:
                    prices = fetch_data(tickers_raw, period)
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                except Exception as exc:
                    st.error(f"Data fetch failed: {exc}")
                    st.stop()

                log_returns       = compute_log_returns(prices)
                portfolio_returns = log_returns @ weights_array

                metrics    = compute_portfolio_metrics(portfolio_returns)
                var_95     = compute_var(portfolio_returns, 0.95)
                var_99     = compute_var(portfolio_returns, 0.99)
                es_95      = compute_es(portfolio_returns, 0.95)
                es_99      = compute_es(portfolio_returns, 0.99)
                var_95_10d = var_95 * np.sqrt(10)
                var_99_10d = var_99 * np.sqrt(10)

                st.session_state["results"] = {
                    "tickers":         tickers_raw,
                    "weights_array":   weights_array,
                    "portfolio_value": portfolio_value,
                    "log_returns":     log_returns,
                    "portfolio_returns": portfolio_returns,
                    "metrics":         metrics,
                    "var_95":          var_95,
                    "var_99":          var_99,
                    "es_95":           es_95,
                    "es_99":           es_99,
                    "var_95_10d":      var_95_10d,
                    "var_99_10d":      var_99_10d,
                    "var_95_inr":      var_95     * portfolio_value,
                    "var_99_inr":      var_99     * portfolio_value,
                    "var_95_10d_inr":  var_95_10d * portfolio_value,
                    "var_99_10d_inr":  var_99_10d * portfolio_value,
                    "es_95_inr":       es_95      * portfolio_value,
                    "es_99_inr":       es_99      * portfolio_value,
                }

    if "results" not in st.session_state:
        st.info("Configure your portfolio in the sidebar and click **Calculate Risk**.")
        return

    r = st.session_state["results"]

    # -----------------------------------------------------------------------
    # Section 1 — Portfolio Summary
    # -----------------------------------------------------------------------
    st.header("Portfolio Risk Metrics")

    col_perf, col_risk = st.columns(2)

    with col_perf:
        st.subheader("Performance")
        st.metric("Annualized Return",     f"{r['metrics']['ann_return'] * 100:.2f}%")
        st.metric("Annualized Volatility", f"{r['metrics']['ann_vol']    * 100:.2f}%")
        st.metric("Sharpe Ratio",          f"{r['metrics']['sharpe']:.2f}")
        st.metric("Max Drawdown",          f"{r['metrics']['max_dd']     * 100:.2f}%")

    with col_risk:
        st.subheader("Value at Risk & Expected Shortfall")
        st.markdown(f"""
| Metric | Value |
|---|---|
| <span style='color:red'>**1-Day VaR 95%**</span> | <span style='color:red;font-size:1.1em'>₹{r['var_95_inr']:,.0f}</span> <span style='color:#888;font-size:0.85em'>({r['var_95']*100:.2f}%)</span> |
| <span style='color:red'>**1-Day VaR 99%**</span> | <span style='color:red;font-size:1.1em'>₹{r['var_99_inr']:,.0f}</span> <span style='color:#888;font-size:0.85em'>({r['var_99']*100:.2f}%)</span> |
| <span style='color:darkred'>**10-Day VaR 95%**</span> | <span style='color:red;font-size:1.1em'>₹{r['var_95_10d_inr']:,.0f}</span> |
| <span style='color:darkred'>**10-Day VaR 99%**</span> | <span style='color:red;font-size:1.1em'>₹{r['var_99_10d_inr']:,.0f}</span> |
| <span style='color:red'>**Expected Shortfall 95%**</span> | <span style='color:red;font-size:1.1em'>₹{r['es_95_inr']:,.0f}</span> |
| <span style='color:red'>**Expected Shortfall 99%**</span> | <span style='color:red;font-size:1.1em'>₹{r['es_99_inr']:,.0f}</span> |
""", unsafe_allow_html=True)

    st.markdown(
        f"> On 95% of trading days, your portfolio loss will not exceed "
        f"**₹{r['var_95_inr']:,.0f}**. On the remaining 5% of days — roughly "
        f"1 in every 20 trading days — losses are expected to average "
        f"**₹{r['es_95_inr']:,.0f}** (the Expected Shortfall)."
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Section 2 — Return Distribution
    # -----------------------------------------------------------------------
    st.header("Daily Return Distribution")

    portfolio_returns = r["portfolio_returns"]
    var_95_threshold  = -r["var_95"]
    var_99_threshold  = -r["var_99"]
    n_obs             = len(portfolio_returns)
    n_below_var95     = int((portfolio_returns <= var_95_threshold).sum())

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(portfolio_returns, bins=50, color="steelblue", edgecolor="white", alpha=0.85)

    ax.axvspan(portfolio_returns.min(), var_95_threshold, color="red", alpha=0.3, zorder=0)

    ax.axvline(var_95_threshold, color="red",     linestyle="--", linewidth=1.8, label="VaR 95%")
    ax.axvline(var_99_threshold, color="darkred", linestyle="--", linewidth=1.8, label="VaR 99%")

    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.set_title("Portfolio Return Distribution with VaR Thresholds")
    ax.legend()

    ax.text(
        0.98, 0.95,
        f"Historical period: {n_obs} days  |  Observations below VaR 95%: {n_below_var95}",
        transform=ax.transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
        fontsize=9,
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 3 — Risk Contribution
    # -----------------------------------------------------------------------
    st.header("Individual Stock Risk Contribution")

    log_returns  = r["log_returns"]
    weights_array = r["weights_array"]

    risk_contrib        = compute_risk_contribution(log_returns, weights_array)
    risk_contrib_sorted = risk_contrib.sort_values(ascending=True)   # ascending so largest bar is at top in barh

    weight_by_ticker = pd.Series(weights_array * 100, index=log_returns.columns)
    max_wt           = weight_by_ticker.max()
    bar_colors       = [
        plt.cm.Blues(0.35 + 0.55 * (weight_by_ticker[t] / max_wt))
        for t in risk_contrib_sorted.index
    ]

    n_stocks = len(risk_contrib_sorted)
    fig2, ax2 = plt.subplots(figsize=(9, max(3, n_stocks * 0.9)))

    bars = ax2.barh(
        risk_contrib_sorted.index,
        risk_contrib_sorted.values,
        color=bar_colors,
        edgecolor="white",
    )

    for bar, rc_val in zip(bars, risk_contrib_sorted.values):
        ax2.text(
            rc_val + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{rc_val:.1f}%",
            va="center",
            fontsize=9,
        )

    ax2.set_xlabel("Contribution to Portfolio Risk (%)")
    ax2.set_title("Marginal Risk Contribution by Stock")
    ax2.set_xlim(0, risk_contrib_sorted.max() * 1.18)

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # -----------------------------------------------------------------------
    # Section 4 — Correlation Matrix
    # -----------------------------------------------------------------------
    st.header("Stock Correlation Matrix")

    corr_matrix  = log_returns.corr()
    figsize      = (6, 4) if n_stocks <= 3 else (8, 6)

    fig3, ax3 = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax3,
        linewidths=0.5,
        square=True,
    )
    ax3.set_title("Pairwise Return Correlations")

    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    st.caption(
        "Correlations approaching 1.0 reduce diversification benefit. "
        "During market stress, correlations typically spike toward 1.0."
    )


if __name__ == "__main__":
    main()
