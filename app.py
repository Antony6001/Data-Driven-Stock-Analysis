"""
Data-Driven Stock Analysis — Streamlit Dashboard
Recreates the 5 business-question analyses from mini_project_2.ipynb:
  1. Volatility Analysis
  2. Cumulative Return Over Time
  3. Sector-wise Performance
  4. Stock Price Correlation
  5. Top 5 Gainers & Losers (Month-wise)

Run with:  streamlit run app.py
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Data-Driven Stock Analysis", layout="wide")


# --------------------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------------------
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def clean_stock_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the notebook's preprocessing: parse dates, sort, dedupe."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "month" in df.columns:
        # keep month as a plain label for grouping/plot titles
        try:
            df["month"] = pd.to_datetime(df["month"], errors="coerce")
        except Exception:
            pass
    df = df.drop_duplicates()
    df = df.sort_values(["Ticker", "date"]).reset_index(drop=True)
    return df


def clean_sector_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors the notebook's sector-file cleaning (split 'Symbol' -> Company/symbol)."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if "COMPANY" in df.columns:
        df["COMPANY"] = df["COMPANY"].astype(str).str.lower()
    if "sector" in df.columns:
        df["sector"] = df["sector"].astype(str).str.lower()

    if "Symbol" in df.columns and df["Symbol"].astype(str).str.contains(":").any():
        split = df["Symbol"].astype(str).str.split(":", expand=True)
        df["Company"] = split[0].str.strip()
        df["symbol"] = split[1].str.strip() if split.shape[1] > 1 else df["Symbol"]
        df = df.drop(columns=["Symbol"])
        if "COMPANY" in df.columns:
            df = df.drop(columns=["COMPANY"])
    elif "symbol" not in df.columns:
        # fall back: try to find a ticker-like column
        for cand in ("Ticker", "TICKER", "symbol", "Symbol"):
            if cand in df.columns:
                df["symbol"] = df[cand]
                break

    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.lower().str.strip()

    return df


# --------------------------------------------------------------------------
# Sidebar — data input
# --------------------------------------------------------------------------
st.sidebar.title("📈 Data-Driven Stock Analysis")
st.sidebar.markdown("Upload the two cleaned CSVs produced in the notebook.")

stock_file = st.sidebar.file_uploader("Stock data (combined.csv)", type="csv")
sector_file = st.sidebar.file_uploader("Sector data (Sector_data - Sheet1.csv)", type="csv")

use_demo = st.sidebar.checkbox("Use demo/sample data instead", value=not stock_file)

if use_demo:
    st.sidebar.info("Showing randomly generated sample data so you can preview the dashboard.")

    @st.cache_data
    def make_demo_data():
        rng = np.random.default_rng(42)
        tickers = ["SBIN", "TCS", "ITC", "TITAN", "BAJFINANCE", "INFY", "RELIANCE",
                   "HDFCBANK", "WIPRO", "MARUTI", "ADANIENT", "SUNPHARMA"]
        sectors = ["Financials", "IT", "FMCG", "Consumer", "Financials", "IT", "Energy",
                   "Financials", "IT", "Auto", "Energy", "Pharma"]
        dates = pd.date_range("2023-10-01", periods=252, freq="B")

        rows = []
        for t in tickers:
            price = rng.uniform(200, 4000)
            for d in dates:
                ret = rng.normal(0, 0.015)
                price = max(price * (1 + ret), 1)
                rows.append({
                    "Ticker": t,
                    "date": d,
                    "month": d.strftime("%Y-%m"),
                    "close": round(price, 2),
                    "open": round(price * (1 + rng.normal(0, 0.005)), 2),
                    "high": round(price * (1 + abs(rng.normal(0, 0.01))), 2),
                    "low": round(price * (1 - abs(rng.normal(0, 0.01))), 2),
                    "volume": int(rng.uniform(1e5, 2e7)),
                })
        stock_df = pd.DataFrame(rows)

        sector_df = pd.DataFrame({
            "symbol": [t.lower() for t in tickers],
            "sector": [s.lower() for s in sectors],
        })
        return stock_df, sector_df

    stock_df, sector_df = make_demo_data()
    stock_df = clean_stock_df(stock_df)
else:
    if not stock_file or not sector_file:
        st.warning("Please upload both CSV files in the sidebar, or check 'Use demo data'.")
        st.stop()
    stock_df = clean_stock_df(load_csv(stock_file))
    sector_df = clean_sector_df(load_csv(sector_file))

# Precompute daily returns / pivoted price table used across tabs
price_data = stock_df.pivot(index="date", columns="Ticker", values="close")
daily_returns = price_data.pct_change()
stock_df["daily_returns"] = stock_df.groupby("Ticker")["close"].pct_change()

st.title("📊 Data-Driven Stock Analysis Dashboard")
st.caption(f"{stock_df['Ticker'].nunique()} tickers · "
           f"{stock_df['date'].min().date()} → {stock_df['date'].max().date()}")

tabs = st.tabs([
    "1️⃣ Volatility",
    "2️⃣ Cumulative Return",
    "3️⃣ Sector Performance",
    "4️⃣ Correlation",
    "5️⃣ Monthly Gainers/Losers",
])

# --------------------------------------------------------------------------
# 1. Volatility Analysis
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Top 10 Most Volatile Stocks")
    st.markdown(
        "Volatility = standard deviation of daily returns. "
        "Higher volatility → more risk / bigger price swings."
    )

    top_n = st.slider("Number of stocks to show", 5, 20, 10, key="vol_n")
    volatility = stock_df.groupby("Ticker")["daily_returns"].std().dropna()
    top_volatility = volatility.sort_values(ascending=False).head(top_n)

    fig = px.bar(
        top_volatility.reset_index().rename(columns={"daily_returns": "volatility"}),
        x="Ticker", y="volatility",
        text_auto=".4f",
        color="volatility", color_continuous_scale="Blues",
        title=f"Top {top_n} Companies by Volatility",
    )
    fig.update_layout(yaxis_title="Volatility (Std Dev of Daily Returns)", xaxis_title="Ticker")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# 2. Cumulative Return Over Time
# --------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Cumulative Return Over Time")
    st.markdown("Shows overall growth of each stock from the start of the period.")

    top_n_cum = st.slider("Number of top-performing stocks to plot", 3, 15, 5, key="cum_n")
    cumulative_returns = (1 + daily_returns).cumprod() - 1
    top_final = cumulative_returns.iloc[-1].sort_values(ascending=False).head(top_n_cum)
    top_stocks = top_final.index

    fig = go.Figure()
    for stock in top_stocks:
        fig.add_trace(go.Scatter(
            x=cumulative_returns.index, y=cumulative_returns[stock],
            mode="lines", name=stock,
        ))
    fig.update_layout(
        title=f"Top {top_n_cum} Stocks — Cumulative Return Over Time",
        xaxis_title="Date", yaxis_title="Cumulative Return",
        legend_title="Ticker",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(top_final.rename("Final Cumulative Return").to_frame().style.format("{:.2%}"))

# --------------------------------------------------------------------------
# 3. Sector-wise Performance
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Average Yearly Return by Sector")

    if "symbol" not in sector_df.columns or "sector" not in sector_df.columns:
        st.error("Sector file needs 'symbol' and 'sector' columns after cleaning.")
    else:
        yearly_returns = stock_df.groupby("Ticker")["close"].agg(["first", "last"])
        yearly_returns["Yearly_Return"] = (
            (yearly_returns["last"] - yearly_returns["first"]) / yearly_returns["first"] * 100
        )
        yearly_returns = yearly_returns.reset_index()
        yearly_returns["Ticker_lower"] = yearly_returns["Ticker"].str.lower().str.strip()

        merged = yearly_returns.merge(
            sector_df[["symbol", "sector"]],
            left_on="Ticker_lower", right_on="symbol", how="left",
        )
        sector_performance = (
            merged.groupby("sector")["Yearly_Return"].mean().sort_values(ascending=False)
        )

        fig = px.bar(
            sector_performance.reset_index(),
            x="sector", y="Yearly_Return",
            text_auto=".2f",
            color="Yearly_Return", color_continuous_scale="RdYlGn",
            title="Average Yearly Return by Sector",
        )
        fig.update_layout(xaxis_title="Sector", yaxis_title="Average Yearly Return (%)")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("See per-stock yearly returns"):
            st.dataframe(merged[["Ticker", "sector", "Yearly_Return"]]
                         .sort_values("Yearly_Return", ascending=False))

# --------------------------------------------------------------------------
# 4. Stock Price Correlation
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Stock Price Correlation (Daily Returns)")

    top_n_corr = st.slider("Number of top-volume stocks to include", 5, 20, 10, key="corr_n")
    top_tickers = stock_df.groupby("Ticker")["volume"].mean().nlargest(top_n_corr).index
    corr_matrix = daily_returns[top_tickers].corr()

    fig = px.imshow(
        corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
        title=f"Top {top_n_corr} Stocks — Price Correlation Heatmap",
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------
# 5. Top 5 Gainers & Losers (Month-wise)
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Top 5 Gainers and Losers by Month")

    monthly_returns = (
        stock_df.dropna(subset=["month"])
        .groupby(["Ticker", stock_df["month"].dt.to_period("M")])
        .agg(first_close=("close", "first"), last_close=("close", "last"))
        .reset_index()
    )
    monthly_returns["monthly_return"] = (
        monthly_returns["last_close"] / monthly_returns["first_close"] - 1
    )
    monthly_returns["month"] = monthly_returns["month"].astype(str)

    months = sorted(monthly_returns["month"].unique())
    selected_month = st.selectbox("Select month", months, index=len(months) - 1)

    month_data = monthly_returns[monthly_returns["month"] == selected_month]
    top_5 = month_data.nlargest(5, "monthly_return")
    bottom_5 = month_data.nsmallest(5, "monthly_return")
    combined = pd.concat([top_5, bottom_5], ignore_index=True)
    combined["type"] = ["Gainer"] * len(top_5) + ["Loser"] * len(bottom_5)
    combined = combined.sort_values("monthly_return", ascending=False)
    combined["monthly_return_pct"] = combined["monthly_return"] * 100

    fig = px.bar(
        combined, x="Ticker", y="monthly_return_pct", color="type",
        color_discrete_map={"Gainer": "green", "Loser": "red"},
        text_auto=".2f",
        title=f"Top 5 Gainers & Losers — {selected_month}",
    )
    fig.update_layout(yaxis_title="Monthly Return (%)", xaxis_title="Ticker")
    fig.add_hline(y=0, line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Top 5 Gainers**")
        st.dataframe(top_5[["Ticker", "monthly_return"]].style.format({"monthly_return": "{:.2%}"}))
    with col2:
        st.markdown("**Top 5 Losers**")
        st.dataframe(bottom_5[["Ticker", "monthly_return"]].style.format({"monthly_return": "{:.2%}"}))
