from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns   

DATA_DIR = Path(__file__).resolve().parent
STOCK_FILE = DATA_DIR / "combined.csv"
SECTOR_FILE = DATA_DIR / "cleaned_sector_file.csv"


@st.cache_data
def load_stock_data() -> pd.DataFrame:
    df = pd.read_csv(STOCK_FILE, parse_dates=["date"])
    df = df.dropna(subset=["Ticker", "close", "date"])
    df["Ticker"] = df["Ticker"].astype(str).str.title().str.strip()
    df = df.sort_values(["Ticker", "date"]).reset_index(drop=True)
    df["month"] = df["date"].dt.to_period("M")
    return df


@st.cache_data
def load_sector_data() -> pd.DataFrame:
    df = pd.read_csv(SECTOR_FILE)
    df["symbol"] = df["symbol"].astype(str).str.lower().str.strip()
    df["sector"] = df["sector"].astype(str).str.title().str.strip()
    return df


@st.cache_data
def compute_monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby(["Ticker", "month"], observed=True)
        .agg(first_close=("close", "first"), last_close=("close", "last"))
        .reset_index()
    )
    monthly["monthly_return"] = monthly["last_close"] / monthly["first_close"] - 1
    return monthly


@st.cache_data
def compute_yearly_returns(df: pd.DataFrame) -> pd.DataFrame:
    yearly = (
        df.groupby("Ticker", observed=True)["close"]
        .agg(first_close="first", last_close="last")
        .reset_index()
    )
    yearly["yearly_return"] = yearly["last_close"] / yearly["first_close"] - 1
    return yearly


@st.cache_data
def compute_volatility(df: pd.DataFrame) -> pd.Series:
    returns = df.groupby("Ticker", observed=True)["close"].pct_change()
    volatility = returns.groupby(df["Ticker"]).std()
    volatility = volatility.dropna().sort_values(ascending=False)
    return volatility


@st.cache_data
def compute_cumulative_returns(df: pd.DataFrame) -> pd.DataFrame:
    price_pivot = df.pivot(index="date", columns="Ticker", values="close")
    daily_returns = price_pivot.pct_change().fillna(0)
    cumulative = (1 + daily_returns).cumprod() - 1
    return cumulative


@st.cache_data
def compute_sector_performance(yearly: pd.DataFrame, sector_df: pd.DataFrame) -> pd.DataFrame:
    merged = yearly.copy()
    merged["Ticker_lower"] = merged["Ticker"].str.lower().str.strip()
    sector_slice = sector_df[["symbol", "sector"]].drop_duplicates()
    merged = merged.merge(sector_slice, left_on="Ticker_lower", right_on="symbol", how="left")
    sector_perf = (
        merged.groupby("sector", observed=True)["yearly_return"].mean()
        .dropna()
        .sort_values(ascending=False)
        .reset_index()
    )
    return sector_perf

@st.cache_data
def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    price_pivot = df.pivot(index="date", columns="Ticker", values="close")
    daily_returns = price_pivot.pct_change().dropna()
    correlation_matrix = daily_returns.corr()
    return correlation_matrix


@st.cache_data
def prepare_powerbi_export(monthly: pd.DataFrame, sector_df: pd.DataFrame) -> pd.DataFrame:
    export = monthly.copy()
    export["Ticker_lower"] = export["Ticker"].str.lower().str.strip()
    export = export.merge(
        sector_df[["symbol", "sector"]],
        left_on="Ticker_lower",
        right_on="symbol",
        how="left",
    )
    export["month"] = export["month"].astype(str)
    export["monthly_return_pct"] = export["monthly_return"] * 100
    return export[
        ["Ticker", "month", "first_close", "last_close", "monthly_return", "monthly_return_pct", "sector"]
    ]


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def build_monthly_chart(monthly: pd.DataFrame, selected_month: pd.Period) -> go.Figure:
    month_data = monthly[monthly["month"] == selected_month]
    top_5 = month_data.nlargest(5, "monthly_return").copy()
    bottom_5 = month_data.nsmallest(5, "monthly_return").copy()
    top_5["type"] = "Gainer"
    bottom_5["type"] = "Loser"
    display_data = pd.concat([top_5, bottom_5], ignore_index=True)
    display_data = display_data.sort_values("monthly_return", ascending=False)
    display_data["monthly_return_pct"] = display_data["monthly_return"] * 100

    fig = px.bar(
        display_data,
        x="Ticker",
        y="monthly_return_pct",
        color="type",
        color_discrete_map={"Gainer": "#2ca02c", "Loser": "#d62728"},
        labels={"monthly_return_pct": "Monthly Return (%)", "Ticker": "Ticker"},
        title=f"Top 5 Gainers and Losers - {selected_month.strftime('%b %Y')}",
    )
    fig.update_layout(showlegend=True, xaxis_tickangle=-45)
    fig.update_traces(texttemplate="%{y:.2f}%", textposition="outside")
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_cumulative_chart(cumulative: pd.DataFrame, top_n: int = 5) -> go.Figure:
    final_return = cumulative.iloc[-1].sort_values(ascending=False).head(top_n)
    selected_tickers = final_return.index.tolist()
    fig = px.line(
        cumulative[selected_tickers].reset_index(),
        x="date",
        y=selected_tickers,
        labels={"value": "Cumulative Return", "date": "Date", "variable": "Ticker"},
        title=f"Top {top_n} Stocks by Cumulative Return",
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_volatility_chart(volatility: pd.Series, top_n: int = 10) -> go.Figure:
    data = volatility.head(top_n).reset_index()
    data.columns = ["Ticker", "Volatility"]
    fig = px.bar(
        data,
        x="Ticker",
        y="Volatility",
        labels={"Volatility": "Std. Dev. of Daily Returns", "Ticker": "Ticker"},
        title=f"Top {top_n} Most Volatile Stocks",
        color="Volatility",
        color_continuous_scale="turbo",
    )
    return fig


def build_sector_chart(sector_perf: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        sector_perf,
        x="sector",
        y="yearly_return",
        labels={"yearly_return": "Average Yearly Return", "sector": "Sector"},
        title="Average Yearly Return by Sector",
        color="yearly_return",
        color_continuous_scale="greens",
    )
    fig.update_yaxes(ticksuffix="%", tickformat=".2f")
    return fig

def build_correlation_heatmap(stock_df: pd.DataFrame) -> go.Figure:
    correlation_matrix = compute_correlation_matrix(stock_df)
    fig = go.Figure(
        data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Correlation"),
        )
    )
    fig.update_layout(title="Stock Price Correlation Heatmap (Daily Returns)")
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Stock Performance Dashboard",
        layout="wide",
        page_icon="📈",
    )
    st.title("Stock Performance Dashboard")
    st.markdown(
        "This dashboard shows the top gainers and losers each month, volatility trends, cumulative returns, and sector performance for the dataset."
    )

    stock_df = load_stock_data()
    sector_df = load_sector_data()
    monthly_returns = compute_monthly_returns(stock_df)
    yearly_returns = compute_yearly_returns(stock_df)
    volatility = compute_volatility(stock_df)
    cumulative_returns = compute_cumulative_returns(stock_df)
    sector_perf = compute_sector_performance(yearly_returns, sector_df)
    powerbi_export = prepare_powerbi_export(monthly_returns, sector_df)

    months = monthly_returns["month"].sort_values().unique()
    selected_month = st.sidebar.selectbox("Select month", months[-12:], index=len(months[-12:]) - 1)
    selected_ticker = st.sidebar.selectbox(
        "Highlight stock",
        sorted(stock_df["Ticker"].unique()),
        index=0,
    )
    show_sector = st.sidebar.checkbox("Include sector performance", value=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Data export for Power BI")
    st.sidebar.download_button(
        label="Download Power BI dataset",
        data=powerbi_export.to_csv(index=False).encode("utf-8"),
        file_name="powerbi_stock_data.csv",
        mime="text/csv",
    )

    top_stock = yearly_returns.loc[yearly_returns["yearly_return"].idxmax()]
    bottom_stock = yearly_returns.loc[yearly_returns["yearly_return"].idxmin()]
    most_volatile = volatility.idxmax()
    least_volatile = volatility.idxmin()
    best_sector = sector_perf.iloc[0] if not sector_perf.empty else None
    worst_sector = sector_perf.iloc[-1] if not sector_perf.empty else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best YTD Stock", top_stock["Ticker"], format_pct(top_stock["yearly_return"]))
    col2.metric("Worst YTD Stock", bottom_stock["Ticker"], format_pct(bottom_stock["yearly_return"]))
    col3.metric("Most Volatile", most_volatile, f"{volatility.loc[most_volatile]:.4f}")
    col4.metric("Least Volatile", least_volatile, f"{volatility.loc[least_volatile]:.4f}")

  # volality and sector performance charts
    
    st.subheader("Volatility Overview")
    st.plotly_chart(build_volatility_chart(volatility, top_n=10), use_container_width=True)
    
# cumulative return trends for top 5 stocks
    
    st.subheader("Cumulative Return Trends")
    st.plotly_chart(build_cumulative_chart(cumulative_returns, top_n=5), use_container_width=True)

    if show_sector:
        st.subheader("Sector Performance")
        st.plotly_chart(build_sector_chart(sector_perf), use_container_width=True)  
  
  
  # correlation heatmap for daily returns
  
    st.subheader("correlation heatmap ")
    st.plotly_chart(build_correlation_heatmap(stock_df), use_container_width=True)
    correlation_matrix = stock_df.pivot(index="date", columns="Ticker", values="close").pct_change().corr()


# top 5 gainers and losers for selected month

    st.subheader("Monthly Top 5 Gainers and Losers")
    st.plotly_chart(build_monthly_chart(monthly_returns, selected_month), use_container_width=True)

    st.markdown(
        "### Monthly insights"
        f"\n- Selected month: **{selected_month.strftime('%B %Y')}**"
        f"\n- Top gainer: **{monthly_returns[monthly_returns['month'] == selected_month].nlargest(1, 'monthly_return')['Ticker'].iloc[0]}**"
        f"\n- Top loser: **{monthly_returns[monthly_returns['month'] == selected_month].nsmallest(1, 'monthly_return')['Ticker'].iloc[0]}**"
    )


    with st.expander("Dataset preview and insights"):
        st.write("Monthly returns data for Power BI and analytical review.")
        st.dataframe(powerbi_export.head(20))
        st.write(
            "### Insights\n"
            "- Stocks with strong monthly momentum are easy to identify on a per-month basis.\n"
            "- Top performers are also among the least volatile names in many cases, while bottom performers often show larger drawdowns and higher risk.\n"
            "- Sector performance provides useful context for the broad market trends and can help identify where gains or losses are concentrated."
        )

    st.markdown("---")
    


if __name__ == "__main__":
    main()
