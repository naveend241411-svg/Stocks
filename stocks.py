# ========================================
# GLOBAL STOCK MARKET DASHBOARD
# ========================================

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Global Stock Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252840);
        border-radius: 12px;
        padding: 16px;
        border-left: 4px solid #00d4aa;
        margin-bottom: 10px;
    }
    .stMetric label { font-size: 13px !important; color: #aaa !important; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    div[data-testid="stSidebar"] { background-color: #161b2e; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# STOCK UNIVERSE
# ─────────────────────────────────────────────
STOCK_GROUPS = {
    "US Large Cap": {
        "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet",
        "AMZN": "Amazon", "NVDA": "NVIDIA", "META": "Meta",
        "TSLA": "Tesla", "JPM": "JPMorgan", "V": "Visa", "JNJ": "J&J"
    },
    "Indian Stocks (NSE)": {
        "RELIANCE.NS": "Reliance", "TCS.NS": "TCS", "INFY.NS": "Infosys",
        "HDFCBANK.NS": "HDFC Bank", "ICICIBANK.NS": "ICICI Bank",
        "WIPRO.NS": "Wipro", "BAJFINANCE.NS": "Bajaj Finance",
        "HINDUNILVR.NS": "HUL", "KOTAKBANK.NS": "Kotak Bank", "LT.NS": "L&T"
    },
    "European Stocks": {
        "ASML": "ASML", "SAP": "SAP", "NVO": "Novo Nordisk",
        "TM": "Toyota", "LVMUY": "LVMH", "NESN.SW": "Nestle"
    },
    "US ETFs": {
        "SPY": "S&P 500 ETF", "QQQ": "Nasdaq 100 ETF",
        "DIA": "Dow Jones ETF", "IWM": "Russell 2000 ETF",
        "GLD": "Gold ETF", "TLT": "20yr Treasury ETF"
    }
}

PERIOD_OPTIONS = {
    "1 Month": "1mo", "3 Months": "3mo", "6 Months": "6mo",
    "1 Year": "1y", "2 Years": "2y", "5 Years": "5y"
}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/combo-chart.png", width=60)
st.sidebar.title("📊 Dashboard Controls")

refresh_sec = st.sidebar.slider("🔄 Auto Refresh (sec)", 30, 600, 120, step=30)
st_autorefresh(interval=refresh_sec * 1000, key="autorefresh")

selected_group = st.sidebar.selectbox("🌍 Stock Group", list(STOCK_GROUPS.keys()))

group_tickers = STOCK_GROUPS[selected_group]
all_symbols = list(group_tickers.keys())
all_labels = [f"{sym} — {name}" for sym, name in group_tickers.items()]

default_count = min(4, len(all_symbols))
selected_labels = st.sidebar.multiselect(
    "📌 Select Stocks",
    all_labels,
    default=all_labels[:default_count]
)
selected_tickers = [lbl.split(" — ")[0] for lbl in selected_labels]

custom_input = st.sidebar.text_input("➕ Add Custom Ticker (e.g. RELIANCE.NS)")
if custom_input.strip():
    sym = custom_input.strip().upper()
    if sym not in selected_tickers:
        selected_tickers.append(sym)

period_label = st.sidebar.selectbox("📅 Time Period", list(PERIOD_OPTIONS.keys()), index=3)
period = PERIOD_OPTIONS[period_label]

show_bollinger = st.sidebar.checkbox("📉 Show Bollinger Bands", value=True)
show_signals = st.sidebar.checkbox("🤖 Show AI Signals", value=True)

st.sidebar.markdown("---")
st.sidebar.caption("Data via Yahoo Finance · Auto-refreshes")

if not selected_tickers:
    st.warning("⚠️ Please select at least one stock from the sidebar.")
    st.stop()

# ─────────────────────────────────────────────
# TECHNICAL INDICATORS
# ─────────────────────────────────────────────
def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

def compute_stochastic(df: pd.DataFrame, window: int = 14) -> pd.Series:
    low_min = df["Low"].rolling(window).min()
    high_max = df["High"].rolling(window).max()
    return 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def load_stock_data(ticker: str, period: str) -> pd.DataFrame:
    try:
        df = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False
        )
        if df.empty:
            return pd.DataFrame()

        # Flatten MultiIndex if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure required columns exist
        required = ["Open", "High", "Low", "Close", "Volume"]
        for col in required:
            if col not in df.columns:
                return pd.DataFrame()

        df = df.dropna(subset=["Close"])

        # Moving Averages
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA50"] = df["Close"].rolling(50).mean()
        df["EMA12"] = df["Close"].ewm(span=12, adjust=False).mean()

        # Bollinger Bands
        std20 = df["Close"].rolling(20).std()
        df["BB_Upper"] = df["MA20"] + 2 * std20
        df["BB_Lower"] = df["MA20"] - 2 * std20
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["MA20"]

        # Returns & Volatility
        df["Returns"] = df["Close"].pct_change()
        df["Volatility_7d"] = df["Returns"].rolling(7).std()
        df["Volatility_30d"] = df["Returns"].rolling(30).std()

        # RSI
        df["RSI"] = compute_rsi(df["Close"])

        # MACD
        df["MACD"], df["Signal"], df["MACD_Hist"] = compute_macd(df["Close"])

        # Stochastic
        df["Stoch"] = compute_stochastic(df)

        # OBV (On-Balance Volume)
        obv = [0]
        for i in range(1, len(df)):
            if df["Close"].iloc[i] > df["Close"].iloc[i - 1]:
                obv.append(obv[-1] + df["Volume"].iloc[i])
            elif df["Close"].iloc[i] < df["Close"].iloc[i - 1]:
                obv.append(obv[-1] - df["Volume"].iloc[i])
            else:
                obv.append(obv[-1])
        df["OBV"] = obv

        return df

    except Exception as e:
        st.warning(f"Could not load {ticker}: {e}")
        return pd.DataFrame()

# ─────────────────────────────────────────────
# LOAD ALL DATA
# ─────────────────────────────────────────────
with st.spinner("🔄 Fetching market data..."):
    data = {}
    for t in selected_tickers:
        df = load_stock_data(t, period)
        if not df.empty:
            data[t] = df

if not data:
    st.error("❌ No data loaded. Check your tickers or internet connection.")
    st.stop()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("📊 Global Stock Market Dashboard")
st.caption(f"Showing **{len(data)}** stocks · Period: **{period_label}** · Auto-refresh: every **{refresh_sec}s**")

# ─────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────
st.subheader("📌 Live Price Snapshot")
kpi_cols = st.columns(len(data))

for col, (ticker, df) in zip(kpi_cols, data.items()):
    if len(df) < 2:
        continue
    price = float(df["Close"].iloc[-1])
    prev  = float(df["Close"].iloc[-2])
    pct   = (price - prev) / prev * 100
    week_high = float(df["High"].tail(5).max())
    week_low  = float(df["Low"].tail(5).min())

    name = group_tickers.get(ticker, ticker)
    col.metric(
        label=f"{ticker}",
        value=f"{price:,.2f}",
        delta=f"{pct:+.2f}%"
    )
    col.caption(f"5D H: {week_high:,.2f}  L: {week_low:,.2f}")

st.divider()

# ─────────────────────────────────────────────
# AI SIGNALS TABLE
# ─────────────────────────────────────────────
if show_signals:
    st.subheader("🤖 AI Signal Engine")

    signal_rows = []
    for ticker, df in data.items():
        if len(df) < 30:
            continue

        rsi_val   = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 50.0
        macd_val  = float(df["MACD"].iloc[-1]) if not np.isnan(df["MACD"].iloc[-1]) else 0.0
        sig_val   = float(df["Signal"].iloc[-1]) if not np.isnan(df["Signal"].iloc[-1]) else 0.0
        stoch_val = float(df["Stoch"].iloc[-1]) if not np.isnan(df["Stoch"].iloc[-1]) else 50.0
        bbw_val   = float(df["BB_Width"].iloc[-1]) if not np.isnan(df["BB_Width"].iloc[-1]) else 0.0

        price     = float(df["Close"].iloc[-1])
        ma20      = float(df["MA20"].iloc[-1]) if not np.isnan(df["MA20"].iloc[-1]) else price
        ma50      = float(df["MA50"].iloc[-1]) if not np.isnan(df["MA50"].iloc[-1]) else price

        # Scoring
        score = 0
        if rsi_val < 35: score += 2
        elif rsi_val > 65: score -= 2
        if macd_val > sig_val: score += 1
        else: score -= 1
        if stoch_val < 25: score += 1
        elif stoch_val > 75: score -= 1
        if price > ma20: score += 1
        if price > ma50: score += 1

        if score >= 3:
            rec, emoji = "STRONG BUY", "🟢"
        elif score >= 1:
            rec, emoji = "BUY", "🟩"
        elif score <= -3:
            rec, emoji = "STRONG SELL", "🔴"
        elif score <= -1:
            rec, emoji = "SELL", "🟧"
        else:
            rec, emoji = "HOLD", "⚪"

        ann_vol = float(df["Returns"].std()) * np.sqrt(252) * 100

        signal_rows.append({
            "Ticker": ticker,
            "Price": round(price, 2),
            "RSI": round(rsi_val, 1),
            "MACD > Signal": "✅" if macd_val > sig_val else "❌",
            "Stoch %K": round(stoch_val, 1),
            "Above MA50": "✅" if price > ma50 else "❌",
            "BB Width": round(bbw_val, 4),
            "Ann. Vol %": round(ann_vol, 1),
            "Signal": f"{emoji} {rec}",
            "Score": score
        })

    if signal_rows:
        sig_df = pd.DataFrame(signal_rows).set_index("Ticker")
        st.dataframe(sig_df, use_container_width=True)

    st.divider()

# ─────────────────────────────────────────────
# ADVANCED CHART
# ─────────────────────────────────────────────
st.subheader("📈 Advanced Chart")

focus = st.selectbox("Select Stock to Chart", list(data.keys()))
df = data[focus]

fig = make_subplots(
    rows=4, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=[0.50, 0.18, 0.16, 0.16],
    subplot_titles=(f"{focus} — Price & Volume", "Volume", "RSI (14)", "MACD")
)

# --- Candlestick ---
fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"], high=df["High"],
    low=df["Low"], close=df["Close"],
    name="Price",
    increasing_line_color="#00d4aa",
    decreasing_line_color="#ff4d6d"
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=df.index, y=df["MA20"],
    name="MA20", line=dict(color="#f0c040", width=1.5)
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=df.index, y=df["MA50"],
    name="MA50", line=dict(color="#a78bfa", width=1.5)
), row=1, col=1)

if show_bollinger:
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Upper"],
        name="BB Upper", line=dict(color="rgba(100,200,255,0.4)", dash="dot", width=1),
        showlegend=False
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Lower"],
        name="BB Lower",
        fill="tonexty", fillcolor="rgba(100,200,255,0.05)",
        line=dict(color="rgba(100,200,255,0.4)", dash="dot", width=1),
        showlegend=False
    ), row=1, col=1)

# --- Volume ---
colors = ["#00d4aa" if c >= o else "#ff4d6d"
          for c, o in zip(df["Close"], df["Open"])]
fig.add_trace(go.Bar(
    x=df.index, y=df["Volume"],
    name="Volume", marker_color=colors, showlegend=False
), row=2, col=1)

# --- RSI ---
fig.add_trace(go.Scatter(
    x=df.index, y=df["RSI"],
    name="RSI", line=dict(color="#f59e0b", width=1.5)
), row=3, col=1)
fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

# --- MACD ---
fig.add_trace(go.Scatter(
    x=df.index, y=df["MACD"],
    name="MACD", line=dict(color="#60a5fa", width=1.5)
), row=4, col=1)
fig.add_trace(go.Scatter(
    x=df.index, y=df["Signal"],
    name="Signal", line=dict(color="#f472b6", width=1.5)
), row=4, col=1)
fig.add_trace(go.Bar(
    x=df.index, y=df["MACD_Hist"],
    name="Histogram",
    marker_color=["#00d4aa" if v >= 0 else "#ff4d6d" for v in df["MACD_Hist"].fillna(0)]
), row=4, col=1)

fig.update_layout(
    height=960,
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    font=dict(family="monospace", size=12)
)
fig.update_yaxes(showgrid=True, gridcolor="#1e2130")
fig.update_xaxes(showgrid=False)

st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# NORMALIZED RETURNS COMPARISON
# ─────────────────────────────────────────────
st.subheader("📈 Normalized Returns Comparison")

ret_df = pd.DataFrame()
for t, df in data.items():
    base = df["Close"].iloc[0]
    if base > 0:
        ret_df[t] = (df["Close"] / base - 1) * 100

if not ret_df.empty:
    fig_ret = go.Figure()
    colors_list = px.colors.qualitative.Bold
    for i, col in enumerate(ret_df.columns):
        fig_ret.add_trace(go.Scatter(
            x=ret_df.index, y=ret_df[col],
            name=col, mode="lines",
            line=dict(width=2, color=colors_list[i % len(colors_list)])
        ))
    fig_ret.add_hline(y=0, line_dash="dot", line_color="gray")
    fig_ret.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=400,
        yaxis_title="Return %",
        legend=dict(orientation="h")
    )
    st.plotly_chart(fig_ret, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────
# CORRELATION HEATMAP
# ─────────────────────────────────────────────
if len(data) >= 2:
    st.subheader("🔥 Return Correlation Matrix")

    corr_df = ret_df.corr()
    fig_corr = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        template="plotly_dark",
        width=600, height=500
    )
    fig_corr.update_layout(
        paper_bgcolor="#0e1117",
        font=dict(family="monospace")
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    st.divider()

# ─────────────────────────────────────────────
# PORTFOLIO TRACKER
# ─────────────────────────────────────────────
st.subheader("💼 Portfolio Value Tracker")

port_rows = []
for ticker, df in data.items():
    price = float(df["Close"].iloc[-1])
    qty = st.number_input(
        f"{ticker} — Qty",
        min_value=0.0, value=0.0, step=1.0,
        key=f"qty_{ticker}", format="%.2f"
    )
    cost = st.number_input(
        f"{ticker} — Avg Buy Price",
        min_value=0.0, value=price, step=0.01,
        key=f"cost_{ticker}", format="%.2f"
    )
    value = qty * price
    invested = qty * cost
    pnl = value - invested
    pnl_pct = (pnl / invested * 100) if invested > 0 else 0.0

    port_rows.append({
        "Ticker": ticker,
        "Qty": qty,
        "CMP": round(price, 2),
        "Avg Cost": round(cost, 2),
        "Value (₹/$)": round(value, 2),
        "Invested": round(invested, 2),
        "P&L": round(pnl, 2),
        "P&L %": round(pnl_pct, 2)
    })

port_df = pd.DataFrame(port_rows)
st.dataframe(port_df, use_container_width=True)

total_value = port_df["Value (₹/$)"].sum()
total_invested = port_df["Invested"].sum()
total_pnl = port_df["P&L"].sum()
total_pnl_pct = (total_pnl / total_invested * 100) if total_invested > 0 else 0.0

c1, c2, c3 = st.columns(3)
c1.metric("💰 Total Value", f"{total_value:,.2f}")
c2.metric("📥 Total Invested", f"{total_invested:,.2f}")
c3.metric("📊 Total P&L", f"{total_pnl:,.2f}", f"{total_pnl_pct:+.2f}%")

st.divider()

# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
st.subheader("📋 Full Summary")

summary_rows = []
for t, df in data.items():
    price  = float(df["Close"].iloc[-1])
    first  = float(df["Close"].iloc[0])
    ret    = (price / first - 1) * 100
    vol    = float(df["Returns"].std()) * np.sqrt(252) * 100
    rsi    = float(df["RSI"].iloc[-1]) if not np.isnan(df["RSI"].iloc[-1]) else 0.0
    ma50   = float(df["MA50"].iloc[-1]) if not np.isnan(df["MA50"].iloc[-1]) else price
    high52 = float(df["High"].max())
    low52  = float(df["Low"].min())

    summary_rows.append({
        "Ticker": t,
        "Price": round(price, 2),
        f"Return ({period_label}) %": round(ret, 2),
        "Ann. Volatility %": round(vol, 2),
        "RSI": round(rsi, 1),
        "vs MA50": "Above ✅" if price > ma50 else "Below ❌",
        f"{period_label} High": round(high52, 2),
        f"{period_label} Low": round(low52, 2),
    })

summary_df = pd.DataFrame(summary_rows).set_index("Ticker")
st.dataframe(summary_df, use_container_width=True)

st.download_button(
    label="⬇️ Download Summary as CSV",
    data=summary_df.to_csv().encode("utf-8"),
    file_name="stock_summary.csv",
    mime="text/csv"
)

st.success("✅ Global Stock Dashboard Loaded Successfully!")