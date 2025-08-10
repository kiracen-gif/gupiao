
# A股一键分析（AkShare 版）— 输入代码即评分
# 运行：streamlit run app.py
# 部署：Streamlit Community Cloud / Docker（见 README）
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import akshare as ak
import matplotlib.pyplot as plt

st.set_page_config(page_title="A股一键分析 | AkShare", page_icon="📈", layout="wide")
st.title("A股一键分析（AkShare）")

# --------- Utils ---------
@st.cache_data(ttl=3600)
def detect_market(code: str):
    c = code.strip().upper()
    market = None
    if c.endswith((".SH", ".SZ", ".BJ")):
        base = c.split(".")[0]
        market = c.split(".")[1]
        return base, market  # 纯代码, 市场
    if c.startswith("6"):
        return c, "SH"
    if c.startswith(("0","3")):
        return c, "SZ"
    if c.startswith(("4","8")):
        return c, "BJ"
    return c, None

def to_yyyymmdd(d: dt.date) -> str:
    return d.strftime("%Y%m%d")

@st.cache_data(ttl=3600)
def get_stock_hist(symbol_no_suffix: str, start: str, end: str) -> pd.DataFrame:
    df = ak.stock_zh_a_hist(
        symbol=symbol_no_suffix, period="daily",
        start_date=start, end_date=end, adjust="qfq"
    )
    if df is None or df.empty:
        return pd.DataFrame()
    mapping = {"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume"}
    df = df.rename(columns={k:v for k,v in mapping.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open","close","high","low","volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date","open","close","high","low","volume"]]

def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["dif"] = ema12 - ema26
    df["dea"] = df["dif"].ewm(span=9, adjust=False).mean()
    df["macd"] = 2 * (df["dif"] - df["dea"])
    # RSI(14)
    delta = df["close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    rs = up / (down.replace(0, np.nan))
    df["rsi14"] = 100 - (100 / (1 + rs))
    # ATR(14)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.rolling(14).mean()
    # Boll(20,2)
    mid = df["close"].rolling(20).mean()
    std = df["close"].rolling(20).std()
    df["bb_mid"] = mid
    df["bb_up"] = mid + 2*std
    df["bb_dn"] = mid - 2*std
    return df

@st.cache_data(ttl=3600)
def get_industry_name_em(code_no_suffix: str) -> str:
    try:
        base = ak.stock_individual_info_em(symbol=code_no_suffix)
        if base is None or base.empty:
            return ""
        cols = [c.lower() for c in base.columns]
        item_col = base.columns[cols.index("item")] if "item" in cols else base.columns[0]
        val_col  = base.columns[cols.index("value")] if "value" in cols else base.columns[1]
        mask = base[item_col].astype(str).str.contains("行业|板块", regex=True)
        cand = base.loc[mask, val_col].astype(str)
        if len(cand) > 0:
            return cand.iloc[0].strip()
    except Exception:
        pass
    return ""

@st.cache_data(ttl=3600)
def get_industry_hist(industry_name: str, start: str, end: str) -> pd.DataFrame:
    df = ak.stock_board_industry_hist_em(
        symbol=industry_name, period="日k", start_date=start, end_date=end, adjust=""
    )
    if df is None or df.empty:
        return pd.DataFrame()
    mapping = {"日期":"date","收盘":"close"}
    df = df.rename(columns={k:v for k,v in mapping.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.sort_values("date")[["date","close"]].reset_index(drop=True)

def relative_strength(stock_df: pd.DataFrame, ind_df: pd.DataFrame, window=20) -> pd.Series:
    if stock_df.empty or ind_df.empty: 
        return pd.Series(index=stock_df.index, dtype=float)
    s = stock_df.set_index("date")["close"]
    i = ind_df.set_index("date")["close"]
    s_ret = s.pct_change(window)
    i_ret = i.pct_change(window).reindex(s_ret.index).interpolate().bfill().ffill()
    rs = s_ret - i_ret  # 超额收益
    rs = rs.reindex(s_ret.index)
    return rs.reindex(stock_df.index)  # 与原 df 行号对齐

def score_model(stock: pd.DataFrame, industry: pd.DataFrame) -> dict:
    # 缺口保护
    if stock.empty or len(stock) < 60 or "ma60" not in stock.columns:
        return {"trend":0,"momentum":0,"risk":0,"industry":0,"total":0,"verdict":"数据不足，无法评分"}
    last = stock.iloc[-1]

    # 趋势（35）
    trend = 0
    trend += 10 if last["close"] > last["ma20"] else 0
    trend += 10 if last["ma20"] > last["ma60"] else 0
    trend += 10 if last["macd"] > 0 else 0
    trend += 5  if last["close"] >= last["bb_mid"] else 0

    # 动量（25）
    rs20 = relative_strength(stock, industry, 20).iloc[-1] if not industry.empty else np.nan
    mom = 0
    mom += 10 if pd.notna(rs20) and rs20 > 0 else 0
    mom += 10 if 50 <= (last["rsi14"] if pd.notna(last["rsi14"]) else 0) <= 70 else 0
    mom += 5  if last["dif"] > last["dea"] else 0

    # 风险（20）
    risk = 0
    atrp = (last["atr14"] / last["close"]) if last["close"] else np.nan
    if pd.notna(atrp):
        if atrp < 0.02: risk += 10
        elif atrp < 0.04: risk += 6
        elif atrp < 0.06: risk += 3
    risk += 10 if last["close"] > last["ma60"] else 0

    # 行业（20）
    ind = 0
    if not industry.empty:
        industry = industry.copy()
        industry["ma20"] = industry["close"].rolling(20).mean()
        industry["ma60"] = industry["close"].rolling(60).mean()
        if len(industry) > 60:
            il = industry.iloc[-1]
            ind += 10 if il["ma20"] > il["ma60"] else 0
            ind20 = (industry["close"].iloc[-1] / industry["close"].iloc[-20] - 1) * 100 if len(industry) > 20 else np.nan
            ind60 = (industry["close"].iloc[-1] / industry["close"].iloc[-60] - 1) * 100
            if pd.notna(ind20) and ind20 > 0: ind += 5
            if pd.notna(ind60) and ind60 > 0: ind += 5

    total = trend + mom + risk + ind
    if total >= 75:
        verdict = "✅ 值得关注，考虑分批建仓"
    elif total >= 55:
        verdict = "🟨 观望，等待更好的入场信号"
    else:
        verdict = "❌ 不建议介入（除非有基本面明确催化）"
    return {"trend": trend, "momentum": mom, "risk": risk, "industry": ind, "total": total, "verdict": verdict}

# --------- Sidebar ---------
with st.sidebar:
    st.header("设置")
    default_code = "002594"  # 比亚迪
    code_in = st.text_input("股票代码（6位，可带/不带后缀）", default_code)
    colA, colB = st.columns(2)
    with colA:
        start_date = st.date_input("起始日期", dt.date.today() - dt.timedelta(days=365*2))
    with colB:
        end_date = st.date_input("结束日期", dt.date.today())
    run = st.button("分析", type="primary")
    st.caption("提示：接口偶有限频/抖动，建议错峰重试。")

# --------- Main ---------
if run:
    try:
        base_code, market = detect_market(code_in)
        s = to_yyyymmdd(start_date); e = to_yyyymmdd(end_date)
        st.write(f"识别代码：**{base_code}{'.'+market if market else ''}**，区间：{s} → {e}")

        with st.spinner("拉取个股历史..."):
            df = get_stock_hist(base_code, s, e)
            if df.empty:
                st.error("未获取到个股数据，请检查代码或时间区间。")
                st.stop()
            if len(df) < 120:
                st.warning("数据少于 120 根K线，部分指标可能不稳定。")

        with st.spinner("计算指标..."):
            df = calc_indicators(df)

        with st.spinner("识别行业..."):
            industry_name = get_industry_name_em(base_code)
            if industry_name:
                st.write(f"识别到行业：**{industry_name}**")
                ind_df = get_industry_hist(industry_name, s, e)
            else:
                st.warning("未识别到行业，回退到沪深300近似。")
                idx = ak.stock_zh_index_daily(symbol="sh000300")
                idx["date"] = pd.to_datetime(idx["date"])
                ind_df = idx.rename(columns={"close":"close"})[["date","close"]]

        # 对齐行业数据到个股区间
        ind_df = ind_df[(ind_df["date"] >= df["date"].min()) & (ind_df["date"] <= df["date"].max())].copy()
        if ind_df.empty:
            st.error("行业/指数数据对齐失败，请更换时间区间或重试。")
            st.stop()

        score = score_model(df, ind_df)

        # --- Charts ---
        st.subheader("价格与均线 / 布林带")
        fig1, ax1 = plt.subplots(figsize=(11,4))
        ax1.plot(df["date"], df["close"], label="Close")
        ax1.plot(df["date"], df["ma20"], label="MA20")
        ax1.plot(df["date"], df["ma60"], label="MA60")
        ax1.plot(df["date"], df["bb_up"], label="BB_up", linestyle="--")
        ax1.plot(df["date"], df["bb_mid"], label="BB_mid", linestyle="--")
        ax1.plot(df["date"], df["bb_dn"], label="BB_dn", linestyle="--")
        ax1.legend(); ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)

        st.subheader("MACD / RSI / ATR")
        fig2, ax2 = plt.subplots(figsize=(11,3))
        ax2.plot(df["date"], df["macd"], label="MACD")
        ax2.axhline(0, linewidth=1)
        ax2.legend(); ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

        fig3, ax3 = plt.subplots(figsize=(11,3))
        ax3.plot(df["date"], df["rsi14"], label="RSI14")
        ax3.axhline(70, linewidth=1, linestyle="--")
        ax3.axhline(50, linewidth=1, linestyle="--")
        ax3.axhline(30, linewidth=1, linestyle="--")
        ax3.legend(); ax3.grid(True, alpha=0.3)
        st.pyplot(fig3)

        st.subheader("行业指数（对比）")
        fig4, ax4 = plt.subplots(figsize=(11,3))
        ax4.plot(ind_df["date"], ind_df["close"], label="行业/指数收盘")
        ax4.legend(); ax4.grid(True, alpha=0.3)
        st.pyplot(fig4)

        st.subheader("评分与结论")
        st.metric("总分", f"{score['total']:.0f}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("趋势", score["trend"])
        c2.metric("动量", score["momentum"])
        c3.metric("风险", score["risk"])
        c4.metric("行业", score["industry"])
        # 结果条
        if "观望" in score["verdict"]:
            st.warning(score["verdict"])
        elif "不建议" in score["verdict"]:
            st.error(score["verdict"])
        else:
            st.success(score["verdict"])

        st.caption("声明：本工具仅供学习与参考，不构成投资建议。")

    except Exception as e:
        st.exception(e)
else:
    st.info("在左侧输入代码并点击【分析】开始。示例：002594（比亚迪）、600519（贵州茅台）、300750（宁德时代）。")
