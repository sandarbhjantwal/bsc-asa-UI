import numpy as np
import pandas as pd
from datetime import datetime
from pandas.tseries.offsets import BDay
import warnings
import yfinance as yf

# ML/DL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU

# ILP Solver
from pulp import (
    LpProblem, LpVariable, lpSum, LpMaximize, LpStatus,
    LpInteger, LpContinuous, PULP_CBC_CMD
)

warnings.filterwarnings("ignore")

# ----------------- Utility Functions -----------------
TRADING_DAYS = 252
RISK_FREE_ANNUAL = 0.06

def annualize(r, periods_per_year=TRADING_DAYS):
    """Annualize mean of a series of period returns."""
    return (1 + r.mean())**periods_per_year - 1

def sharpe(r, riskfree_rate=RISK_FREE_ANNUAL, periods_per_year=TRADING_DAYS):
    """Sharpe ratio: expects r as a series of daily returns."""
    rf_per_period = (1 + riskfree_rate) ** (1 / periods_per_year) - 1
    excess_ret = r - rf_per_period
    ann_ex_ret = annualize(excess_ret, periods_per_year)
    ann_vol = excess_ret.std() * np.sqrt(periods_per_year)
    return ann_ex_ret / ann_vol if ann_vol != 0 else 0.0

def safe_float(x):
    if pd.isna(x) or np.isinf(x):
        return 0.0
    return float(x)

def format_symbol(s: str) -> str:
    s = s.strip().upper()
    if not s.endswith(".NS") and not s.endswith(".BO"):
        s += ".NS"
    return s

# ----------------- Forecast Models -----------------
def predict_arima(series, horizon):
    try:
        model = ARIMA(series, order=(1, 1, 1))
        res = model.fit()
        fc = res.forecast(steps=horizon)
        return float(fc.iloc[-1])
    except Exception:
        return float(series.iloc[-1])

def predict_var(df, horizon):
    try:
        model = VAR(df)
        res = model.fit(maxlags=2)
        fc = res.forecast(df.values[-res.k_ar:], steps=horizon)
        out = pd.DataFrame(fc, columns=df.columns).iloc[-1]
        return float(out.iloc[0])
    except Exception:
        return float(df.iloc[-1, 0])

def predict_lstm(series, horizon):
    try:
        data = series.values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(data)

        lookback = 60
        if len(scaled) <= lookback:
            return float(series.iloc[-1])

        X, y = [], []
        for i in range(lookback, len(scaled)):
            X.append(scaled[i - lookback:i, 0])
            y.append(scaled[i, 0])
        X, y = np.array(X), np.array(y)
        X = X.reshape((X.shape[0], X.shape[1], 1))

        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
            LSTM(50),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X, y, epochs=3, batch_size=32, verbose=0)

        window = scaled[-lookback:].copy()
        for _ in range(horizon):
            inp = window.reshape(1, lookback, 1)
            pred_scaled = model.predict(inp, verbose=0)
            window = np.vstack([window[1:], pred_scaled])

        pred = scaler.inverse_transform(window[-1].reshape(-1, 1))
        return float(pred[-1, 0])
    except Exception:
        return float(series.iloc[-1])

def predict_gru(series, horizon):
    try:
        data = series.values.reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(data)

        lookback = 60
        if len(scaled) <= lookback:
            return float(series.iloc[-1])

        X, y = [], []
        for i in range(lookback, len(scaled)):
            X.append(scaled[i - lookback:i, 0])
            y.append(scaled[i, 0])
        X, y = np.array(X), np.array(y)
        X = X.reshape((X.shape[0], X.shape[1], 1))

        model = Sequential([
            GRU(50, return_sequences=True, input_shape=(X.shape[1], 1)),
            GRU(50),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X, y, epochs=3, batch_size=32, verbose=0)

        window = scaled[-lookback:].copy()
        for _ in range(horizon):
            inp = window.reshape(1, lookback, 1)
            pred_scaled = model.predict(inp, verbose=0)
            window = np.vstack([window[1:], pred_scaled])

        pred = scaler.inverse_transform(window[-1].reshape(-1, 1))
        return float(pred[-1, 0])
    except Exception:
        return float(series.iloc[-1])

# ----------------- ILP Solver -----------------
def solve_ilp(R, prices, budget,
              max_alloc_frac=0.30,
              risk_aversion=0.5,
              min_invest_frac=0.95,
              time_limit=60):
    S = list(R.columns)
    if not S:
        return "NoSymbols", {}, 0.0

    T = len(R)
    mu_daily = R.mean(axis=0)

    m = LpProblem("ILP_Portfolio", LpMaximize)
    sh = {s: LpVariable(f"sh_{s}", lowBound=0, cat=LpInteger) for s in S}
    z = LpVariable("z_daily", lowBound=-1e9, upBound=1e9, cat=LpContinuous)
    u = {t: LpVariable(f"u_{t}", lowBound=0, cat=LpContinuous) for t in range(T)}

    notional = lpSum(prices[s] * sh[s] for s in S)
    m += notional <= budget
    m += notional >= min_invest_frac * budget

    for s in S:
        m += prices[s] * sh[s] <= max_alloc_frac * budget

    m += z == lpSum(safe_float(mu_daily[s]) * prices[s] * sh[s] for s in S) / budget

    Rvals = R.values
    col_idx = {s: i for i, s in enumerate(S)}
    for t in range(T):
        expr_t = lpSum(safe_float(Rvals[t, col_idx[s]]) * prices[s] * sh[s] for s in S) / budget
        m += u[t] >= expr_t - z
        m += u[t] >= -expr_t + z

    m += z - risk_aversion * (lpSum(u[t] for t in u) / T)

    solver = PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    m.solve(solver)

    status = LpStatus[m.status]
    opt_shares = {s: int(round(sh[s].value() or 0)) for s in S}
    invested = sum(prices[s] * opt_shares[s] for s in S)
    return status, opt_shares, invested

# ----------------- Main -----------------
def main():
    symin = input("Enter NSE stock symbols (comma-separated): ").strip()
    symbols = [format_symbol(s) for s in symin.split(",") if s.strip()]
    budget = float(input("Enter total investment budget in INR: ").strip())
    horizon = int(input("Prediction horizon in days (default 1): ") or 1)

    risk_multiplier = float(input("Risk multiplier (default 1.0): ") or 1.0)

    prices, preds, rets_total, rets_daily = {}, {}, {}, {}
    all_returns = pd.DataFrame()

    print("\n[Info] Running ensemble prediction...")

    for s in symbols:
        tkr = yf.Ticker(s)
        hist = tkr.history(period="1y")["Close"]
        if len(hist) < 100:
            print(f"[Warning] Skipping {s} (not enough data)")
            continue

        last_price = float(hist.iloc[-1])

        arima_pred = predict_arima(hist, horizon)
        var_pred = predict_var(hist.to_frame(), horizon)
        lstm_pred = predict_lstm(hist, horizon)
        gru_pred = predict_gru(hist, horizon)

        preds_raw = np.array([arima_pred, var_pred, lstm_pred, gru_pred], dtype=float)
        pred_price_raw = float(np.nanmean(preds_raw))

        total_ret = (pred_price_raw - last_price) / last_price
        scaled_ret = total_ret * risk_multiplier
        pred_price = last_price * (1 + scaled_ret)

        daily_ret = (1 + scaled_ret) ** (1.0 / horizon) - 1.0 if horizon > 0 else 0.0

        prices[s] = last_price
        preds[s] = pred_price
        rets_total[s] = scaled_ret
        rets_daily[s] = daily_ret
        all_returns[s] = hist.pct_change().dropna()

    if all_returns.empty:
        print("[Error] No valid symbols. Exiting.")
        return

    last_date = all_returns.index[-1]
    target_date = last_date + BDay(horizon)

    df_pred = pd.DataFrame({
        "LastPrice": prices,
        "PredPrice": preds,
        "PredTotalRet": rets_total,
        "PredDailyRet": rets_daily
    })

    print("\n[Diagnostics] Predictions:")
    print(df_pred.round(6))
    print(f"\n[Info] Last trading date: {last_date.date()}")
    print(f"[Info] Target prediction date: {target_date.date()}")

    status, opt_shares, invested = solve_ilp(all_returns, prices, budget)

    print(f"\n[ILP] Status: {status}")
    if invested > 0:
        print(f"\nInvested: ₹{invested:,.2f} | Budget: ₹{budget:,.2f} | Cash leftover: ₹{budget - invested:,.2f}\n")
        print("Optimal Share Allocation:")
        for s, q in opt_shares.items():
            if q > 0:
                frac = (prices[s] * q) / invested
                print(f"  {s:>10} : {q:>6} shares | ₹{prices[s]*q:,.2f} | Allocation: {frac*100:.2f}%")

        chosen = [s for s, q in opt_shares.items() if q > 0]
        port_daily = (all_returns[chosen] * [(opt_shares[s] * prices[s]) / invested for s in chosen]).sum(axis=1)

        port_ann_return = annualize(port_daily)
        port_vol = port_daily.std() * np.sqrt(TRADING_DAYS)
        port_sharpe = sharpe(port_daily)

        print("\n[Portfolio Metrics]")
        print(f"Expected Annual Return : {port_ann_return*100:.2f}%")
        print(f"Annual Volatility      : {port_vol*100:.2f}%")
        print(f"Sharpe Ratio           : {port_sharpe:.2f}")

        print("\n[ILP Analysis]")
        print("- Budget respected")
        print("- Max allocation per stock ≤ 30% of budget")
        print("- Min 95% investment constraint applied")
        print("- Risk aversion penalized volatility")

if __name__ == "__main__":
    main()
