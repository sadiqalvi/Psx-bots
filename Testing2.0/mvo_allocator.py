"""
mvo_allocator.py

Standalone Mean-Variance optimizer that:
 - reads IND_CSV (today's scores) and OHLCV_CSV (historical returns),
 - computes μ (combined model+hist) and Σ (Ledoit-Wolf shrinkage),
 - solves a long-only MVO QP with per-stock cap,
 - writes mvo_weights.csv with target weights.

Dependencies:
    pip install pandas numpy scikit-learn cvxpy osqp
"""

import os
import numpy as np
import pandas as pd

# For shrinkage covariance
from sklearn.covariance import LedoitWolf

# Convex optimization
import cvxpy as cp

from pathlib import Path

# ---------- CONFIG ----------
SCRIPT_DIR = Path(__file__).parent
IND_CSV = str(SCRIPT_DIR / "stock_indicators_volume.csv")    # your indicators / scores file (update if different)
OHLCV_CSV = str(SCRIPT_DIR / "stock_prices_volume.csv")       # historical OHLCV file with 'Symbol','Date','Close' rows
OUT_CSV = str(SCRIPT_DIR / "mvo_weights.csv")

COV_WINDOW_DAYS = 63          # covariance lookback window (trading days)
MU_HIST_WINDOW = 21           # historic mean return window (days)
ALPHA_MODEL = 0.6             # blend: mu = alpha_model*mu_model + (1-alpha)*mu_hist
RISK_AVERSION = 2.0           # gamma in objective (larger -> more conservative)
MAX_WEIGHT = 0.08             # max weight per asset (8%)
MIN_WEIGHT = 0.0
TARGET_VOL_ANN = 0.12         # optional: if you want to scale to a target vol (annualized)
TRADING_DAYS_PER_YEAR = 252
# ----------------------------

def load_indicators(ind_csv=IND_CSV):
    df = pd.read_csv(ind_csv)
    # Expect 'Symbol' and 'Total_Score' columns
    if 'Symbol' not in df.columns or 'Total_Score' not in df.columns:
        raise ValueError("IND_CSV must contain Symbol and Total_Score columns")
    # pick the latest date's rows (if Date present)
    # pick the latest date's rows (if Date present)
    if 'Date' in df.columns:
        # Convert to datetime to match robustness
        try:
            df['Date_dt'] = pd.to_datetime(df['Date'], errors='coerce')
            latest = df['Date_dt'].max()
            df = df[df['Date_dt'] == latest].copy()
        except:
            latest = df['Date'].max()
            df = df[df['Date'] == latest].copy()

    # Fallback if Total_Score is missing or all NaN/empty
    if 'Total_Score' not in df.columns or df['Total_Score'].isnull().all():
        print("⚠️ Total_Score column empty/missing in indicators. Trying fallback to Total_Score_ML...")
        if 'Total_Score_ML' in df.columns:
            df['Total_Score'] = df['Total_Score_ML']
        elif 'Total_Score_BUYUP' in df.columns:
            df['Total_Score'] = df['Total_Score_BUYUP']
        else:
            print("⚠️ No score columns found! Using default 0.5")
            df['Total_Score'] = 0.5

    return df[['Symbol', 'Total_Score']].dropna()

def load_price_matrix(ohlcv_csv=OHLCV_CSV, symbols=None, window=COV_WINDOW_DAYS+10, min_rows_required=20):
    """
    Robust loader:
      - parse Date,
      - normalize Symbol strings,
      - attempt to filter to requested symbols but fall back to full OHLCV if filtering
        yields too few historical rows.
    Returns: pivot DataFrame (index=Date, columns=Symbol, values=Close)
    """
    df = pd.read_csv(ohlcv_csv, parse_dates=['Date'])
    # clean symbol strings
    df['Symbol'] = df['Symbol'].astype(str).str.strip()
    original_rows = len(df)

    # if user requested symbols, normalize and filter
    if symbols is not None:
        cleaned_symbols = [str(s).strip() for s in symbols]
        df_f = df[df['Symbol'].isin(cleaned_symbols)].copy()
        filtered_rows = len(df_f)
        unique_dates = df_f['Date'].nunique()
        print(f"load_price_matrix: requested {len(cleaned_symbols)} symbols -> filtered rows {filtered_rows} (orig {original_rows}), unique dates {unique_dates}")
        # if the filtered DF is too small (few dates), fall back to using the whole OHLCV (so we can still compute covariance)
        if filtered_rows == 0 or unique_dates < min_rows_required:
            print("⚠️ Filtered OHLCV has too little history for requested symbols -> falling back to full OHLCV dataset (will subset columns later).")
            df_f = df.copy()
        df = df_f

    # ensure no duplicate symbol/date pairs
    df = df.drop_duplicates(subset=['Date', 'Symbol'], keep='last')
    pivot = df.pivot_table(index='Date', columns='Symbol', values='Close', aggfunc='last').sort_index()

    # if symbols were provided, try to keep requested symbol order and warn about missing symbols
    if symbols is not None:
        cleaned_symbols = [str(s).strip() for s in symbols]
        missing = [s for s in cleaned_symbols if s not in pivot.columns]
        if missing:
            print(f"⚠️ Missing historical OHLCV columns for symbols: {missing} (they will be ignored by MVO).")
        # reorder to requested symbols that are present
        present = [s for s in cleaned_symbols if s in pivot.columns]
        pivot = pivot.reindex(columns=present)

    # keep most recent rows up to window
    pivot = pivot.tail(window)
    print(f"load_price_matrix: returning pivot shape {pivot.shape} (rows x cols)")
    return pivot



def compute_returns_matrix(price_mat):
    # compute daily returns (pct change)
    R = price_mat.pct_change().dropna(how='all')
    return R

def compute_mu_sigma(R, model_scores, mu_hist_window=MU_HIST_WINDOW):
    # R: DataFrame of returns indexed by date, columns=symbols
    symbols = R.columns.tolist()
    # hist mu: mean of last mu_hist_window returns (daily)
    mu_hist = R.tail(mu_hist_window).mean()
    # convert to daily mu model from scores: as a simple mapping, we'll scale scores into expected daily return
    # Here: assume that Total_Score in [0,1]; map to small expected daily return centered at 0:
    # mu_model_daily = (score - 0.5) * scale_factor_daily
    scale_factor_daily = 0.002  # tune: 0.2% daily for a score=1 -> conservative
    mu_model_daily = pd.Series({s: (model_scores.get(s, 0.0) - 0.5) * scale_factor_daily for s in symbols})
    # blend hist + model
    mu_blend = ALPHA_MODEL * mu_model_daily + (1.0 - ALPHA_MODEL) * mu_hist.reindex(symbols).fillna(0.0)
    # covariance via Ledoit-Wolf (shrinkage)
    lw = LedoitWolf()
    R_clean = R.fillna(0.0).values  # shape (T, n)
    try:
        lw.fit(R_clean)
        Sigma = lw.covariance_
    except Exception:
        # fallback: sample covariance
        Sigma = np.cov(R_clean.T)
    # ensure Sigma corresponds to symbols order
    return mu_blend, Sigma, symbols

def solve_mvo(mu_daily, Sigma, symbols,
              risk_aversion=RISK_AVERSION, max_weight=MAX_WEIGHT):
    n = len(symbols)
    mu = mu_daily.values  # daily expected returns
    # annualize mu and sigma inside objective? We'll keep daily units and use gamma consistent
    # cvxpy variable
    w = cp.Variable(n)
    Sigma_cvx = cp.Constant(Sigma)
    # objective: maximize mu^T w - (gamma/2) w^T Sigma w  => minimize -mu^T w + (gamma/2) w^T Sigma w
    objective = cp.Maximize(mu.T @ w - 0.5 * risk_aversion * cp.quad_form(w, Sigma_cvx))
    constraints = [
        cp.sum(w) == 1.0,
        w >= MIN_WEIGHT,
        w <= max_weight
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP, verbose=False)
    w_opt = np.maximum(np.array(w.value).flatten(), 0.0)
    # normalize to sum to 1 (numerical safety)
    if w_opt.sum() <= 0:
        w_opt = np.ones(n) / n
    else:
        w_opt = w_opt / w_opt.sum()
    return pd.Series(w_opt, index=symbols)

def scale_to_target_vol(w, Sigma, target_vol_ann=TARGET_VOL_ANN):
    port_var = w.values @ Sigma @ w.values.T
    port_vol_ann = np.sqrt(port_var) * np.sqrt(TRADING_DAYS_PER_YEAR)
    if port_vol_ann <= 0:
        return w
    scale = target_vol_ann / port_vol_ann
    # scale weights and renormalize (no leverage allowed here; cap to 1)
    w_scaled = w * scale
    w_scaled = w_scaled.clip(lower=MIN_WEIGHT, upper=1.0)
    if w_scaled.sum() <= 0:
        return w
    return w_scaled / w_scaled.sum()

def main():
    print("Loading indicators...")
    ind = load_indicators(IND_CSV)
    symbols = ind['Symbol'].astype(str).str.strip().tolist()

    print(f"Requesting MVO for {len(symbols)} symbols (sample: {symbols[:8]})")
    print("Loading price matrix...")
    price_mat = load_price_matrix(OHLCV_CSV, symbols=symbols, window=COV_WINDOW_DAYS + 30)
    R = compute_returns_matrix(price_mat)

    print(f"Initial returns matrix shape: {R.shape} (rows x cols)")
    if R.shape[0] < max(10, COV_WINDOW_DAYS // 2):
        # attempt fallback: read full OHLCV, then subset columns by available symbols
        print("⚠️ Price matrix too short, trying fallback: expand OHLCV read without symbol filter...")
        full_mat = load_price_matrix(OHLCV_CSV, symbols=None, window=(COV_WINDOW_DAYS + 30) * 3, min_rows_required=5)
        avail_syms = [s for s in symbols if s in full_mat.columns]
        print(f"Available symbols after fallback intersection: {len(avail_syms)} (sample: {avail_syms[:8]})")
        if not avail_syms:
            raise RuntimeError(
                f"Not enough OHLCV data for requested symbols (no intersection). Symbols requested: {len(symbols)}. OHLCV columns available: {list(full_mat.columns)[:20]} ...")
        price_mat = full_mat.reindex(columns=avail_syms).dropna(how='all')
        R = compute_returns_matrix(price_mat)
        print(f"Fallback returns shape: {R.shape}")
        if R.shape[0] < max(10, COV_WINDOW_DAYS // 2):
            raise RuntimeError(
                f"Not enough historical return rows to estimate covariance after fallback. Returns shape: {R.shape}. Check OHLCV file and symbol matching.")

    # model scores from indicators (ensure indexable mapping)
    model_scores = dict(zip(ind['Symbol'].astype(str).str.strip().tolist(), ind['Total_Score'].tolist()))

    print("Estimating mu and Sigma...")
    mu_daily, Sigma, sym_order = compute_mu_sigma(R, model_scores)

    # defensive: make sure sym_order is a list and intersects with R.columns
    sym_order = [str(s).strip() for s in list(sym_order)]
    present = [s for s in sym_order if s in R.columns]
    if not present:
        raise RuntimeError(f"No overlap between sym_order and returns columns. sym_order sample: {sym_order[:10]}, returns columns sample: {list(R.columns)[:10]}")

    if len(present) < len(sym_order):
        missing = [s for s in sym_order if s not in present]
        print(f"⚠️ Dropping symbols missing in returns: {missing[:10]}")

    # subset mu & Sigma to present symbols (and convert to consistent types)
    mu_daily = mu_daily.reindex(present).fillna(0.0)
    Sigma = pd.DataFrame(Sigma, index=sym_order, columns=sym_order).reindex(index=present, columns=present).fillna(np.nan)

    # drop any symbols with NaNs in Sigma (insufficient data) - warn user
    nan_rows = np.unique(np.where(np.isnan(Sigma.values))[0])
    if len(nan_rows) > 0:
        drop_syms = [Sigma.index[i] for i in nan_rows]
        print(f"⚠️ Removing symbols with NaN in covariance matrix (insufficient history): {drop_syms[:10]}")
        keep = [s for s in Sigma.index if s not in drop_syms]
        if not keep:
            raise RuntimeError("After removing NaN covariance symbols there are no symbols left for MVO.")
        Sigma = Sigma.reindex(index=keep, columns=keep)
        mu_daily = mu_daily.reindex(keep).fillna(0.0)
        present = keep

    # final symbol order used for optimization
    sym_order = present
    print(f"Solving MVO for {len(sym_order)} symbols (sample: {sym_order[:8]})")

    # call solver (expecting pd.Series or np.array)
    w_mvo = solve_mvo(mu_daily.reindex(sym_order).fillna(0.0), Sigma, sym_order)

    # defensive: if solver fails or returns None/zeros, fallback to risk-parity
    if w_mvo is None:
        print("⚠️ MVO solver returned None. Falling back to inverse-volatility weights.")
        w_mvo = None

    # scale to target vol if valid
    if w_mvo is not None:
        try:
            w_mvo = pd.Series(w_mvo, index=sym_order).astype(float)
        except Exception:
            # if solver returns array-like without index, coerce
            w_mvo = pd.Series(np.asarray(w_mvo).flatten(), index=sym_order).astype(float)
    # build RP fallback / comparison
    sigma_diag = np.sqrt(np.diag(Sigma.values))
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_vol = 1.0 / sigma_diag
    inv_vol = np.where(np.isfinite(inv_vol), inv_vol, 0.0)
    w_rp = pd.Series(inv_vol, index=sym_order)
    if w_rp.sum() > 0:
        w_rp = w_rp / w_rp.sum()
    else:
        w_rp = pd.Series(np.ones(len(sym_order)) / len(sym_order), index=sym_order)

    # if MVO failed, use RP as final weights
    if w_mvo is None or (isinstance(w_mvo, pd.Series) and w_mvo.sum() <= 0):
        print("Using risk-parity weights because MVO failed or produced invalid weights.")
        w_mvo = w_rp.copy()
        w_scaled = w_mvo.copy()
    else:
        # scale to target vol (annualized) and produce a Series
        w_scaled = scale_to_target_vol(w_mvo, Sigma)
        if not isinstance(w_scaled, pd.Series):
            w_scaled = pd.Series(w_scaled, index=sym_order)

    # prepare output DataFrame
    out = pd.DataFrame({
        'Symbol': sym_order,
        'MVO_Weight': w_mvo.reindex(sym_order).fillna(0.0).values,
        'MVO_Weight_ScaledVol': w_scaled.reindex(sym_order).fillna(0.0).values,
        'RP_Weight': w_rp.reindex(sym_order).fillna(0.0).values,
        'Mu_Daily': mu_daily.reindex(sym_order).fillna(0.0).values,
        'Sigma_Daily': np.sqrt(np.diag(Sigma.reindex(index=sym_order, columns=sym_order).values))
    })

    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} with {len(out)} symbols.")

if __name__ == "__main__":
    main()
