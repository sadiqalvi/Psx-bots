##12/Oct/2025 have added the correct code for continous feature file and preservation of indicators

# ===========================
# SECTION 1: Imports & Configs
# ===========================
import os, math
import time
import numpy as np
import pandas as pd
import yfinance as yf
# ---- Replace duplicate/fragmented datetime imports with this single line near the top ----
from datetime import datetime, date, timedelta, timezone
from ta.volume import MFIIndicator, OnBalanceVolumeIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.trend import MACD, SMAIndicator
from ta.momentum import RSIIndicator, StochRSIIndicator
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
import numpy as np
import cvxpy as cp
import sys
from tqdm import tqdm
from jinja2 import Template
from concurrent.futures import ThreadPoolExecutor, as_completed
# Requires scipy.stats; install if missing: pip install scipy
import scipy.stats as ss
import time
import json
from decimal import Decimal, ROUND_DOWN
from dateutil import parser  # For flexible date parsing
# ---------------- Weight files & safe startup loading ----------------
# Define canonical weight file names up-front so any later code can reference them
WEIGHTS_FILE = "learned_weights.json"          # legacy / canonical combined file (kept for compatibility)
WEIGHTS_FILE_ML = "learned_weights_ml.json"    # ML-specific weights
WEIGHTS_FILE_BUYUP = "learned_weights_buyup.json"  # Buying-on-up strategy weights
MAX_POS_CONCENTRATION = 0.06  # 6% max portfolio concentration per position

# Unified default_weights (union of indicators used by both strategies)
default_weights = {
    'Mu_Norm': 0.0,
    'MACD_Norm': 0.0,
    'Gap_Up': 0.0,
    'RSI_Norm': 0.0,
    'StochRSI_Norm': 0.0,
    'MFI_Norm': 0.0,
    'ATR_Score': 0.0,
    'BB_PctB_Norm': 0.0,
    'Liquidity_Score': 0.0,
    'OBV_Score': 0.0
}

# ------------------- Weight files & safe startup loading (single authoritative block) -------------------
# PLACE THIS ONCE: right after imports at top of testing2.0.py

WEIGHTS_FILE = "learned_weights.json"            # legacy combined file (optional)
WEIGHTS_FILE_ML = "learned_weights_ml.json"      # ML-specific learned weights
WEIGHTS_FILE_BUYUP = "learned_weights_buyup.json"  # BuyUp strategy learned weights

# canonical default weights (expand/tune as needed)
# canonical default weights (expand/tune as needed)
default_weights = {
    'Mu_Norm': 0.0,
    'MACD_Norm': 0.0,
    'Gap_Up': 0.0,
    'RSI_Norm': 0.0,
    'StochRSI_Norm': 0.0,
    'MFI_Norm': 0.0,
    'ATR_Score': 0.0,
    'BB_PctB_Norm': 0.0,
    'Liquidity_Score': 0.0,
    'OBV_Score': 0.0
}





def _load_or_init_strategy_weights(path, fallback_weights):
    """Load JSON file or return a copy of fallback_weights."""
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ Failed to load {path}: {e} — falling back to base weights")
            return fallback_weights.copy()
    else:
        return fallback_weights.copy()


def _safe_write(path, payload):
    """Write JSON payload to path with a single rotating backup."""
    try:
        backup_path = path + ".bak"
        if os.path.exists(path):
            try:
                # Replace the single .bak file, not create a new timestamped one
                os.replace(path, backup_path)
            except Exception as e:
                print(f"⚠️ Could not create backup {backup_path}: {e}")
                pass  # Continue to write anyway

        with open(path, 'w') as wf:
            json.dump(payload, wf, indent=2)

    except Exception as e:
        print(f"⚠️ Could not persist {path}: {e}")

# === Startup load ===
# 1) Try legacy combined weights if present; else use defaults
if os.path.exists(WEIGHTS_FILE):
    try:
        with open(WEIGHTS_FILE, 'r') as f:
            weights = json.load(f)
    except Exception as e:
        print(f"⚠️ Failed to load {WEIGHTS_FILE}: {e}")
        weights = default_weights.copy()
else:
    weights = default_weights.copy()

# 2) Load strategy-specific blobs (fallback to base 'weights')
weights_ml = _load_or_init_strategy_weights(WEIGHTS_FILE_ML, weights)
weights_buyup = _load_or_init_strategy_weights(WEIGHTS_FILE_BUYUP, weights)

# 3) Ensure continuous keys exist
for d in (weights, weights_ml, weights_buyup):
    d.setdefault('Mu_21d', 0.10)
    d.setdefault('Sigma_21d', 0.10)

# 4) Persist canonical files (safe backups) so tooling sees consistent files
_safe_write(WEIGHTS_FILE, weights)
_safe_write(WEIGHTS_FILE_ML, weights_ml)
_safe_write(WEIGHTS_FILE_BUYUP, weights_buyup)

# 5) Small helpers to read floats safely elsewhere in the code
def weight_get(k, default=0.0):
    try:
        return float(weights.get(k, default))
    except Exception:
        return float(default)

def weight_get_ml(k, default=0.0):
    try:
        return float(weights_ml.get(k, default))
    except Exception:
        return float(default)

def weight_get_buyup(k, default=0.0):
    try:
        return float(weights_buyup.get(k, default))
    except Exception:
        return float(default)

# Optional: function to reload weights from disk at runtime (useful for live tuning)
def reload_weights_from_disk():
    global weights, weights_ml, weights_buyup
    try:
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE, 'r') as f:
                weights = json.load(f)
        else:
            weights = default_weights.copy()
    except Exception:
        weights = default_weights.copy()

    weights_ml = _load_or_init_strategy_weights(WEIGHTS_FILE_ML, weights)
    weights_buyup = _load_or_init_strategy_weights(WEIGHTS_FILE_BUYUP, weights)
    for d in (weights, weights_ml, weights_buyup):
        d.setdefault('Mu_21d', 0.10)
        d.setdefault('Sigma_21d', 0.10)
    return weights, weights_ml, weights_buyup

# quick sanity-print (safe): remove or comment in production
try:
    print(f"✅ Weights loaded: base keys={len(weights)} ml={len(weights_ml)} buyup={len(weights_buyup)}")
except Exception:
    pass
# ----------------------------------------------------------------------------------------
# === Reinforce Top Binary Conditions (Weekly Boost) - filtered to binary conditions only ===
try:
    perf_df = pd.read_csv("condition_performance.csv")
    # Only keep conditions that are in our binary/default set (avoid Mu/Sigma etc.)
    condition_keys = set(default_weights.keys())
    perf_bin = perf_df[perf_df['Condition'].isin(condition_keys)].copy()

    if perf_bin.empty:
        print("⚠️ No binary condition performance rows found; skipping binary boosters.")
    else:
        top_conditions = perf_bin.sort_values(by="Win_Rate_%", ascending=False).head(3)['Condition'].tolist()
        bottom_conditions = perf_bin.sort_values(by="Win_Rate_%", ascending=True).head(2)['Condition'].tolist()

        for cond in top_conditions:
            if cond in weights:
                weights[cond] = round(weights[cond] * 1.05, 4)  # Increase influence by 5%

        for cond in bottom_conditions:
            if cond in weights:
                weights[cond] = round(weights[cond] * 0.95, 4)  # Decrease influence by 5%

        print(f"🔥 Boosted (1.05x) weights for: {top_conditions}")
        for cond in bottom_conditions:
            print(f"📉 Penalized (0.95x) {cond}")

except FileNotFoundError:
    print("⚠️ condition_performance.csv not found — binary reinforcement skipped.")
except Exception as e:
    print(f"⚠️ Reinforcement failed: {e}")

# === Continuous feature performance tracker & conservative weight updater ===


CONT_PERF_FILE = "continuous_feature_perf.csv"

def compute_continuous_perf_and_update(ind_csv=None, price_csv=None,
                                       features=('mu_score', 'sigma_score'),
                                       horizon_days=5,
                                       lookback_days=7,
                                       lr=0.05, ema_alpha=0.25, w_min=0.01, w_max=2.0):
    """
    Compute performance stats (IC, quantile edge) for continuous features
    and perform a conservative, smoothed weight update for Mu/Sigma keys.

    Defaults are resolved at runtime so this function may be declared before
    IND_CSV / OHLCV_CSV are defined elsewhere in the file.
    """
    # runtime defaults
    if ind_csv is None:
        ind_csv = globals().get('IND_CSV', 'stock_indicators_2.2.csv')
    if price_csv is None:
        price_csv = globals().get('OHLCV_CSV', 'stock_prices_2.2.csv')

    # ensure scipy.stats present
    try:
        _ = ss.spearmanr
    except Exception:
        print("⚠️ compute_continuous_perf_and_update requires scipy.stats (ss). Please pip install scipy")
        # still create empty file so operator sees it exists
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    # load indicator and price files
    try:
        df_ind = pd.read_csv(ind_csv)
        df_ind['Date'] = pd.to_datetime(df_ind['Date'], format='mixed')
    except Exception as e:
        print(f"⚠️ Could not read indicators for continuous perf: {e}")
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    try:
        df_price = pd.read_csv(price_csv)
        df_price['Date'] = pd.to_datetime(df_price['Date'], format='mixed')
    except Exception as e:
        print(f"⚠️ Could not read prices for continuous perf: {e}")
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    # pivot prices Date x Symbol
    try:
        pivot = df_price.pivot(index='Date', columns='Symbol', values='Close').sort_index()
    except Exception as e:
        print(f"⚠️ Could not build price pivot: {e}")
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    # ensure weights dict exists (fallback to WEIGHTS_FILE or default_weights)
    # ensure global weight blobs exist (use the ones loaded at startup)
    global weights, weights_ml, weights_buyup

    # If for some reason they are missing (edge case), initialize them from defaults
    if 'weights' not in globals():
        weights = default_weights.copy()
        weights.setdefault('Mu_21d', 0.10)
        weights.setdefault('Sigma_21d', 0.10)
    if 'weights_ml' not in globals():
        weights_ml = weights.copy()
        weights_ml.setdefault('Mu_21d', 0.10)
        weights_ml.setdefault('Sigma_21d', 0.10)
    if 'weights_buyup' not in globals():
        weights_buyup = weights.copy()
        weights_buyup.setdefault('Mu_21d', 0.10)
        weights_buyup.setdefault('Sigma_21d', 0.10)

    # Local convenience getters if needed inside this function
    def weight_get_local(k, default=0.0):
        try:
            return float(weights.get(k, default))
        except Exception:
            return float(default)

    # evaluation dates (unique indicator dates) — normalized to dates
    eval_dates = sorted(pd.to_datetime(df_ind['Date']).dt.normalize().unique())
    if not eval_dates:
        print("⚠️ No indicator dates available for continuous perf.")
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    recent_dates = eval_dates[-lookback_days:]
    results_rows = []

    # feature -> weight key mapping
    feature_to_weight_key = {'mu_score': 'Mu_21d', 'sigma_score': 'Sigma_21d',
                             'Mu_21d': 'Mu_21d', 'Sigma_21d': 'Sigma_21d'}

    # minimum samples necessary to update weights (match your previous check)
    min_samples = 30

    for d_date in recent_dates:
        if d_date not in pivot.index:
            # if price for that date not available skip
            continue

        idx = pivot.index.get_loc(d_date)
        if idx + horizon_days >= len(pivot.index):
            continue
        target_date = pivot.index[idx + horizon_days]

        prices_d = pivot.loc[d_date]
        prices_t = pivot.loc[target_date]
        fwd_ret = (prices_t - prices_d) / prices_d  # Series indexed by Symbol

        # get indicator slice for that date
        ind_slice = df_ind[pd.to_datetime(df_ind['Date']).dt.normalize() == d_date].set_index('Symbol', drop=False)

        if ind_slice.empty:
            continue

        for feat in features:
            if feat not in ind_slice.columns:
                continue
            feat_series = ind_slice[feat].astype(float)
            combined = pd.DataFrame({'feat': feat_series, 'fwd': fwd_ret}).dropna()
            N = combined.shape[0]

            # compute stats
            try:
                ic_spear = ss.spearmanr(combined['feat'], combined['fwd']).correlation
            except Exception:
                ic_spear = float('nan')
            try:
                ic_pear = ss.pearsonr(combined['feat'], combined['fwd'])[0]
            except Exception:
                ic_pear = float('nan')

            q_hi = combined['feat'].quantile(0.8)
            q_lo = combined['feat'].quantile(0.2)
            top_mean = combined[combined['feat'] >= q_hi]['fwd'].mean()
            bot_mean = combined[combined['feat'] <= q_lo]['fwd'].mean()
            edge = float((top_mean - bot_mean) if (pd.notna(top_mean) and pd.notna(bot_mean)) else 0.0)

            results_rows.append({
                'EvalDate': d_date.strftime('%Y-%m-%d'),
                'Feature': feat,
                'N': int(N),
                'IC_spearman': float(ic_spear) if not pd.isna(ic_spear) else None,
                'IC_pearson': float(ic_pear) if not pd.isna(ic_pear) else None,
                'TopMean': float(top_mean) if pd.notna(top_mean) else None,
                'BotMean': float(bot_mean) if pd.notna(bot_mean) else None,
                'Edge': edge
            })

            # only update weights when sample size is sufficient
            if N < min_samples:
                continue

            wkey = feature_to_weight_key.get(feat)
            if not wkey or wkey not in weights:
                continue

            ic_use = ic_spear if (not pd.isna(ic_spear)) else (ic_pear if (not pd.isna(ic_pear)) else 0.0)
            update_factor = 1.0 + lr * max(min(ic_use, 1.0), -1.0)
            candidate = float(weights[wkey]) * update_factor
            candidate = max(w_min, min(w_max, candidate))
            new_w = ema_alpha * candidate + (1.0 - ema_alpha) * float(weights[wkey])
            new_w = max(w_min, min(w_max, new_w))

            print(f"[CONT-PERF] {feat} date={d_date.strftime('%Y-%m-%d')} N={N} ic={ic_use:.4f} edge={edge:.5f} -> {wkey}:{weights[wkey]:.4f} -> {new_w:.4f}")
            weights[wkey] = float(new_w)

    # persist results CSV (always create file)
    perf_df = pd.DataFrame(results_rows)
    if perf_df.empty:
        perf_df = pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge'])
    perf_df.to_csv(CONT_PERF_FILE, index=False)

    # persist weights with backup (use the already-loaded weight blobs)
    # persist weights with backup (use the already-loaded weight blobs)
    def _backup_and_write(path, payload):
        """Persist weights with a single rotating backup."""
        try:
            backup_path = path + ".bak"  # Define the single backup file name
            if os.path.exists(path):
                try:
                    # Overwrite the single .bak file
                    os.replace(path, backup_path)
                except Exception:
                    pass  # Non-fatal if backup fails
            with open(path, 'w') as wf:
                json.dump(payload, wf, indent=2)
            return True
        except Exception as e:
            print(f"⚠️ Could not persist {path}: {e}")
            return False

    # Use the in-memory globals; if missing, fallback to default behavior
    try:
        _backup_and_write(WEIGHTS_FILE, globals().get('weights', default_weights))
        _backup_and_write(WEIGHTS_FILE_ML, globals().get('weights_ml', globals().get('weights', default_weights)))
        _backup_and_write(WEIGHTS_FILE_BUYUP, globals().get('weights_buyup', globals().get('weights', default_weights)))
    except Exception as e:
        print(f"⚠️ Error while persisting weights: {e}")

    print(f"✅ Continuous perf computed and saved ({len(perf_df)} rows) -> {CONT_PERF_FILE}")
    return perf_df


# --- Run continuous feature perf + weight update once weekly (e.g., on Monday) ---
# You can change weekday index (0=Monday .. 6=Sunday). This avoids noisy per-hour updates.
# --- Run continuous feature perf + weight update once weekly (e.g., on Monday) ---
try:
    run_cont_perf_weekday = 0  # Monday (0=Mon .. 6=Sun)
    if datetime.today().weekday() == run_cont_perf_weekday:
        print("📅 Monday detected: Running Weekly Maintenance...")
        
        # 1. Update Continuous Feature Weights (Mu/Sigma)
        compute_continuous_perf_and_update(horizon_days=5, lookback_days=21, lr=0.05, ema_alpha=0.25)

        # 2. Run ML Weight Optimizer (Random Forest Retraining)
        # Using sys.executable ensures we use the same Python environment
        import subprocess
        import sys
        
        optimizer_script = "ml_weight_optimizer_22.py"
        if os.path.exists(optimizer_script):
            print(f"🚀 Launching ML Optimizer: {optimizer_script}")
            try:
                subprocess.Popen([sys.executable, optimizer_script])
                print("✅ ML Optimizer process started in background.")
            except Exception as e:
                print(f"⚠️ Failed to start ML Optimizer: {e}")
        else:
            print(f"⚠️ Optimizer script not found: {optimizer_script}")

    else:
        # optional: run a lightweight compute but do not update weights
        # compute_continuous_perf_and_update(horizon_days=5, lookback_days=7, lr=0.0, ema_alpha=0.0)
        pass
except Exception as e:
    print(f"⚠️ Weekly maintenance run failed: {e}")



# --- Alpaca API ---
API_KEY = 'PK7MG5ZNV47T6FSRJE52P7YQ2G'
API_SECRET = 'Aev4BENLPBsRnYkKbDQ7njotLVJtFa6cPnc8GTS39Jc8'
# Initialize the modern alpaca-py TradingClient (paper=True for paper trading)
api = TradingClient(API_KEY, API_SECRET, paper=True)

# --- User Config ---
STOCK_CSV = r'C:\Users\DELL\Desktop\testing\testing2.0\testing2.2\Dowjones_symbols.csv'
MAX_BUDGET = 3000.0
MIN_HOLD_DAYS = 0.5
MAX_HOLD_DAYS = 7
# Banking settings
hold_buffer_days = 0.5  # Require holding at least 1 full day before banking
EARLY_EXIT_PCT = 7.0
PROFIT_TARGET = 60.0
STOP_LOSS = 4.0
DIP_MIN = -2.5
SLEEP_HOURS = 1
MAX_SHARES_PER_STOCK = 5
DAILY_PROFIT_TARGET_DOLLARS = 15.0  # Per-stock profit target to bank immediately
DAILY_PROFIT_TARGET_PCT = 0.5
DAILY_PROFIT_TARGET = 15.0
SLIPPAGE_BPS = 0.001   # default slippage assumption (0.1%) used by multiple places
MAX_CANDIDATES = 10
PERSISTENCE_READINGS = 3  # default: 3 readings => 3 * 30min = 90 minutes persistence
# --- File Paths ---
IND_CSV = 'stock_indicators_2.2.csv'
OHLCV_CSV = 'stock_prices_2.2.csv'
PORTFOLIO = 'portfolio_2.2.csv'
TRADES_LOG = 'Trade_Logs.csv'
BANKING_STATUS_FILE = "banking_status.txt"


# Score column names we'll add to the indicators file
TOTAL_SCORE_ML_COL = "Total_Score_ML"
TOTAL_SCORE_BUYUP_COL = "Total_Score_BUYUP"
# Default column name used for ranking / scoring
SCORE_COL = globals().get('SCORE_COL', 'Total_Score')
##===============
##CONSTATNTS
##================
# ---------------- Strategy / regime / risk constants (tune these) ----------------
# Market/regime thresholds
GAP_THRESH = 0.001            # 0.1% gap threshold for open vs prev close
CURR_THRESH = 0.001           # 0.1% threshold for current vs previous sample

# Breadth and volatility thresholds
BREADTH_THRESH_BULL = 0.55    # fraction above median to consider breadth "healthy" (tightened from 0.3)
MARKET_SIGMA_THRESH = 0.015   # threshold mean sigma considered "high volatility" (tightened from 0.02)

# Index Config
PRIMARY_INDEX = "^DJI"        # Dow Jones Industrial Average

# Intraday Crash Protection (Flash Crash Circuit Breaker)
# 0.15% drop = FORCE BEAR regime, 0.5% drop = FORCE PAUSE tier (block all buys)
INTRADAY_CRASH_THRESHOLD = -0.0015    # 0.15% drop from prev close = FORCE BEAR
MARKET_DROP_PAUSE_THRESHOLD = -0.005  # 0.5% drop from prev close = FORCE PAUSE tier


# Beta & liquidity base constraints
BASE_BETA_THRESH = 1.2        # base beta threshold (looser in bull)
BASE_MIN_AVG_VOL = 250000     # base 20-day avg volume min

BETA_LOOKBACK_DAYS = 63       # days to compute beta
BETA_MIN_SAMPLES = 30         # minimal samples to accept a beta estimate

# Stop and trailing defaults
STOP_ATR_MULT = 1.5           # initial stop in multiples of ATR
TRAILING_ATR_MULT = 0.75      # trailing stop = price - TRAILING_ATR_MULT * ATR
MIN_STOP_PCT = 0.01           # minimum stop 1% of price
MAX_STOP_PCT = 0.08           # maximum stop 8% of price

# Position sizing & drawdown defaults (tunable)
RISK_PER_TRADE_PCT = 0.002    # 0.2% default risk per trade (for $500 account)
KELLY_ALPHA = 1.0             # Kelly scale factor (flip in drawdown tiers)
MAX_PER_TRADE = 300            # default maximum $ per trade (change for $500 account down to 20..30)
MIN_BUY_AMOUNT = 25           # minimum buy amount
MAX_TOTAL_EXPOSURE_PCT = 0.5  # max total exposure (50% by default)
# ---------- Sane default constants (single source of truth) ----------
DEFAULT_MAX_PER_TRADE = MAX_PER_TRADE     # fallback if MAX_PER_TRADE not set in globals()
DEFAULT_MIN_BUY_AMOUNT = MIN_BUY_AMOUNT
# Optionally: tie defaults to account size by computing from BUDGET, etc.

# Partial TP defaults
PARTIAL_TP_PCT_NORMAL = 0.06  # 6% for normal
PARTIAL_TP_PCT_DEFENSIVE = 0.03
PARTIAL_TP_RATIO = 0.25       # 25% sold at partial TP

# Risk tiers (drawdowns) thresholds (these are used by apply_drawdown_tiers)
DRAW_CAUTION = 0.05           # 5% drawdown -> caution
DRAW_DEFENSIVE = 0.10         # 10% drawdown -> defensive
DRAW_PAUSE = 0.20             # 20% drawdown -> pause


# === Correlation boosting constants ===
# Correlation boost config (per-loop)
CORR_LOOKBACK_DAYS = 63
CORR_MIN_SAMPLES = 21
CORR_BOOST_MULT_BULL = 0.08     # multiply correlation to compute score boost in bull
CORR_BOOST_MULT_BEAR = 0.06     # multiply correlation to compute score boost in bear / defensive
CORR_MAX_BOOST = 0.15           # cap boost added to Total_Score
CORR_BOOST_N = 3                # top-N correlated tickers to boost per holding
CORR_BOOST_COOLDOWN_HOURS = 6  # do not boost same target more often than this
# === CORRELATION CONSTANTS ===
CORR_DECAY_DAYS = 3.0
PROFIT_THRESH = 0.03
LOSS_THRESH = -0.02
CORR_TOP_N = 3
CORR_BOOST_MAX_MULT = 0.15
CORR_INCREMENT = 0.05

CORR_MATRIX_FILE = "corr_matrix_cache.parquet"
CORR_COUNTER_FILE = "corr_boost_counters.json"
CORR_HIGH_THRESH = 0.5  # Minimum correlation to apply a boost

# === EWMA CORRELATION ENHANCEMENT CONSTANTS ===
EWMA_HALFLIFE_DAYS = 20        # Memory of correlation (lower = more reactive)
CORR_BOOST_PCT = 0.15          # 15% boost factor (user requested from 20%)
CORR_TOP_N_TARGETS = 5         # Top 5 correlated stocks to boost
CORR_BASE_SCORE_MIN = 50.0     # Minimum base score to receive boost
CORR_BOOST_CAP = 0.40          # Maximum cumulative boost (40%)
DAILY_CORR_FILE = "daily_correlations.csv"  # Output file name
# ---------------------------------------------------------------------------------


## ===========================
# SECTION 2: HISTORICAL SETUP WITH SCORING
# ===========================
# Constants
RETRIES = 3
RETRY_DELAY = 2  # seconds
REQUEST_DELAY = 0.5  # seconds
MIN_DATA_POINTS = 25

# === Load symbols ===
df_stocks = pd.read_csv(STOCK_CSV)
tickers = df_stocks['Symbol'].dropna().unique().tolist()
ind_rows, price_rows, failed_symbols = [], [], []

print("📥 Downloading 60-day data from Yahoo Finance...")

for sym in tqdm(tickers):
    success = False

    for attempt in range(RETRIES):
        try:
            data = yf.download(
                tickers=sym,
                period='2y',
                interval='1d',
                progress=False,
                auto_adjust=True,
                timeout=15
            )

            if data.empty or len(data) < MIN_DATA_POINTS:
                raise ValueError("Data too short or empty")

            data.dropna(inplace=True)

            if isinstance(data.columns, pd.MultiIndex):
                data = data.xs(sym, axis=1, level=1)

            if 'Close' not in data.columns:
                raise ValueError("Missing 'Close' column")

            close = data['Close'].astype(float)
            volume = data['Volume'].astype(float)
            high = data['High'].astype(float)
            low = data['Low'].astype(float)

            # === Indicators ===
            sma3 = SMAIndicator(close=close, window=3).sma_indicator()
            sma20 = SMAIndicator(close=close, window=20).sma_indicator()
            sma50 = SMAIndicator(close=close, window=50).sma_indicator()
            atr14 = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
            rsi = RSIIndicator(close=close, window=14).rsi()
            ret5d = close.pct_change(5) * 100
            ret3d = close.pct_change(3) * 100
            # Calculate volume spike
            vol_avg_5d = volume.rolling(5).mean()
            vol_spike = (volume.iloc[-1] > vol_avg_5d.iloc[-1] * 1.5)
            avg_vol = volume.rolling(window=20).mean()
            price_change = close.pct_change(1) * 100
            # MACD
            macd = MACD(close=close)
            macd_diff = macd.macd_diff()

            # Bollinger Bands
            bb = BollingerBands(close=close, window=20, window_dev=2)
            bb_upper = bb.bollinger_hband()
            bb_lower = bb.bollinger_lband()

            # === Continuous Indicators ===
            
            # 1. Money Flow Index (MFI)
            mfi_ind = MFIIndicator(high=high, low=low, close=close, volume=volume, window=14)
            mfi_14 = mfi_ind.money_flow_index().iloc[-1]
            
            # 2. Bollinger %B
            bb_pct_b = bb.bollinger_pband().iloc[-1]
            
            # 3. StochRSI
            stoch_rsi_ind = StochRSIIndicator(close=close, window=14, smooth1=3, smooth2=3)
            stoch_rsi = stoch_rsi_ind.stochrsi().iloc[-1]
            
            # Get last values for gap calculation
            last = data.iloc[-1]
            last_rsi = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50
            
            # Calculate Gap Up as continuous (percentage gap above previous high)
            if len(data) >= 2:
                prev_high = data['High'].iloc[-2]
                current_open = data['Open'].iloc[-1]
                # Gap as percentage: (Open - PrevHigh) / PrevHigh
                # Clip to [0, 0.10] range (0-10% gap)
                gap_up = max(0.0, min(0.10, (current_open - prev_high) / prev_high)) if prev_high > 0 else 0.0
            else:
                gap_up = 0.0
            
            # Calculate OBV before using it
            obv = OnBalanceVolumeIndicator(close=close, volume=volume)
            obv_val = obv.on_balance_volume()
            
            # 4. OBV Slope (5-day trend)
            obv_bg = obv_val.iloc[-6:] if len(obv_val) >= 6 else obv_val
            if len(obv_bg) > 1:
                # simple slope: (last - first_of_window) / days
                slope_val = (obv_bg.iloc[-1] - obv_bg.iloc[0]) 
                obv_positive = 1 if slope_val > 0 else 0
            else:
                obv_positive = 0
                
            # 5. Liquidity (Log Scale)
            # Avg Vol is already calculated as avg_vol
            log_liquidity = np.log((close.iloc[-1] * avg_vol.iloc[-1]) + 1)
            
            # --- 21-day daily return moments (mu, sigma)
            returns_daily = close.pct_change().dropna()
            # fallback to 0 if not enough data
            mu_21d = float(returns_daily.tail(21).mean()) if not returns_daily.empty else 0.0
            sigma_21d = float(returns_daily.tail(21).std()) if not returns_daily.empty else 0.0

            # === Add to indicator rows ===
            ind_rows.append({
                'Symbol': sym,
                'Date': data.index[-1].strftime('%Y-%m-%d'),
                'Price': round(float(last['Close']), 2),
                'Mu_21d': round(mu_21d, 6),
                'MACD_Diff': round(float(macd_diff.iloc[-1]), 4),
                'Gap_Up': int(gap_up),
                'RSI_14': round(float(last_rsi), 2),
                'StochRSI': round(float(stoch_rsi), 4),
                'MFI_14': round(float(mfi_14), 2),
                'ATR_14': round(float(atr14.iloc[-1]), 2),
                'BB_PctB': round(float(bb_pct_b), 4),
                'Log_Liquidity': round(float(log_liquidity), 4),
                'OBV_Positive': int(obv_positive),
                'Sigma_21d': round(sigma_21d, 6),
            })

            # === Add OHLCV rows ===
            for dt, r in data.iterrows():
                price_rows.append({
                    'Symbol': sym,
                    'Date': dt.strftime('%Y-%m-%d'),
                    'Open': r['Open'],
                    'High': r['High'],
                    'Low': r['Low'],
                    'Close': r['Close'],
                    'Volume': r['Volume']
                })

            success = True
            break

        except Exception as e:
            print(f"⚠️ Retry {attempt + 1}/3 for {sym} — {e}")
            time.sleep(RETRY_DELAY)

    if not success:
        print(f"❌ Failed to load data for {sym} after {RETRIES} attempts.")
        failed_symbols.append(sym)

    time.sleep(REQUEST_DELAY)

# Save failed symbols
if failed_symbols:
    pd.DataFrame(failed_symbols, columns=["Failed Symbols"]).to_csv("failed_downloads.csv", index=False)
    print(f"⚠️ {len(failed_symbols)} symbols failed. Saved to failed_downloads.csv.")

# Save outputs
# === Append instead of overwrite so we keep history ===
today_str = datetime.today().strftime('%Y-%m-%d')

# === Save outputs (with mu/sigma z-score integration into Total_Score) ===
today_str = datetime.today().strftime('%Y-%m-%d')

# Build combined indicators DataFrame (append history, avoid duplicate today's rows)
if os.path.exists(IND_CSV):
    old_ind = pd.read_csv(IND_CSV)
    old_ind = old_ind[old_ind['Date'] != today_str]  # remove today's if exists
    combined_ind = pd.concat([old_ind, pd.DataFrame(ind_rows)], ignore_index=True)
else:
    combined_ind = pd.DataFrame(ind_rows)
    # Drop duplicates to prevent 'non-unique multi-index' error if run multiple times
combined_ind = combined_ind.drop_duplicates(subset=['Symbol', 'Date'], keep='last')
# --- Compute Mu/Sigma z-scores & scaled [0,1] features using only today's rows (universe normalization)
# Filter today's rows (the last date we just processed)
try:
    today_df = combined_ind[combined_ind['Date'] == today_str].copy()
    # if today's rows empty (edge case), pick the latest date present
    if today_df.empty:
        last_date = combined_ind['Date'].max()
        today_df = combined_ind[combined_ind['Date'] == last_date].copy()

    # compute mu/sigma mean/std across universe (use robust fallbacks)
    mu_mean = today_df['Mu_21d'].mean() if 'Mu_21d' in today_df.columns else 0.0
    mu_std = today_df['Mu_21d'].std(ddof=0) if 'Mu_21d' in today_df.columns else 0.0
    sigma_mean = today_df['Sigma_21d'].mean() if 'Sigma_21d' in today_df.columns else 0.0
    sigma_std = today_df['Sigma_21d'].std(ddof=0) if 'Sigma_21d' in today_df.columns else 0.0

    # avoid zero-division
    mu_std = mu_std if mu_std > 0 else 1e-9
    sigma_std = sigma_std if sigma_std > 0 else 1e-9

    # z-score -> clipped [-3,3] -> scaled to [0,1]
    def scaled_from_z(x, mean, std):
        # robust: return neutral 0.5 for NaN, otherwise clipped z -> [0,1]
        try:
            if pd.isna(x):
                return 0.5
            z = (float(x) - float(mean)) / float(std)
            if z != z:  # catches NaN
                return 0.5
            # clip
            if z < -3.0:
                z = -3.0
            elif z > 3.0:
                z = 3.0
            return (z + 3.0) / 6.0
        except Exception:
            return 0.5

    # add continuous scores to today's frame
    today_df['mu_score'] = today_df['Mu_21d'].apply(lambda x: scaled_from_z(x, mu_mean, mu_std))
    # for volatility, lower sigma is better -> invert scaled sigma
    today_df['sigma_scaled'] = today_df['Sigma_21d'].apply(lambda x: scaled_from_z(x, sigma_mean, sigma_std))
    today_df['sigma_score'] = 1.0 - today_df['sigma_scaled']

    # ------------------ Compute dual Total_Score for ML and BuyUp ------------------
    # We expect weights_ml and weights_buyup to be loaded at startup.

    # ensure mu_score/sigma_score exist in today_df
    today_df['mu_score'] = today_df.get('mu_score', 0.0)
    today_df['sigma_score'] = today_df.get('sigma_score', 0.0)

    # build binary-weight maps for the condition keys (union is in default_weights)
    cond_keys = list(default_weights.keys())
    binary_weights_ml = {k: float(weights_ml.get(k, default_weights.get(k, 0.0))) for k in cond_keys}
    binary_weights_buyup = {k: float(weights_buyup.get(k, default_weights.get(k, 0.0))) for k in cond_keys}

    w_mu_ml = float(weights_ml.get('Mu_21d', 0.10))
    w_sigma_ml = float(weights_ml.get('Sigma_21d', 0.10))
    w_mu_buy = float(weights_buyup.get('Mu_21d', 0.10))
    w_sigma_buy = float(weights_buyup.get('Sigma_21d', 0.10))

    def get_score(row, weights):
        score = 0.0
        
        # --- TREND ---
        # Mu: Normalize range [-0.01, 0.01] -> [0, 1]
        mu = np.clip(row.get('Mu_21d', 0), -0.01, 0.01)
        score += ((mu + 0.01) / 0.02) * weights.get('Mu_Norm', 0)
        
        # MACD: Sigmoid normalization
        macd_val = row.get('MACD_Diff', 0)
        score += (1 / (1 + np.exp(-macd_val))) * weights.get('MACD_Norm', 0)
        
        # Gap Up: Continuous (0-10% gap normalized to 0-1)
        # Gap_Up is already 0-0.10, so multiply by 10 to get 0-1 range
        gap_norm = min(1.0, row.get('Gap_Up', 0) * 10.0)
        score += gap_norm * weights.get('Gap_Up', 0)

        # --- MOMENTUM ---
        # RSI: Normalize 0-100 -> 0-1
        score += (row.get('RSI_14', 50) / 100.0) * weights.get('RSI_Norm', 0)
        
        # StochRSI: Already 0-1
        score += row.get('StochRSI', 0.5) * weights.get('StochRSI_Norm', 0)
        
        # MFI: Normalize 0-100 -> 0-1
        score += (row.get('MFI_14', 50) / 100.0) * weights.get('MFI_Norm', 0)

        # --- RISK ---
        # ATR Score: 1.0 = Safe (0% vol), 0.0 = Risky (5% vol)
        price = row.get('Price', 1)
        atr = row.get('ATR_14', 0)
        if price > 0:
            atr_pct = atr / price
            score += (1 - np.clip(atr_pct / 0.05, 0, 1)) * weights.get('ATR_Score', 0)
        
        # BB Breakout: Cap at 1.2
        bb_pct = np.clip(row.get('BB_PctB', 0.5), 0, 1.2)
        score += (bb_pct / 1.2) * weights.get('BB_PctB_Norm', 0)

        # --- VOLUME ---
        # Liquidity: Log Scale Map 13-20 -> 0-1
        liq = row.get('Log_Liquidity', 0)
        score += np.clip((liq - 13) / 7, 0, 1) * weights.get('Liquidity_Score', 0)
        
        # OBV: Binary
        score += row.get('OBV_Positive', 0) * weights.get('OBV_Score', 0)

        return score


    # compute normalized Total_Score using the new get_score function
    today_df[TOTAL_SCORE_ML_COL] = today_df.apply(lambda r: get_score(r, weights_ml), axis=1)
    today_df[TOTAL_SCORE_BUYUP_COL] = today_df.apply(lambda r: get_score(r, weights_buyup), axis=1)

    # preserve existing columns and update only today's rows (include both score cols)
    update_cols = [TOTAL_SCORE_ML_COL, TOTAL_SCORE_BUYUP_COL, 'mu_score', 'sigma_score']
    for c in update_cols:
        if c not in combined_ind.columns:
            combined_ind[c] = np.nan
    combined_ind = combined_ind.set_index(['Symbol', 'Date'])
    today_update = today_df.set_index(['Symbol', 'Date'])[update_cols]

    # overwrite today's values only
    combined_ind.update(today_update)
    combined_ind.reset_index(inplace=True)

    # forward-fill older NaNs for these columns
    combined_ind[update_cols] = combined_ind.groupby('Symbol')[update_cols].ffill().fillna(0)
    # ------------------ end dual-scoring block ------------------

    # Fill any remaining NaNs (older rows) with previous Total_Score if present, else 0
    if 'Total_Score_x' in combined_ind.columns and 'Total_Score_y' in combined_ind.columns:
        # handle merge name collisions (if any)
        combined_ind['Total_Score'] = combined_ind['Total_Score_y'].fillna(combined_ind['Total_Score_x'])
        combined_ind.drop(['Total_Score_x', 'Total_Score_y'], axis=1, inplace=True)

    # Set Total_Score to either ML or BUYUP based on regime
    # Default to ML score - this will be used for filtering in main loop
    # ALWAYS set this since the column may exist from old data with stale/zero values
    if TOTAL_SCORE_ML_COL in combined_ind.columns:
        combined_ind['Total_Score'] = combined_ind[TOTAL_SCORE_ML_COL].fillna(0.0)
    else:
        combined_ind['Total_Score'] = 0.0

except Exception as e:
    print(f"⚠️ Could not compute mu/sigma z-scores and Total_Score: {e}")
    # fallback: compute Total_Score from binary only if something failed
    try:
        bw = weights if 'weights' in globals() else default_weights
        combined_ind['binary_weighted'] = combined_ind.apply(lambda r: sum(float(r.get(c,0))*bw.get(c,0) for c in bw), axis=1)
        combined_ind['Total_Score'] = combined_ind['binary_weighted'] / sum(bw.values())
    except:
        combined_ind['Total_Score'] = 0.0

# Finally save indicators to CSV
combined_ind.to_csv(IND_CSV, index=False)

# OHLCV CSV
if os.path.exists(OHLCV_CSV):
    old_price = pd.read_csv(OHLCV_CSV)
    old_price = old_price[old_price['Date'] != today_str]
    combined_price = pd.concat([old_price, pd.DataFrame(price_rows)], ignore_index=True)
else:
    combined_price = pd.DataFrame(price_rows)

# --- ADD THIS LINE ---
# Drop duplicates to prevent 'cannot reshape' error in beta calculation
combined_price = combined_price.drop_duplicates(subset=['Symbol', 'Date'], keep='last')

combined_price.to_csv(OHLCV_CSV, index=False)

def get_current_equity(api=None, port_df=None, cash_available=None):
    """
    Return a best-effort current account equity.
    Priority:
      1. if Alpaca API object present (api) -> use account.equity
      2. else, if port_df and cash_available provided, sum positions at current prices + cash
      3. else, fallback to cash_available or last saved global 'equity' if present
    Non-fatal: always returns a float.
    """
    try:
        # 1) Try broker API (paper or live)
        if api is not None:
            try:
                acct = api.get_account()
                return float(acct.equity)
            except Exception:
                pass

        # 2) Try compute from portfolio + cash
        value = 0.0
        if port_df is not None and not port_df.empty:
            # If port_df includes 'Current_Price' or 'Market_Value' columns prefer them
            if 'Market_Value' in port_df.columns:
                value = port_df['Market_Value'].astype(float).sum()
            else:
                # fallback: Qty * Buy_Price as rough proxy (not ideal, but better than None)
                if 'Qty' in port_df.columns and 'Buy_Price' in port_df.columns:
                    try:
                        value = (port_df['Qty'].astype(float) * port_df['Buy_Price'].astype(float)).sum()
                    except Exception:
                        value = 0.0
        # add cash if provided
        if cash_available is not None:
            try:
                value = value + float(cash_available)
            except Exception:
                pass

        if value > 0:
            return float(value)

        # 3) Fallback to global
        try:
            return float(globals().get('equity', 0.0))
        except Exception:
            return 0.0

    except Exception:
        return float(globals().get('equity', 0.0) if 'equity' in globals() else 0.0)
# ---------- end small helpers ----------

# ==========================================
# 📸 SNAPSHOT HELPERS FOR BEAR STRATEGY
# ==========================================
BEAR_SNAPSHOT_FILE = "hourly_snapshot_2.2.csv"

def save_hourly_bear_snapshot(price_dict):
    """
    Saves current prices of all tickers to a CSV.
    Used to compare 'Now' vs '1 Hour Ago' for bear regime strategy.
    """
    try:
        with open(BEAR_SNAPSHOT_FILE, 'w') as f:
            f.write("Symbol,Last_Price,Timestamp\n")
            now_ts = datetime.now().timestamp()
            for sym, price in price_dict.items():
                f.write(f"{sym},{price},{now_ts}\n")
        print(f"📸 Bear Snapshot saved for {len(price_dict)} symbols.")
    except Exception as e:
        print(f"⚠️ Failed to save bear snapshot: {e}")

def load_hourly_bear_snapshot():
    """
    Returns a dict {Symbol: Old_Price} from the CSV.
    Returns empty dict if file is too old (> 2 hours) or doesn't exist.
    """
    if not os.path.exists(BEAR_SNAPSHOT_FILE):
        return {}
    
    snapshot = {}
    try:
        df = pd.read_csv(BEAR_SNAPSHOT_FILE)
        # Check if snapshot is stale (older than 2 hours)
        if 'Timestamp' in df.columns and len(df) > 0:
            last_ts = float(df.iloc[0]['Timestamp'])
            if (datetime.now().timestamp() - last_ts) > (2 * 3600):
                print("⚠️ Old bear snapshot found (expired). Ignoring.")
                return {}

        for _, row in df.iterrows():
            snapshot[row['Symbol']] = float(row['Last_Price'])
        return snapshot
    except Exception as e:
        print(f"⚠️ Failed to load bear snapshot: {e}")
        return {}
# ---------- end bear snapshot helpers ----------

# ===========================
# SHOW STOCKS WITH HIGH SCORE (>= 0.75)
# ===========================
# ===== Replace existing top_picks creation with this (uses combined_ind which has Total_Score) =====
# Use today's scored rows (fall back to IND_CSV if needed)
try:
    top_picks = combined_ind[combined_ind['Date'] == today_str].copy()
    if top_picks.empty:
        # fallback: read IND_CSV in case combined_ind is not current
        top_picks = pd.read_csv(IND_CSV)
        top_picks = top_picks[top_picks['Date'] == today_str]
except Exception:
    # final fallback: build DataFrame and ensure Total_Score exists
    top_picks = pd.DataFrame(ind_rows)
    if 'Total_Score' not in top_picks.columns:
        top_picks['Total_Score'] = 0.0

# === Dynamic threshold filter ===
if not top_picks.empty:
    dynamic_thresh = max(65.0, top_picks['Total_Score'].quantile(0.85))  # top 15% or at least 65.0
    top_picks = top_picks[top_picks['Total_Score'] >= dynamic_thresh]
else:
    top_picks = pd.DataFrame()  # keep consistent type if empty



if not top_picks.empty:
    print(f"\n🔍 Top Buy Candidates:")
    print(top_picks[['Symbol', 'Price', 'Total_Score']].sort_values(by='Total_Score', ascending=False).to_string(index=False, float_format="%.2f"))
else:
    print("\n⚠️ No stocks found with a score >= 58.0.")

print("✅ Historical indicators and scoring saved.")


# ---------------------- Correlation helpers & application ----------------------
# Place this block near the constants area (after CORR_* constants) and before main loop

def _safe_read_ohlcv(symbols, lookback_days=CORR_LOOKBACK_DAYS):
    """Return pivot Close prices Date x Symbol from OHLCV_CSV for requested symbols."""
    try:
        if not os.path.exists(OHLCV_CSV):
            return pd.DataFrame()
        df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
        df = df[df['Symbol'].isin(symbols)].copy()
        if df.empty:
            return pd.DataFrame()
        last_date = df['Date'].max()
        # use a slightly larger window to ensure enough trading days
        start_date = last_date - pd.Timedelta(days=int(lookback_days * 1.5 + 10))
        df = df[df['Date'] >= start_date]
        pivot = df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
        return pivot
    except Exception as e:
        # non-fatal
        print(f"⚠️ _safe_read_ohlcv error: {e}")
        return pd.DataFrame()


def compute_corr_matrix(symbols, lookback_days=CORR_LOOKBACK_DAYS, min_periods=30):
    """
    Compute Pearson correlation matrix of daily returns.
    - Uses larger lookback for stability if possible, but limited by lookback_days.
    - Enforces min_periods=30 for statistical significance.
    - Robust fillna/ffill logic to avoid deprecated pct_change warnings.
    - Returns DataFrame with all 'symbols', using NaN where data is insufficient.
    """
    if not symbols:
        return pd.DataFrame()
    
    try:
        pivot = _safe_read_ohlcv(symbols, lookback_days)
        if pivot.empty:
            return pd.DataFrame()

        # Forward fill to handle small gaps, then drop remaining NaNs
        pivot = pivot.ffill().dropna(how='all')
        
        # Calculate returns (explicit fill_method=None)
        ret = pivot.pct_change(fill_method=None).dropna(how='all')
        
        if ret.shape[0] < min_periods:
            print(f"⚠️ compute_corr_matrix: insufficient data length {ret.shape[0]} < {min_periods}")
            return pd.DataFrame() # Or return empty DF with correct columns? 
            # If we return empty here, downstream needs to handle it.
            # Safe to return empty as existing code handles it.

        # align columns to valid symbols
        valid_syms = [s for s in symbols if s in ret.columns]
        if len(valid_syms) < 2:
            return pd.DataFrame()
            
        corr = ret[valid_syms].corr(method='pearson', min_periods=min_periods)
        
        # Reindex to ensure all requested symbols are present (filled with NaN if missing)
        corr = corr.reindex(index=symbols, columns=symbols)
        return corr
    except Exception as e:
        print(f"⚠️ compute_corr_matrix error: {e}")
        return pd.DataFrame()
        return pd.DataFrame()


def mean_corr_to_list(symbol, other_list, corr_df):
    """Return mean absolute correlation of symbol vs other_list from corr_df (NaN safe)."""
    try:
        if corr_df is None or corr_df.empty or symbol not in corr_df.index:
            return np.nan
        others = [o for o in other_list if (o in corr_df.columns) and (o != symbol)]
        if not others:
            row = corr_df.loc[symbol].drop(labels=[symbol], errors='ignore').dropna()
            return float(row.abs().mean()) if not row.empty else np.nan
        vals = corr_df.loc[symbol, others].dropna()
        return float(vals.abs().mean()) if not vals.empty else np.nan
    except Exception as e:
        # non-fatal
        return np.nan


# --- corr counters persistence (load, decay, save) ---
def _load_corr_counters():
    """Load counters from JSON and apply time-decay to stored scores."""
    try:
        if not os.path.exists(CORR_COUNTER_FILE):
            return {}
        with open(CORR_COUNTER_FILE, 'r') as f:
            try:
                payload = json.load(f)
            except Exception:
                return {}
        now_ts = datetime.now(timezone.utc).timestamp()
        for sym, rec in list(payload.items()):
            try:
                last = float(rec.get('last_updated_ts', now_ts))
                days = max(0.0, (now_ts - last) / 86400.0)
                decay = math.exp(-days / max(1.0, CORR_DECAY_DAYS))
                payload[sym]['score'] = float(rec.get('score', 0.0)) * decay
                payload[sym]['last_updated_ts'] = now_ts
            except Exception:
                payload.pop(sym, None)
        return payload
    except Exception as e:
        print(f"⚠️ _load_corr_counters error: {e}")
        return {}


def _save_corr_counters(payload):
    """Persist counters safely to JSON (ensures numeric values)."""
    try:
        safe = {}
        now_ts = datetime.now(timezone.utc).timestamp()
        for sym, rec in (payload or {}).items():
            try:
                safe[sym] = {
                    'score': float(rec.get('score', 0.0)),
                    'last_updated_ts': float(rec.get('last_updated_ts', now_ts))
                }
            except Exception:
                continue
        with open(CORR_COUNTER_FILE, 'w') as f:
            json.dump(safe, f, indent=2)
    except Exception as e:
        print(f"⚠️ _save_corr_counters error: {e}")


def increase_corr_counter(payload, sym, increment):
    """Increase score for sym in-memory payload (caller should save via _save_corr_counters)."""
    try:
        now_ts = datetime.utcnow().timestamp()
        if not isinstance(payload, dict):
            return
        if sym not in payload:
            payload[sym] = {'score': 0.0, 'last_updated_ts': now_ts}
        payload[sym]['score'] = float(payload[sym].get('score', 0.0)) + float(increment)
        payload[sym]['last_updated_ts'] = now_ts
    except Exception as e:
        print(f"⚠️ increase_corr_counter error: {e}")


# ---------------- Correlation cache (reuse within loop) ----------------
CORR_CACHE = {'symbols': [], 'corr_df': None, 'ts': None}
CORR_CACHE_TTL_MIN = 30  # TTL in minutes aligned with your loop cadence


def get_cached_corr_df(symbols, lookback_days=CORR_LOOKBACK_DAYS, force_recompute=False):
    """Return a correlation DataFrame for `symbols` with caching."""
    try:
        symbols = [str(s) for s in symbols if s]
        uniq = list(dict.fromkeys(symbols))
        now = datetime.now(timezone.utc)
        cached_symbols = CORR_CACHE.get('symbols') or []
        same_set = set(uniq) == set(cached_symbols)
        ts = CORR_CACHE.get('ts')
        cache_age_min = None
        if ts is not None:
            cache_age_min = (now - ts).total_seconds() / 60.0
        if (not force_recompute) and same_set and (cache_age_min is not None) and (cache_age_min < CORR_CACHE_TTL_MIN) and (CORR_CACHE.get('corr_df') is not None):
            return CORR_CACHE['corr_df']
        corr_df = compute_corr_matrix(uniq, lookback_days=lookback_days)
        CORR_CACHE['symbols'] = uniq
        CORR_CACHE['corr_df'] = corr_df
        CORR_CACHE['ts'] = now
        return corr_df
    except Exception as e:
        print(f"⚠️ get_cached_corr_df error: {e}")
        return pd.DataFrame()


def apply_correlation_boosts(top_buy_candidates, port_df, corr_df=None, counters=None, regime_mult=1.0):
    """
    Apply correlation-based boosts to top_buy_candidates.Total_Score using:
      - winners in portfolio (unrealized >= PROFIT_THRESH) -> boost positively correlated symbols
      - losers in portfolio (unrealized <= LOSS_THRESH) -> boost negatively correlated symbols
    Returns modified top_buy_candidates (copy) and persists counters if changed.
    """
    try:
        if top_buy_candidates is None or top_buy_candidates.empty:
            return top_buy_candidates

        # ensure symbols lists
        candidate_syms = list(top_buy_candidates['Symbol'].astype(str).unique())
        port_syms = list(port_df['Symbol'].astype(str).unique()) if (port_df is not None and not port_df.empty) else []
        union_syms = list(dict.fromkeys(candidate_syms + port_syms))

        # load corr_df if not provided
        if corr_df is None or corr_df.empty:
            corr_df = get_cached_corr_df(union_syms)

        if corr_df is None or corr_df.empty:
            print("⚠️ No correlation data available.")
            return top_buy_candidates

        print(f"\n🔗 Checking Correlations (Threshold {CORR_HIGH_THRESH})...")
        
        # Scenario 1: Active Portfolio - Check Candidates vs Holdings
        if port_syms:
            print(f"   [Portfolio Active] Checking {len(candidate_syms)} candidates against {len(port_syms)} holdings...")
            for cand in candidate_syms:
                if cand not in corr_df.index: continue
                
                # Check against holdings
                row = corr_df.loc[cand]
                high_corr = []
                low_uncorr = []
                
                for holding in port_syms:
                    if holding not in row.index or holding == cand: continue
                    val = row[holding]
                    if val > CORR_HIGH_THRESH:
                        high_corr.append(f"{holding}({val:.2f})")
                    elif val < -CORR_HIGH_THRESH:
                        low_uncorr.append(f"{holding}({val:.2f})")
                        
                if high_corr:
                    print(f"   ⚠️ {cand} is highly correlated to holdings: {', '.join(high_corr)}")
                    # Optional: penalize score?
                    # idx = top_buy_candidates.index[top_buy_candidates['Symbol'] == cand]
                    # top_buy_candidates.loc[idx, 'Total_Score'] *= 0.9
                    
                if low_uncorr:
                    print(f"   ✅ {cand} provides hedging (uncorrelated) to: {', '.join(low_uncorr)}")
                    # Optional: boost score?
                    # idx = top_buy_candidates.index[top_buy_candidates['Symbol'] == cand]
                    # top_buy_candidates.loc[idx, 'Total_Score'] *= 1.1

        # Scenario 2: Empty Portfolio (or just internal checks) - Check Candidates vs Candidates
        else:
            print(f"   [Portfolio Empty] Checking internal correlations among {len(candidate_syms)} candidates...")
            # Check pairwise among top N candidates
            top_n = candidate_syms[:min(len(candidate_syms), 10)]
            checked = set()
            for s1 in top_n:
                if s1 not in corr_df.index: continue
                for s2 in top_n:
                    if s2 == s1 or s2 not in corr_df.index: continue
                    pair = tuple(sorted((s1, s2)))
                    if pair in checked: continue
                    checked.add(pair)
                    
                    val = corr_df.loc[s1, s2]
                    if val > CORR_HIGH_THRESH:
                        print(f"   ⚠️ Internal High Corr: {s1} <-> {s2} ({val:.2f})")

        return top_buy_candidates

    except Exception as e:
        print(f"⚠️ apply_correlation_boosts error: {e}")
        return top_buy_candidates
def apply_perloop_corr_boosts_simple(candidates_df, port_df,
                                     corr_df=None,
                                     top_n=None,
                                     corr_increment=None,
                                     corr_boost_cap=None,
                                     profit_thresh=None,
                                     loss_thresh=None,
                                     regime_mult=1.0,
                                     persist_counters=True):
    """
    Per-loop correlation boosting (simple, robust).
    - candidates_df: DataFrame of candidate buys (must have 'Symbol' and 'Total_Score')
    - port_df: DataFrame of current portfolio (should have 'Symbol' and 'Unrealized_Pct' OR 'Buy_Price')
    - corr_df: optional precomputed correlation DataFrame (index & columns = symbols)
    - top_n: how many top correlated symbols to boost (default: 2)
    - corr_increment: base increment multiplier (default fallback used if not set)
    - corr_boost_cap: max boost allowed per symbol (default fallback)
    - profit_thresh/loss_thresh: thresholds for classifying winners/losers (fallbacks used)
    - regime_mult: scale applied to boosts (set to 0 to disable boosts)
    - persist_counters: if True and helper _load_corr_counters/_save_corr_counters exist, update counters.
    Returns modified copy of candidates_df (does not mutate original argument).
    """

    # --- default fallback params (used if your code hasn't defined these constants) ---
    top_n = int(top_n if top_n is not None else globals().get('CORR_TOP_N', 2))
    corr_increment = float(corr_increment if corr_increment is not None else globals().get('CORR_INCREMENT', 0.12))
    corr_boost_cap = float(corr_boost_cap if corr_boost_cap is not None else globals().get('CORR_BOOST_MAX_MULT', 0.25))
    profit_thresh = float(profit_thresh if profit_thresh is not None else globals().get('PROFIT_THRESH', 0.03))
    loss_thresh = float(loss_thresh if loss_thresh is not None else globals().get('LOSS_THRESH', -0.02))

    # shallow copy to avoid surprising side-effects
    candidates = candidates_df.copy()
    if candidates is None or candidates.empty:
        return candidates

    # ensure Total_Score exists
    if 'Total_Score' not in candidates.columns:
        candidates['Total_Score'] = 0.0
    if 'Corr_Boost' not in candidates.columns:
        candidates['Corr_Boost'] = 0.0

    # prepare candidate symbol list
    candidate_syms = list(candidates['Symbol'].astype(str).unique())

    # ensure port_df is a DataFrame (allow None)
    port = port_df.copy() if (port_df is not None and not port_df.empty) else pd.DataFrame()

    # load or compute corr_df if not supplied
    if corr_df is None or corr_df.empty:
        # try to compute using cached helper if available
        try:
            union_syms = list(dict.fromkeys(candidate_syms + (port['Symbol'].astype(str).tolist() if not port.empty else [])))
        except Exception:
            union_syms = candidate_syms
        try:
            if 'get_cached_corr_df' in globals():
                corr_df = get_cached_corr_df(union_syms)
            else:
                corr_df = compute_corr_matrix(union_syms)
        except Exception:
            try:
                corr_df = compute_corr_matrix(union_syms)
            except Exception:
                corr_df = pd.DataFrame()

    # nothing we can do if no corr matrix
    if corr_df is None or corr_df.empty:
        return candidates

    # load persistent counters if available
    counters = {}
    if persist_counters and '_load_corr_counters' in globals():
        try:
            counters = _load_corr_counters() or {}
        except Exception:
            counters = {}

    # helper to compute unrealized pct for a position row
    def _get_unreal_pct(row):
        try:
            if 'Unrealized_Pct' in row and not pd.isna(row['Unrealized_Pct']):
                return float(row['Unrealized_Pct'])
        except Exception:
            pass
        # fallback compute from Buy_Price and current price if present
        try:
            b = float(row.get('Buy_Price', 0.0))
            if b and b > 0:
                # get current price via column if present else safe call to get_current_price
                cur = None
                if 'Current_Price' in row and not pd.isna(row['Current_Price']):
                    cur = float(row['Current_Price'])
                else:
                    try:
                        if 'get_current_price' in globals():
                            cur = get_current_price(row.get('Symbol'))
                    except Exception:
                        cur = None
                if cur is not None:
                    return (cur - b) / b
        except Exception:
            pass
        return 0.0

    # build winners and losers
    winners = []
    losers = []
    try:
        for _, r in port.iterrows():
            sym = str(r.get('Symbol', '')).strip()
            if not sym:
                continue
            upct = _get_unreal_pct(r)
            if upct >= profit_thresh:
                winners.append(sym)
            elif upct <= loss_thresh:
                losers.append(sym)
    except Exception:
        winners, losers = [], []

    # perform boosting: winners -> top positive correlations; losers -> top negative correlations
    # For each anchor (winner/loser), pick the top_n candidate symbols to boost (only if they are in candidates)
    for anchor in winners:
        if anchor not in corr_df.index:
            continue
        try:
            row = corr_df.loc[anchor].drop(labels=[anchor], errors='ignore').dropna()
            if row.empty:
                continue
            # take top positive correlations only
            pos = row[row > 0].sort_values(ascending=False)
            pos = pos[pos.index.isin(candidate_syms)]
            top_list = list(pos.head(top_n).items())
            for target_sym, corr_val in top_list:
                boost = min(corr_boost_cap, corr_increment * abs(float(corr_val)) * float(regime_mult))
                if boost <= 0:
                    continue
                # increase persistent counter if available
                try:
                    if persist_counters and isinstance(counters, dict):
                        counters[target_sym] = float(counters.get(target_sym, {}).get('score', 0.0)) + boost
                        # keep last_updated_ts
                        if isinstance(counters.get(target_sym), dict):
                            counters[target_sym] = {'score': float(counters.get(target_sym, 0.0)), 'last_updated_ts': datetime.utcnow().timestamp()}
                except Exception:
                    pass
                # apply multiplicative boost to Total_Score
                idxs = candidates.index[candidates['Symbol'] == target_sym].tolist()
                for i in idxs:
                    try:
                        candidates.at[i, 'Corr_Boost'] = float(candidates.at[i, 'Corr_Boost']) + boost
                        candidates.at[i, 'Total_Score'] = float(candidates.at[i, 'Total_Score']) * (1.0 + boost)
                    except Exception:
                        pass
        except Exception:
            continue

    for anchor in losers:
        if anchor not in corr_df.index:
            continue
        try:
            row = corr_df.loc[anchor].drop(labels=[anchor], errors='ignore').dropna()
            if row.empty:
                continue
            # take most negative correlations first
            neg = row.sort_values(ascending=True)
            neg = neg[neg.index.isin(candidate_syms)]
            top_list = list(neg.head(top_n).items())
            for target_sym, corr_val in top_list:
                boost = min(corr_boost_cap, corr_increment * abs(float(corr_val)) * float(regime_mult))
                if boost <= 0:
                    continue
                # persist counter
                try:
                    if persist_counters and isinstance(counters, dict):
                        counters[target_sym] = float(counters.get(target_sym, {}).get('score', 0.0)) + boost
                        if isinstance(counters.get(target_sym), dict):
                            counters[target_sym] = {'score': float(counters.get(target_sym, 0.0)), 'last_updated_ts': datetime.now(timezone.utc).timestamp()}
                except Exception:
                    pass
                # apply boost
                idxs = candidates.index[candidates['Symbol'] == target_sym].tolist()
                for i in idxs:
                    try:
                        candidates.at[i, 'Corr_Boost'] = float(candidates.at[i, 'Corr_Boost']) + boost
                        candidates.at[i, 'Total_Score'] = float(candidates.at[i, 'Total_Score']) * (1.0 + boost)
                    except Exception:
                        pass
        except Exception:
            continue


    # NOTE: Total_Score clipping removed - scores are typically in 0-100 range, not 0-1
    # The clip to 1.0 was incorrectly destroying valid scores

    # persist counters if helper exists
    if persist_counters and '_save_corr_counters' in globals():
        try:
            _save_corr_counters(counters)
        except Exception:
            pass

    return candidates


# ===========================
# SECTION 3: Portfolio Setup
# ===========================
if os.path.exists(PORTFOLIO):
    port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
else:
    port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])
    # Create the portfolio file so subsequent reads don't fail
    port_df.to_csv(PORTFOLIO, index=False)
    print(f"📁 Created empty portfolio file: {PORTFOLIO}")

if not os.path.exists(TRADES_LOG):
    with open(TRADES_LOG, 'w', encoding='utf-8') as f:
        f.write('Action,Symbol,Time,Price,Qty,Reason,Spread,Mu_21d,Sigma_21d,F_star,Alloc,Kelly_f\n')


def days_held(buy_date):
    """
    Robust days-held calculator.
    - Accepts: None, pd.NaT, str, datetime.datetime, pd.Timestamp, numpy datetime64, etc.
    - Returns integer number of days (0 if missing/unparseable).
    """
    try:
        # explicit missing check (handles None and pd.NaT)
        if pd.isna(buy_date):
            # Option: return a large number instead of 0 if you want missing buys treated as 'old'
            # return 9999
            return 0

        # strings -> parse
        if isinstance(buy_date, str):
            try:
                buy_date = parser.parse(buy_date)
            except Exception:
                return 0

        # pandas Timestamp
        if isinstance(buy_date, pd.Timestamp):
            return (date.today() - buy_date.date()).days

        # datetime.datetime
        if isinstance(buy_date, datetime):
            return (date.today() - buy_date.date()).days

        # try a generic pandas to_datetime fallback (covers numpy datetime64 etc.)
        try:
            dt = pd.to_datetime(buy_date)
            if pd.isna(dt):
                return 0
            return (date.today() - dt.date()).days
        except Exception:
            return 0

    except Exception as e:
        # Defensive fallback: don't crash the loop because of a malformed buy_date
        print(f"⚠️ days_held: could not compute days for buy_date={buy_date} -> {e}")
        return 0

# ===========================
# Dynamic Hold Duration Function
# ===========================
def get_dynamic_hold_days(rsi, atr, sma_short, sma_long):
    hold = 1
    if rsi >= 45 and rsi <= 55 and atr < 0.04:
        if sma_short > sma_long:
            hold = 5
        else:
            hold = 3
    if sma_short > sma_long and rsi >= 48 and atr < 0.03:
        hold = 6
    return min(MAX_HOLD_DAYS, hold)

if datetime.today().weekday() == 0:  # Monday = 0
    with open("weekly_profit_log.csv", "a") as f:
        f.write(f"\n--- New Week: {datetime.today().strftime('%Y-%m-%d')} ---\n")
    print("🔁 Weekly profit log started for new week.")
# ===========================
# SECTION 3.5: Learn from Past Trades
# ===========================
# ---------- Trade-based learning: update deltas for binary conditions ----------
# ---------- Trade-based learning: update deltas for binary conditions ----------
try:
    trades = pd.read_csv(TRADES_LOG)
    indicators = pd.read_csv(IND_CSV)

    # Use only closed trades (SELL)
    sell_trades = trades[trades['Action'] == 'SELL']

    # We'll accumulate multiplicative changes, then apply them.
    # To keep safe, we might apply changes immediately or batched.
    # Let's apply immediately for simplicity, but respecting min/max caps.

    for _, row in sell_trades.iterrows():
        sym = row.get('Symbol')
        time_str = row.get('Time')

        try:
            # handle cases where col might be Spread or PnL
            pnl = float(row.get('Spread', row.get('PnL', 0.0)))
        except Exception:
            pnl = 0.0

        trade_date = None
        try:
            if pd.notna(time_str):
                trade_date = pd.to_datetime(time_str).strftime('%Y-%m-%d')
        except Exception:
            continue

        if not sym or not trade_date:
            continue

        # Find indicators for that symbol/date
        match = indicators[(indicators['Symbol'] == sym) & (indicators['Date'] == trade_date)]
        if match.empty:
            continue
        match = match.iloc[0]

        # Determine multiplier
        multiplier = 1.05 if pnl > 0 else 0.95

        # Update weights for all continuous keys
        for key in default_weights.keys(): # Iterate over valid keys (Mu_Norm, etc.)
             if key in weights:
                 weights[key] = round(weights[key] * multiplier, 4)

    # Save
    with open(WEIGHTS_FILE, 'w') as f:
         json.dump(weights, f, indent=2)
    print(f"🧠 Weights updated based on trade performance (Multiplicative).")

except FileNotFoundError:
    print(f"[LEARN] trades or indicators file missing, skipping trade-based learning.")
except Exception as e:
    print(f"[LEARN] unexpected learning error: {e}")

except Exception as e:
    print(f"❌ Learning error: {e}")

# --- helper: consistent PnL computation ---
def compute_total_pnl(price, buy_price, qty, slippage_bps=None):
    """
    Returns (total_pnl, per_share_gain).
    per_share_gain = price*(1 - slippage_bps) - buy_price
    total_pnl = per_share_gain * qty
    """
    sl = SLIPPAGE_BPS if slippage_bps is None else float(slippage_bps)
    try:
        per_share = float(price) * (1.0 - float(sl)) - float(buy_price)
        total = round(per_share * float(qty), 2)
        return total, round(per_share, 6)
    except Exception:
        return 0.0, 0.0
def ensure_trades_log_header():
    """Create trade log with header if missing."""
    header = "Action,Symbol,Time,Price,Qty,Reason,PnL\n"
    if not os.path.exists(TRADES_LOG):
        try:
            with open(TRADES_LOG, "w", encoding="utf-8", newline="") as f:
                f.write(header)
        except Exception as e:
            print(f"⚠️ Could not create trades log header: {e}")

def log_trade(action, sym, price, qty, reason, pnl):
    """
    Write a single trade line to TRADES_LOG.
    Fields: Action,Symbol,Time,Price,Qty,Reason,PnL
    """
    try:
        ensure_trades_log_header()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # normalize numeric types & formatting
        price_f = float(price) if price is not None else 0.0
        qty_f = float(qty) if qty is not None else 0.0
        pnl_f = float(pnl) if pnl is not None else 0.0

        line = f"{action},{sym},{now_str},{price_f:.2f},{qty_f:.6f},{reason},{pnl_f:.2f}\n"
        with open(TRADES_LOG, "a", encoding="utf-8", newline="") as f:
            f.write(line)
    except Exception as e:
        print(f"⚠️ log_trade error: {e}")
# ===========================
# SECTION 3.6: Strategy Leaderboard
# ===========================
# ---------------- Broker portfolio helpers ----------------
def get_broker_positions_df():
    """
    Return a pandas DataFrame of current broker positions.
    Tries common Alpaca methods (list_positions/get_positions) defensively.
    Columns: Symbol, Qty, AvgEntryPrice, MarketValue, UnrealizedPL, Side
    """
    rows = []
    try:
        # try common API call names (Alpaca v2 typically uses list_positions())
        positions = []
        if hasattr(api, "get_all_positions"):
            try:
                positions = api.get_all_positions()
            except Exception:
                positions = []
        if not positions and hasattr(api, "get_positions"):
            try:
                positions = api.get_positions()
            except Exception:
                positions = []

        for p in positions or []:
            try:
                # defensive access, different SDKs expose different attr names
                symbol = getattr(p, 'symbol', getattr(p, 'sym', None)) or p.get('symbol') if isinstance(p, dict) else None
                qty = float(getattr(p, 'qty', getattr(p, 'quantity', 0))) if not isinstance(p, dict) else float(p.get('qty', p.get('quantity', 0)))
                avg_entry = float(getattr(p, 'avg_entry_price', getattr(p, 'avg_price', 0))) if not isinstance(p, dict) else float(p.get('avg_entry_price', p.get('avg_price', 0)))
                market_value = float(getattr(p, 'market_value', 0)) if not isinstance(p, dict) else float(p.get('market_value', 0))
                unreal = float(getattr(p, 'unrealized_pl', getattr(p, 'unrealized_pl', 0.0))) if not isinstance(p, dict) else float(p.get('unrealized_pl', 0.0))
                side = getattr(p, 'side', '') if not isinstance(p, dict) else p.get('side', '')
                rows.append({
                    'Symbol': symbol,
                    'Qty': qty,
                    'AvgEntryPrice': avg_entry,
                    'MarketValue': market_value,
                    'UnrealizedPL': unreal,
                    'Side': side
                })
            except Exception:
                # best-effort continue
                continue
    except Exception as e:
        print(f"⚠️ get_broker_positions_df() error: {e}")

    df = pd.DataFrame(rows, columns=['Symbol', 'Qty', 'AvgEntryPrice', 'MarketValue', 'UnrealizedPL', 'Side'])
    return df


def update_portfolio_from_broker(overwrite=False):
    """
    Sync local PORTFOLIO CSV with broker positions.
    If overwrite==True, replace local file with broker snapshot.
    Otherwise merge: update quantities and avg price when symbol exists; append missing.
    """
    try:
        broker_df = get_broker_positions_df()
        if broker_df.empty:
            print("ℹ️ update_portfolio_from_broker: no broker positions found.")
            return broker_df

        # Normalize columns to match your PORTFOLIO format: Symbol, Buy_Date, Buy_Price, Qty, Remaining_Qty...
        # We'll approximate Buy_Date as today and Buy_Price as AvgEntryPrice when overwriting.
        if overwrite or not os.path.exists(PORTFOLIO):
            # create simple portfolio from broker
            new_port = []
            for _, r in broker_df.iterrows():
                new_port.append({
                    'Symbol': r['Symbol'],
                    'Buy_Date': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'Buy_Price': float(r['AvgEntryPrice']),
                    'Qty': float(r['Qty']),
                    'Remaining_Qty': float(r['Qty'])
                })
            pd.DataFrame(new_port).to_csv(PORTFOLIO, index=False)
            print(f"✅ PORTFOLIO overwritten from broker with {len(new_port)} positions.")
            return pd.DataFrame(new_port)
        else:
            # merge with existing CSV: update qtys and buy_price where symbol exists, append new
            local_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
            local_sym = set(local_df['Symbol'].astype(str).tolist())
            updates = 0
            for _, r in broker_df.iterrows():
                s = r['Symbol']
                if s in local_sym:
                    # update row(s)
                    idxs = local_df.index[local_df['Symbol'] == s].tolist()
                    for i in idxs:
                        local_df.at[i, 'Qty'] = float(r['Qty'])
                        local_df.at[i, 'Remaining_Qty'] = float(r['Qty'])
                        local_df.at[i, 'Buy_Price'] = float(r['AvgEntryPrice'])
                    updates += 1
                else:
                    # append new position row
                    new_row = {
                        'Symbol': s,
                        'Buy_Date': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'Buy_Price': float(r['AvgEntryPrice']),
                        'Qty': float(r['Qty']),
                        'Remaining_Qty': float(r['Qty'])
                    }
                    local_df = pd.concat([local_df, pd.DataFrame([new_row])], ignore_index=True)
            local_df.to_csv(PORTFOLIO, index=False)
            print(f"✅ PORTFOLIO merged from broker: {updates} updates, {len(local_df) - updates} total rows.")
            return local_df
    except Exception as e:
        print(f"⚠️ update_portfolio_from_broker error: {e}")
        return None


# ---------------- Position Manager & helpers ----------------
# Place the following near your other helper functions (outside the main loop)
def get_current_price(sym):
    """Return best-effort current price for sym (float) using Alpaca data API then yfinance fallback."""
    price = None
    # Try Alpaca StockHistoricalDataClient for latest trade
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest
        data_client = StockHistoricalDataClient(API_KEY, API_SECRET)
        req = StockLatestTradeRequest(symbol_or_symbols=sym)
        trades = data_client.get_stock_latest_trade(req)
        if trades and sym in trades:
            price = float(trades[sym].price)
            return price
    except Exception:
        pass
    # Try yfinance as primary fallback
    try:
        tdf = yf.download(tickers=sym, period='2d', interval='1m', progress=False, threads=False)
        if tdf is not None and not tdf.empty:
            # Handle MultiIndex columns
            if isinstance(tdf.columns, pd.MultiIndex):
                tdf = tdf.xs(sym, axis=1, level=1) if sym in tdf.columns.get_level_values(1) else tdf
            close_col = 'Close' if 'Close' in tdf.columns else tdf.columns[0]
            return float(tdf[close_col].ffill().iloc[-1])
    except Exception:
        pass
    # final fallback: try reading IND_CSV or combined_ind/global indicator DF
    try:
        if 'ind_df' in globals():
            p = ind_df.loc[ind_df['Symbol'] == sym, 'Price']
            if not p.empty:
                return float(p.iloc[0])
    except Exception:
        pass
    return None


def get_atr_from_ohlcv(sym, window=14):
    """Compute latest ATR from OHLCV_CSV for the given symbol. Returns float or None."""
    try:
        if os.path.exists(OHLCV_CSV):
            df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
            df = df[df['Symbol'] == sym].sort_values('Date')
            if df.shape[0] < window + 1:
                return None
            # True range calculation
            high = df['High'].astype(float)
            low = df['Low'].astype(float)
            close = df['Close'].astype(float)
            # compute TR as max(high-low, abs(high-prev_close), abs(low-prev_close))
            prev_close = close.shift(1)
            tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
            atr = tr.rolling(window=window, min_periods=1).mean().iloc[-1]
            return float(atr)
    except Exception:
        pass
    return None


def submit_limit_sell(sym, qty, limit_price):
    """Submit a limit sell order. Returns order object or raises."""
    from alpaca.trading.requests import LimitOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    try:
        req = LimitOrderRequest(
            symbol=sym,
            qty=float(qty),
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=round(float(limit_price), 4)
        )
        return api.submit_order(order_data=req)
    except Exception as e:
        raise


def submit_market_sell(sym, qty):
    """Submit a market sell order for immediate execution. Returns order object or raises."""
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    try:
        req = MarketOrderRequest(
            symbol=sym,
            qty=float(qty),
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY
        )
        return api.submit_order(order_data=req)
    except Exception as e:
        raise


def append_trade_log(row):
    """
    Compatibility wrapper: map manager's detailed row -> your simple log_trade().
    Expected row keys: 'Symbol','Action','Qty','Price','Value','Reason','Regime','Tier','Chosen_Strategy',
                      'Chosen_Score','Buy_Date','Buy_Price','Days_Held','Unrealized_Pct','PnL','Order_ID'
    We'll map to: Action, Symbol, Time, Price, Qty, Reason, PnL (your CSV)
    Then write a richer line to position_manager_log.csv for analysis.
    """
    try:
        # ensure your header exists and write compact ledger row
        ensure_trades_log_header()

        action = row.get('Action', '') if isinstance(row, dict) else ''
        sym = row.get('Symbol', '') if isinstance(row, dict) else ''
        price = row.get('Price', row.get('Value', 0.0)) if isinstance(row, dict) else 0.0
        qty = row.get('Qty', 0.0) if isinstance(row, dict) else 0.0

        # Prefer an explicit PnL if present; otherwise compute approximate PnL
        if isinstance(row, dict) and 'PnL' in row and row.get('PnL') is not None:
            pnl = row.get('PnL')
        else:
            try:
                unreal = float(row.get('Unrealized_Pct', 0.0)) if isinstance(row, dict) else 0.0
                value = float(row.get('Value', 0.0)) if (isinstance(row, dict) and row.get('Value') is not None) else float(qty) * float(price if price is not None else 0.0)
                pnl = round(unreal * value, 4)
            except Exception:
                pnl = 0.0

        reason = row.get('Reason', '') if isinstance(row, dict) else ''

        # write single-line ledger entry (your canonical trade log)
        log_trade(action, sym, price, qty, reason, pnl)
    except Exception as e:
        print(f"⚠️ append_trade_log wrapper error (ledger write): {e}")

    # --- now write the detailed manager log (non-fatal if it fails) ---
    try:
        # append full detail for analysis; this calls the function you already defined
        append_position_manager_detail(row)
    except Exception as e:
        print(f"⚠️ append_trade_log wrapper error (detail log): {e}")


def append_position_manager_detail(row, detail_file="position_manager_log.csv"):
    """
    Append a detailed row to position_manager_log.csv in append-mode.
    Creates header if missing. Uses a simple CSV-safe approach (no quoting).
    """
    try:
        header_cols = [
            'Timestamp', 'Symbol', 'Action', 'Qty', 'Price', 'Value', 'Reason',
            'Regime', 'Tier', 'Chosen_Strategy', 'Chosen_Score',
            'Buy_Date', 'Buy_Price', 'Days_Held', 'Unrealized_Pct',
            'ATR', 'Trailing_Stop', 'Order_ID', 'Fill_Status'
        ]

        # Ensure header exists
        if not os.path.exists(detail_file):
            try:
                with open(detail_file, "w", encoding="utf-8", newline="") as f:
                    f.write(",".join(header_cols) + "\n")
            except Exception as e:
                print(f"⚠️ Could not create {detail_file} header: {e}")

        ts = datetime.utcnow().isoformat()

        # Build the row with defaults
        detail_row = {
            'Timestamp': ts,
            'Symbol': row.get('Symbol', '') if isinstance(row, dict) else '',
            'Action': row.get('Action', '') if isinstance(row, dict) else '',
            'Qty': row.get('Qty', 0.0) if isinstance(row, dict) else 0.0,
            'Price': row.get('Price', row.get('Value', 0.0)) if isinstance(row, dict) else 0.0,
            'Value': row.get('Value', round(float(row.get('Qty', 0.0)) * float(row.get('Price', 0.0)) if row.get('Price') else 0.0, 4)) if isinstance(row, dict) else 0.0,
            'Reason': row.get('Reason', '') if isinstance(row, dict) else '',
            'Regime': row.get('Regime', globals().get('regime', '')) if isinstance(row, dict) else globals().get('regime', ''),
            'Tier': row.get('Tier', globals().get('tier', '')) if isinstance(row, dict) else globals().get('tier', ''),
            'Chosen_Strategy': row.get('Chosen_Strategy', '') if isinstance(row, dict) else '',
            'Chosen_Score': row.get('Chosen_Score', 0.0) if isinstance(row, dict) else 0.0,
            'Buy_Date': row.get('Buy_Date', '') if isinstance(row, dict) else '',
            'Buy_Price': row.get('Buy_Price', 0.0) if isinstance(row, dict) else 0.0,
            'Days_Held': row.get('Days_Held', 0) if isinstance(row, dict) else 0,
            'Unrealized_Pct': row.get('Unrealized_Pct', 0.0) if isinstance(row, dict) else 0.0,
            'ATR': row.get('ATR', ''),
            'Trailing_Stop': row.get('Trailing_Stop', ''),
            'Order_ID': row.get('Order_ID', ''),
            'Fill_Status': row.get('Fill_Status', '')
        }

        # Convert to strings and append (if you expect commas in text, use csv module instead)
        line_vals = [str(detail_row[col]) for col in header_cols]
        with open(detail_file, "a", encoding="utf-8", newline="") as f:
            f.write(",".join(line_vals) + "\n")

    except Exception as e:
        print(f"⚠️ append_position_manager_detail error: {e}")



def manage_positions():
    """
    Position manager that:
      - reads portfolio CSV (PORTFOLIO),
      - monitors each open position,
      - executes partial take-profit (limit) when target reached,
      - executes stop-market sell when trailing stop is breached,
      - updates trailing stop upward as price advances (ATR-based),
      - enforces days-held forced exit,
      - logs each action and updates PORTFOLIO (sync).
    """
    # configs / defaults (tunable)
    TRAIL_ATR_MULT = float(globals().get('TRAILING_ATR_MULT', 1.5))   # trailing = price - TRAIL_ATR_MULT * ATR
    INIT_STOP_ATR_MULT = float(globals().get('STOP_ATR_MULT', 1.5))    # for reference if needed
    PARTIAL_TP_DEFAULT_PCT = float(globals().get('PARTIAL_TP_PCT', 0.06))  # 6% default if not set per position
    PARTIAL_TP_RATIO_DEFAULT = float(globals().get('PARTIAL_TP_RATIO', 0.25))  # 25% of position
    MAX_DAYS_HELD = int(globals().get('MAX_DAYS_HELD', 90))
    DRY_RUN = bool(globals().get('DRY_RUN', False))
    # load portfolio (canonical)
    if not os.path.exists(PORTFOLIO):
        print("ℹ️ manage_positions: no portfolio file present.")
        return
    port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
    if port_df.empty:
        print("ℹ️ manage_positions: portfolio empty.")
        return

    # ensure expected columns
    expected_cols = ['Symbol', 'Buy_Date', 'Buy_Price', 'Qty']
    for c in expected_cols:
        if c not in port_df.columns:
            print(f"⚠️ manage_positions: portfolio missing column {c}; aborting.")
            return

    # normalize columns that may be missing (manager will create them)
    if 'Remaining_Qty' not in port_df.columns:
        port_df['Remaining_Qty'] = port_df['Qty']
    if 'Trailing_Stop' not in port_df.columns:
        port_df['Trailing_Stop'] = np.nan
    if 'Highest_Price' not in port_df.columns:
        port_df['Highest_Price'] = port_df['Buy_Price']
    if 'Take_Target1' not in port_df.columns:
        port_df['Take_Target1'] = np.nan
    if 'Take_Ratio1' not in port_df.columns:
        port_df['Take_Ratio1'] = np.nan
    if 'Chosen_Strategy' not in port_df.columns:
        port_df['Chosen_Strategy'] = ''
    if 'Chosen_Score' not in port_df.columns:
        port_df['Chosen_Score'] = 0.0

    # iterate positions
    for idx, pos in port_df.copy().iterrows():
        sym = pos['Symbol']
        buy_date = pos['Buy_Date'] if not pd.isna(pos['Buy_Date']) else None
        try:
            days_held = (pd.Timestamp(datetime.now(timezone.utc).date()) - pd.to_datetime(buy_date).normalize()).days if buy_date is not None else 0
        except Exception:
            days_held = 0

        qty = float(pos.get('Qty', 0.0))
        remaining_qty = float(pos.get('Remaining_Qty', qty))
        buy_price = float(pos.get('Buy_Price', 0.0))
        chosen_strategy = pos.get('Chosen_Strategy', '')
        chosen_score = float(pos.get('Chosen_Score', 0.0))
        take_target = pos.get('Take_Target1', np.nan)
        take_ratio = float(pos.get('Take_Ratio1', PARTIAL_TP_RATIO_DEFAULT)) if not pd.isna(pos.get('Take_Ratio1', np.nan)) else PARTIAL_TP_RATIO_DEFAULT
        trailing_stop = pos.get('Trailing_Stop', np.nan)
        highest = pos.get('Highest_Price', buy_price)

        # fetch current price
        cur_price = get_current_price(sym)
        if cur_price is None:
            print(f"⚠️ manage_positions: cannot obtain price for {sym}, skipping.")
            continue

        # compute unrealized pct
        unreal_pct = (cur_price - buy_price) / buy_price if buy_price and buy_price > 0 else 0.0

        # compute current ATR and candidate trailing stop
        atr = get_atr_from_ohlcv(sym, window=14)
        if atr is None:
            # fallback: use a small percent
            cand_trail = cur_price - (TRAIL_ATR_MULT * max(0.01 * cur_price, 0.01))
        else:
            cand_trail = cur_price - (TRAIL_ATR_MULT * atr)

        # update highest
        if cur_price > highest:
            highest = cur_price
            port_df.at[idx, 'Highest_Price'] = highest

        # raise trailing stop only (never lower)
        if pd.isna(trailing_stop) or cand_trail > trailing_stop:
            port_df.at[idx, 'Trailing_Stop'] = round(cand_trail, 6)
            trailing_stop = cand_trail

        # ---------- Partial Take-Profit ----------
        try:
            if remaining_qty > 0 and not pd.isna(take_target) and take_target > 0:
                # if price >= target -> submit a limit sell for partial ratio
                if cur_price >= float(take_target):
                    qty_to_sell = float(max(1, math.floor(remaining_qty * take_ratio))) if remaining_qty >= 1 else remaining_qty
                    reason = f"Partial_TP_target({take_target})"
                    print(f"→ Partial TP condition hit for {sym}: price {cur_price:.4f} >= target {take_target:.4f}. Sell {qty_to_sell}")
                    if DRY_RUN:
                        print(f"   (DRY_RUN) Would place limit sell for {sym}: qty {qty_to_sell} @ {take_target:.4f}")
                        # adjust local state as if sold (for simulation)
                        remaining_qty -= qty_to_sell
                        port_df.at[idx, 'Remaining_Qty'] = remaining_qty
                        # log simulated trade
                        append_trade_log({'Symbol': sym, 'Action': 'PARTIAL_TP_SIM', 'Qty': qty_to_sell, 'Price': take_target,
                                          'Value': round(qty_to_sell * take_target, 2), 'Reason': reason,
                                          'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                          'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                          'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                    else:
                        try:
                            order = submit_limit_sell(sym, qty_to_sell, limit_price=float(take_target))
                            # update remaining qty after order placed (we assume it will fill; in production reconcile using order status)
                            remaining_qty -= qty_to_sell
                            port_df.at[idx, 'Remaining_Qty'] = remaining_qty
                            append_trade_log({'Symbol': sym, 'Action': 'PARTIAL_TP', 'Qty': qty_to_sell, 'Price': float(take_target),
                                              'Value': round(qty_to_sell * float(take_target), 2), 'Reason': reason,
                                              'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                              'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                              'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                        except Exception as e:
                            print(f"⚠️ Partial TP failed for {sym}: {e}")
                            append_trade_log({'Symbol': sym, 'Action': 'PARTIAL_TP_FAILED', 'Qty': qty_to_sell, 'Price': float(take_target),
                                              'Value': round(qty_to_sell * float(take_target), 2), 'Reason': f"PartialTPFail:{e}",
                                              'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                              'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                              'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
        except Exception as e:
            print(f"⚠️ Partial TP check error for {sym}: {e}")

        # ---------- Trailing stop hit -> stop-market sell for remaining shares ----------
        try:
            if remaining_qty > 0 and (not pd.isna(trailing_stop)) and cur_price <= trailing_stop:
                reason = f"Trailing_Stop_Hit({round(trailing_stop,4)})"
                print(f"‼️ Trailing stop triggered for {sym}: price {cur_price:.4f} <= trailing_stop {trailing_stop:.4f}. Sell {remaining_qty}")
                if DRY_RUN:
                    print(f"   (DRY_RUN) Would execute market sell for {sym} qty {remaining_qty}")
                    append_trade_log({'Symbol': sym, 'Action': 'STOP_SIM', 'Qty': remaining_qty, 'Price': cur_price,
                                      'Value': round(remaining_qty * cur_price, 2), 'Reason': reason,
                                      'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                      'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                      'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                    # simulate removal
                    port_df.at[idx, 'Remaining_Qty'] = 0.0
                    port_df.at[idx, 'Qty'] = 0.0
                else:
                    try:
                        # === CRITICAL: Verify position exists in Alpaca BEFORE selling ===
                        try:
                            pos = api.get_open_position(sym)
                            alpaca_qty = float(pos.qty)
                            if alpaca_qty <= 0:
                                print(f"⚠️ Skipping trailing stop for {sym}: Alpaca position qty={alpaca_qty} <= 0")
                                port_df.at[idx, 'Remaining_Qty'] = 0.0
                                port_df.at[idx, 'Qty'] = 0.0
                                continue
                            # Use the smaller of CSV qty and Alpaca qty to prevent overselling
                            actual_sell_qty = min(remaining_qty, alpaca_qty)
                            if actual_sell_qty < remaining_qty:
                                print(f"⚠️ Adjusting sell qty for {sym}: CSV={remaining_qty} > Alpaca={alpaca_qty}. Using {actual_sell_qty}")
                        except Exception as pos_err:
                            # Position not found in Alpaca - skip this sell
                            print(f"🚫 Trailing stop skipped for {sym}: Position not found in Alpaca ({pos_err})")
                            port_df.at[idx, 'Remaining_Qty'] = 0.0
                            port_df.at[idx, 'Qty'] = 0.0
                            continue
                        # === END POSITION CHECK ===
                        
                        order = submit_market_sell(sym, qty=actual_sell_qty)
                        append_trade_log({'Symbol': sym, 'Action': 'STOP_SELL', 'Qty': actual_sell_qty, 'Price': cur_price,
                                          'Value': round(actual_sell_qty * cur_price, 2), 'Reason': reason,
                                          'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                          'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                          'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                        # update port_df; in real life reconcile with fills
                        port_df.at[idx, 'Remaining_Qty'] = 0.0
                        port_df.at[idx, 'Qty'] = 0.0
                    except Exception as e:
                        print(f"⚠️ STOP sell failed for {sym}: {e}")
                        append_trade_log({'Symbol': sym, 'Action': 'STOP_SELL_FAILED', 'Qty': remaining_qty, 'Price': cur_price,
                                          'Value': round(remaining_qty * cur_price, 2), 'Reason': f"StopSellFail:{e}",
                                          'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                          'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                          'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
        except Exception as e:
            print(f"⚠️ Trailing stop handling error for {sym}: {e}")

        # ---------- Days-held forced exit (if configured) ----------
        try:
            # if held longer than MAX_DAYS_HELD and negative or low expectancy -> sell
            if days_held >= MAX_DAYS_HELD and remaining_qty > 0 and unreal_pct < 0.01:
                reason = f"DaysHeld_Exit({days_held})"
                print(f"⏳ Days-held exit for {sym}: {days_held} days held, unreal_pct {unreal_pct:.3f}")
                if DRY_RUN:
                    print(f"   (DRY_RUN) Would market-sell remaining {remaining_qty} of {sym}")
                    append_trade_log({'Symbol': sym, 'Action': 'DAYS_HELD_SIM', 'Qty': remaining_qty, 'Price': cur_price,
                                      'Value': round(remaining_qty * cur_price, 2), 'Reason': reason,
                                      'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                      'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                      'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                    port_df.at[idx, 'Remaining_Qty'] = 0.0
                    port_df.at[idx, 'Qty'] = 0.0
                else:
                    try:
                        # === CRITICAL: Verify position exists in Alpaca BEFORE selling ===
                        try:
                            pos = api.get_open_position(sym)
                            alpaca_qty = float(pos.qty)
                            if alpaca_qty <= 0:
                                print(f"⚠️ Skipping days-held sell for {sym}: Alpaca qty={alpaca_qty} <= 0")
                                port_df.at[idx, 'Remaining_Qty'] = 0.0
                                port_df.at[idx, 'Qty'] = 0.0
                                continue
                            actual_sell_qty = min(remaining_qty, alpaca_qty)
                        except Exception:
                            print(f"🚫 Days-held sell skipped for {sym}: Position not found in Alpaca")
                            port_df.at[idx, 'Remaining_Qty'] = 0.0
                            port_df.at[idx, 'Qty'] = 0.0
                            continue
                        # === END POSITION CHECK ===
                        
                        order = submit_market_sell(sym, qty=actual_sell_qty)
                        append_trade_log({'Symbol': sym, 'Action': 'DAYS_HELD_SELL', 'Qty': actual_sell_qty, 'Price': cur_price,
                                          'Value': round(actual_sell_qty * cur_price, 2), 'Reason': reason,
                                          'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                          'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                          'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
                        port_df.at[idx, 'Remaining_Qty'] = 0.0
                        port_df.at[idx, 'Qty'] = 0.0
                    except Exception as e:
                        print(f"⚠️ Days-held market-sell failed for {sym}: {e}")
                        append_trade_log({'Symbol': sym, 'Action': 'DAYS_HELD_FAILED', 'Qty': remaining_qty, 'Price': cur_price,
                                          'Value': round(remaining_qty * cur_price, 2), 'Reason': f"DaysHeldFail:{e}",
                                          'Regime': globals().get('regime', ''), 'Tier': globals().get('tier', ''), 'Chosen_Strategy': chosen_strategy,
                                          'Chosen_Score': chosen_score, 'Buy_Date': buy_date, 'Buy_Price': buy_price,
                                          'Days_Held': days_held, 'Unrealized_Pct': unreal_pct})
        except Exception as e:
            print(f"⚠️ Days-held check error for {sym}: {e}")

        # If remaining_qty == 0, remove or archive the position row
        try:
            if float(port_df.at[idx, 'Remaining_Qty']) <= 0:
                print(f"✅ Position {sym} fully closed; removing from portfolio.")
                # optionally move to closed positions file before dropping
                closed_row = port_df.loc[[idx]].copy()
                closed_row['Close_Date'] = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
                closed_row['Close_Price'] = cur_price
                # append to closed log (optional)
                try:
                    closed_log = "closed_positions.csv"
                    if os.path.exists(closed_log):
                        old = pd.read_csv(closed_log)
                        new_df = pd.concat([old, closed_row], ignore_index=True)
                        new_df.to_csv(closed_log, index=False)
                    else:
                        closed_row.to_csv(closed_log, index=False)
                except Exception:
                    pass
                # drop from portfolio
                port_df.drop(index=idx, inplace=True)
        except Exception as e:
            print(f"⚠️ Post-close cleanup error for {sym}: {e}")

    # end for

    # persist updated portfolio to PORTFOLIO CSV
    try:
        port_df.to_csv(PORTFOLIO, index=False)
    except Exception as e:
        print(f"⚠️ Could not persist portfolio CSV after manage_positions: {e}")

    print("ℹ️ manage_positions: completed.")
    return

# ---------------- end position manager ----------------

try:
    condition_stats = []
    condition_cols = [c for c in default_weights]

    for cond in condition_cols:
        wins, losses, total_pnl = 0, 0, []

        for _, row in sell_trades.iterrows():
            sym, time_str, pnl = row['Symbol'], row['Time'], float(row['Spread'])
            trade_date = pd.to_datetime(time_str).strftime('%Y-%m-%d')
            match = indicators[(indicators['Symbol'] == sym) & (indicators['Date'] == trade_date)]

            if match.empty:
                continue

            match_row = match.iloc[0]
            if cond in match_row and match_row[cond] == 1:
                total_pnl.append(pnl)
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1

        if wins + losses > 0:
            avg_pnl = round(np.mean(total_pnl), 2)
            winrate = round((wins / (wins + losses)) * 100, 2)
        else:
            avg_pnl = 0
            winrate = 0

        condition_stats.append({
            "Condition": cond,
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_%": winrate,
            "Avg_PnL": avg_pnl
        })

    # If condition_stats is empty (no trades yet), create an empty DF with correct columns
    if not condition_stats:
        perf_df = pd.DataFrame(columns=["Condition", "Wins", "Losses", "Win_Rate_%", "Avg_PnL"])
    else:
        perf_df = pd.DataFrame(condition_stats)
        
    perf_df = perf_df.sort_values(by="Win_Rate_%", ascending=False)
    perf_df.to_csv("condition_performance.csv", index=False)
    print(f"📊 Saved condition performance leaderboard ({len(perf_df)} rows) → condition_performance.csv")
    
    # === NEW: Continuous Feature Performance (Repair) ===
    # Calculates correlation of continuous features (Mu, Sigma, RSI, etc.) vs PnL
    try:
        continuous_stats = []
        # Use keys from weights that are likely continuous (skip binary flags if possible, or just include all)
        # We will check if the column exists in indicators and is numeric.
        feature_keys = [k for k in default_weights.keys()]
        
        # Prepare data containers
        feature_data = {k: {'vals': [], 'pnls': []} for k in feature_keys}
        
        for _, row in sell_trades.iterrows():
            sym, time_str, pnl = row['Symbol'], row['Time'], float(row['Spread'])
            trade_date = pd.to_datetime(time_str).strftime('%Y-%m-%d')
            match = indicators[(indicators['Symbol'] == sym) & (indicators['Date'] == trade_date)]
            
            if match.empty:
                continue
            
            match_row = match.iloc[0]
            for feat in feature_keys:
                if feat in match_row:
                    try:
                        val = float(match_row[feat])
                        feature_data[feat]['vals'].append(val)
                        feature_data[feat]['pnls'].append(pnl)
                    except:
                        pass

        # Compute Correlation / Stats
        for feat, data in feature_data.items():
            if len(data['vals']) > 5: # Need minimal samples
                try:
                    corr, _ = ss.pearsonr(data['vals'], data['pnls'])
                except:
                    corr = 0.0
                avg_val = np.mean(data['vals'])
            else:
                corr = 0.0
                avg_val = 0.0
                
            continuous_stats.append({
                "Feature": feat,
                "Correlation_vs_PnL": round(corr, 4),
                "Avg_Value": round(avg_val, 4),
                "Sample_Count": len(data['vals'])
            })
            
        cont_df = pd.DataFrame(continuous_stats)
        if cont_df.empty:
             cont_df = pd.DataFrame(columns=["Feature", "Correlation_vs_PnL", "Avg_Value", "Sample_Count"])
             
        cont_df = cont_df.sort_values(by="Correlation_vs_PnL", ascending=False)
        cont_df.to_csv("continuous_feature_perf.csv", index=False)
        print(f"📈 Saved continuous feature performance ({len(cont_df)} features) → continuous_feature_perf.csv")
        
    except Exception as e:
        print(f"❌ Continuous Perf error: {e}")
        # Ensure file exists even on error
        if not os.path.exists("continuous_feature_perf.csv"):
             pd.DataFrame(columns=["Feature", "Correlation_vs_PnL", "Avg_Value", "Sample_Count"]).to_csv("continuous_feature_perf.csv", index=False)
    perf_df = perf_df.sort_values(by="Win_Rate_%", ascending=False)
    perf_df.to_csv("condition_performance.csv", index=False)
    print("📊 Saved condition performance leaderboard → condition_performance.csv")

except Exception as e:
    print(f"❌ Leaderboard error: {e}")

def approve_sell(sym, buy_date, reason="Banking", hold_buffer_days=1):
    """
    Checks if a stock can be sold based on holding rules & strategy.
    - Before Wednesday: must meet dynamic hold days
    - Wednesday onward: must meet hold_buffer_days
    Applies normal selling logic in both cases.
    """
    dh = days_held(buy_date)
    weekday = datetime.today().weekday()  # Monday=0, Sunday=6

    # Before Wednesday — dynamic hold rules
    if weekday < 2:  # Mon(0) or Tue(1)
        # Get stock's dynamic hold requirement
        try:
            port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
            dyn_hold = port_df.loc[port_df['Symbol'] == sym, 'Dynamic_Hold_Days']
            dyn_hold_days = int(dyn_hold.iloc[0]) if not dyn_hold.empty else 2
        except Exception as e:
            print(f"⚠️ Could not get dynamic hold days for {sym}: {e}")
            dyn_hold_days = 2

        # Enforce min hold before selling
        if dh < dyn_hold_days:
            print(f"⏳ Skipping {sym} {reason}: Only held {dh} days (< dynamic {dyn_hold_days})")
            return False

    # From Wednesday onward — simpler hold buffer rule
    else:
        if dh < hold_buffer_days:
            print(f"⏳ Skipping {sym} {reason}: Only held {dh} days (< {hold_buffer_days})")
            return False

    # === Strategy approval (score check) ===
    if os.path.exists(IND_CSV):
        try:
            ind_df = pd.read_csv(IND_CSV)
            score = ind_df.loc[ind_df['Symbol'] == sym, 'Total_Score']
            if not score.empty and score.iloc[0] >= 0.65:
                print(f"⚠️ Skipping {sym} {reason}: Still high scoring ({score.iloc[0]:.3f})")
                return False
        except Exception as e:
            print(f"⚠️ Could not check strategy approval for {sym}: {e}")

    return True


def mine_weekly_patterns(indicator_file=IND_CSV, output_file="weekly_success_patterns.csv"):
    try:
        df = pd.read_csv(indicator_file, parse_dates=['Date'])
        
        # Map weight keys to actual indicator column names in the CSV
        # These are the numeric indicator columns we can use for pattern mining
        indicator_cols_available = [col for col in df.columns if col not in ['Symbol', 'Date', 'Price', 'Total_Score', 'Total_Score_ML', 'Total_Score_BUYUP', 'mu_score', 'sigma_score']]
        
        # Filter to columns that exist and are numeric
        condition_cols = []
        for col in indicator_cols_available:
            if col in df.columns:
                try:
                    # Check if column is numeric by testing conversion
                    pd.to_numeric(df[col], errors='coerce')
                    condition_cols.append(col)
                except Exception:
                    pass
        
        if not condition_cols:
            print("⚠️ No valid indicator columns found for pattern mining. Skipping.")
            return
            
        pattern_rows = []

        # Calculate last full week dates (Monday-Friday)
        today = datetime.today()
        last_monday = today - timedelta(days=today.weekday() + 7)
        last_friday = last_monday + timedelta(days=4)

        print(f"🔍 Analyzing last week: {last_monday.strftime('%Y-%m-%d')} to {last_friday.strftime('%Y-%m-%d')}")

        # Filter to last week's data
        weekly_data = df[
            (df['Date'] >= last_monday.strftime('%Y-%m-%d')) &
            (df['Date'] <= last_friday.strftime('%Y-%m-%d'))
        ]

        if weekly_data.empty:
            print("⚠️ No data for last week in indicators file. Pattern mining skipped.")
            return

        # Get top 15 performers of the week
        top_performers = []
        for symbol in weekly_data['Symbol'].unique():
            stock_data = weekly_data[weekly_data['Symbol'] == symbol].sort_values('Date')

            if len(stock_data) < 2:
                continue

            monday_data = stock_data[stock_data['Date'] == last_monday.strftime('%Y-%m-%d')]
            friday_data = stock_data[stock_data['Date'] == last_friday.strftime('%Y-%m-%d')]

            if monday_data.empty or friday_data.empty:
                continue

            monday_row = monday_data.iloc[0]
            friday_row = friday_data.iloc[0]
            weekly_return = (friday_row['Price'] - monday_row['Price']) / monday_row['Price'] * 100

            # Safely extract condition values, defaulting to 0 if column missing or non-numeric
            def safe_get_value(row, col):
                try:
                    val = row.get(col, 0)
                    if pd.isna(val):
                        return 0
                    return int(float(val)) if float(val) in [0, 1] else (1 if float(val) > 0.5 else 0)
                except Exception:
                    return 0
            
            top_performers.append({
                'Symbol': symbol,
                'Return': weekly_return,
                'Monday_Conditions': tuple(safe_get_value(monday_row, col) for col in condition_cols)
            })

        # Sort by best performance
        top_performers.sort(key=lambda x: x['Return'], reverse=True)
        top_15 = top_performers[:15]

        # Save patterns
        for stock in top_15:
            pattern_rows.append({
                "Symbol": stock['Symbol'],
                "Return": stock['Return'],
                "Combo": str(stock['Monday_Conditions'])
            })

        if pattern_rows:
            pattern_df = pd.DataFrame(pattern_rows)
            pattern_df.to_csv(output_file, index=False)
            print(f"✅ Saved {len(pattern_df)} top patterns from last week")

            # Indicator frequency boost
            # Only boost indicators that exist in both condition_cols and weights
            indicator_counts = {col: 0 for col in condition_cols}
            for stock in top_15:
                for i, col in enumerate(condition_cols):
                    if stock['Monday_Conditions'][i] == 1:
                        indicator_counts[col] += 1

            for col, count in indicator_counts.items():
                if count >= 5:  # appeared in >33% of top performers
                    # Only update if this column exists in weights dict
                    # Skip if it's an actual indicator column that doesn't have a weight mapping
                    if col in weights:
                        boost_factor = 1 + (count / 15) * 0.3
                        weights[col] = min(2.0, weights[col] * boost_factor)
                        weights[col] = round(weights[col], 4)
                        print(f"🚀 Boosted {col} by {((boost_factor - 1) * 100):.1f}% (appeared {count}/15 times)")
                    # else: silently skip columns that don't have weight mappings

            with open(WEIGHTS_FILE, 'w') as f:
                json.dump(weights, f, indent=2)
        else:
            print("⚠️ No top patterns found for last week")

    except Exception as e:
        print(f"❌ Weekly pattern miner error: {e}")
def load_banking_status():
    """Load today's banking status and last_banked_equity."""
    if os.path.exists(BANKING_STATUS_FILE):
        with open(BANKING_STATUS_FILE, "r") as f:
            data = f.read().strip().split(",")
            if len(data) == 3:
                saved_date, done_today, last_equity = data
                if saved_date == datetime.now().strftime("%Y-%m-%d"):
                    return done_today.lower() == "true", float(last_equity)
    return False, None  # No banking done today

def save_banking_status(done_today, last_equity):
    """Save today's banking status and last equity."""
    with open(BANKING_STATUS_FILE, "w") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d')},{done_today},{last_equity:.2f}")

def trigger_banking_all(top_buy_candidates):
    banked_file = "banked_cash.txt"
    if os.path.exists(banked_file):
        try:
            with open(banked_file, "r") as f:
                banked_cash = float(f.read().strip() or 0.0)
        except:
            banked_cash = 0.0
    else:
        banked_cash = 0.0

    if os.path.exists(PORTFOLIO):
        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
        if not port_df.empty:
            port_df['Qty'] = pd.to_numeric(port_df['Qty'], errors='coerce').fillna(0.0)
            port_df['Buy_Price'] = pd.to_numeric(port_df['Buy_Price'], errors='coerce').fillna(0.0)
    else:
        port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])

    positions = []
    try:
        if api is None:
            positions = []
        else:
            # Modern alpaca-py: get_all_positions() returns list of Position objects
            alpaca_positions = api.get_all_positions()
            # Convert to expected dictionaries for compatibility
            positions = [p.model_dump() for p in alpaca_positions]
    except Exception as e:
        print(f"⚠️ Could not fetch Alpaca positions: {e}")
        positions = []

    top_symbols = set(top_buy_candidates['Symbol'].tolist()) if (
        top_buy_candidates is not None and not top_buy_candidates.empty) else set()

    # === Updated Banking Logic: Per-Stock Target ($15) or Friday Close (Sat 1AM) ===
    # 1. Per-Stock Target: simple check if PnL >= $15
    # 2. Friday Close: check if Saturday 1AM (Day=5 is Sat, Hour=1)
    
    now = datetime.now()
    # Weekday 0=Mon, 5=Sat. For "Friday Banking" at Sat 1AM local:
    is_friday_banking_time = (now.weekday() == 5 and now.hour == 1)
    
    if is_friday_banking_time:
        print("🕒 SATURDAY 1AM DETECTED: Triggering Friday Session Banking...")
        
    # Get PDT status
    try:
        acct = api.get_account()
        dt_count = int(acct.daytrade_count)
    except:
        dt_count = 3 # Assume worst case if fail
        
    for pos in positions:
        sym = pos['symbol'] if isinstance(pos, dict) else pos.symbol
        try:
            available_qty = float(pos['qty'] if isinstance(pos, dict) else pos.qty)
            live_price = float(pos['current_price'] if isinstance(pos, dict) else pos.current_price)
            avg_entry = float(pos.get('avg_entry_price', 0.0) if isinstance(pos, dict) else getattr(pos, 'avg_entry_price', 0.0) or 0.0)
        except Exception:
            continue
            
        if sym in top_symbols:
            continue
            
        # PnL Calc
        total_pnl = round((live_price - avg_entry) * available_qty, 2) if avg_entry != 0 else 0.0
        gain_pct = ((live_price - avg_entry) / avg_entry * 100) if avg_entry else 0.0
        
        should_bank = False
        reason = ""
        
        # Condition A: Per-Stock Profit Target
        if total_pnl >= DAILY_PROFIT_TARGET_DOLLARS:
            should_bank = True
            reason = f"Target Profit (${total_pnl:.2f} >= ${DAILY_PROFIT_TARGET_DOLLARS})"
            
        # Condition B: Friday Banking (Bank ALL positive positions)
        if is_friday_banking_time and total_pnl > 0:
            should_bank = True
            reason = f"Friday Session Banking (Sat 1AM)"
            
        if not should_bank:
            if total_pnl > 0:
                 pass # Positive but not target
            continue
            
        # === EXECUTION WITH PDT PROTECTION ===
        # If we bought TODAY, selling is a Day Trade.
        # If dt_count >= 3, we MUST NOT sell immediately. Queue for Next Open.
        
        buy_date_str = None
        if sym in port_df['Symbol'].values:
            buy_date_str = port_df.loc[port_df['Symbol'] == sym, 'Buy_Date'].iloc[0]
            
        is_day_trade = False
        try:
            if buy_date_str:
                bd = parser.parse(str(buy_date_str)).date()
                if bd == date.today():
                    is_day_trade = True
        except:
            is_day_trade = True # conservative
            
        # Import Order types
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        
        time_force = TimeInForce.DAY
        log_note = reason
        
        if is_day_trade and dt_count >= 3:
            print(f"⚠️ PDT RISK on {sym} (DayTradeCount={dt_count}, Bought Today). Queuing for NEXT OPEN.")
            time_force = TimeInForce.OPG
            log_note += " (Queued OPG for PDT)"
        elif is_day_trade:
             print(f"ℹ️ {sym} is a Day Trade (Count {dt_count}/3). Selling allowed.")
             
        try:
            # Safe clamping
            safe_qty = Decimal(str(available_qty)).quantize(Decimal('0.000001'), rounding=ROUND_DOWN)
            if safe_qty <= 0: continue
            
            sell_req = MarketOrderRequest(
                symbol=sym,
                qty=float(safe_qty),
                side=OrderSide.SELL,
                time_in_force=time_force
            )
            api.submit_order(order_data=sell_req)
            print(f"✅ BANKING {sym}: {log_note} | PnL ${total_pnl:.2f}")
            
            # If OPG, we don't strictly remove from portfolio CSV yet as it's pending? 
            # Actually, standard behavior is remove from CSV so bot doesn't re-manage it.
            # If order fails/cancels, sync will catch it later.
            
            banked_cash = round(banked_cash + total_pnl, 2)
            with open(banked_file, "w") as f:
                f.write(str(banked_cash))

            now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open(TRADES_LOG, 'a') as f:
                f.write(f"SELL,{sym},{now_str},{live_price},{safe_qty},{log_note},{total_pnl}\n")

            if sym in port_df['Symbol'].values:
                port_df = port_df[port_df['Symbol'] != sym]
                port_df.to_csv(PORTFOLIO, index=False)
                
            try:
                recalc_used_avail()
            except: pass
            
        except Exception as e:
            print(f"❌ Could not bank {sym}: {e}")

    print(f"💰 Banking check complete. Total banked cash: ${banked_cash:.2f}")


##Dashboard##
# === Create Weekly Top Strategies CSV
top_df = perf_df.sort_values(by="Win_Rate_%", ascending=False).head(3)
top_df.to_csv("top_strategies_weekly.csv", index=False)
print("📤 Exported weekly top strategies → top_strategies_weekly.csv")

# === Generate Dashboard HTML
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Strategy Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f4f4f4; }
        table { border-collapse: collapse; width: 80%; margin: auto; background: #fff; }
        th, td { padding: 12px; border: 1px solid #ccc; text-align: center; }
        th { background-color: #0074D9; color: white; }
        tr:nth-child(even) { background-color: #f2f2f2; }
        .top { background-color: #2ECC40; color: #fff; font-weight: bold; }
    </style>
</head>
<body>
    <h2 style="text-align:center;">📊 Strategy Condition Dashboard</h2>
    <table>
        <tr>
            <th>Condition</th>
            <th>Wins</th>
            <th>Losses</th>
            <th>Win Rate (%)</th>
            <th>Avg PnL</th>
        </tr>
        {% for row in data %}
        <tr class="{{ 'top' if row['Condition'] in top_conditions else '' }}">
            <td>{{ row['Condition'] }}</td>
            <td>{{ row['Wins'] }}</td>
            <td>{{ row['Losses'] }}</td>
            <td>{{ row['Win_Rate_%'] }}</td>
            <td>{{ row['Avg_PnL'] }}</td>
        </tr>
        {% endfor %}
    </table>
    <p style="text-align:center;">Updated on {{ now }}</p>
</body>
</html>
"""

# Generate the HTML dashboard
dashboard_data = perf_df.to_dict(orient='records')
template = Template(html_template)
html = template.render(data=dashboard_data, top_conditions=top_df['Condition'].tolist(), now=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

with open("dashboard.html", "w", encoding='utf-8') as f:
    f.write(html)

print("📈 Dashboard saved as dashboard.html")

# ===========================
# STRATEGY DASHBOARD EXPORTER
# ===========================
def export_dashboard(trade_log_path=TRADES_LOG, port_path=PORTFOLIO, out_path="dashboard_summary.csv"):
    if not os.path.exists(trade_log_path):
        print("📭 No trades to summarize.")
        return

    df = pd.read_csv(trade_log_path)
    df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
    df['Date'] = df['Time'].dt.date

    summary = {}

    # --- 1. Weekly PnL ---
    weekly = df[df['Action'] == 'SELL'].copy()
    weekly['PnL'] = weekly['Spread']
    weekly['Week'] = weekly['Time'].dt.strftime('%Y-%U')
    weekly_pnl = weekly.groupby('Week')['PnL'].sum().reset_index()
    summary['Weekly_PnL'] = weekly_pnl

    # --- 2. Top Reasons (Strategies) ---
    df['PatternMatch'] = df['Reason'].str.contains("PatternMatch", case=False)
    reasons = df[df['Action'] == 'BUY']['Reason'].value_counts().reset_index()
    reasons.columns = ['Strategy_Reason', 'Count']

    # Save PatternMatch count separately (optional)
    pattern_count = df[df['PatternMatch'] == True].shape[0]
    with open(out_path, 'a') as f:
        f.write(f"\n\nPatternMatch Trades,{pattern_count}\n")

    reasons.columns = ['Strategy_Reason', 'Count']
    summary['Top_Strategies'] = reasons

    # --- 3. Portfolio Stats ---
    if os.path.exists(port_path):
        pf = pd.read_csv(port_path)
        if not pf.empty:
            pf_stats = {
                "Total Positions": len(pf),
                "Invested Amount": round((pf['Buy_Price'] * pf['Qty']).sum(), 2),
                "Avg Buy Price": round(pf['Buy_Price'].mean(), 2),
                "Oldest Buy Date": pf['Buy_Date'].min()
            }
            summary['Portfolio_Stats'] = pf_stats

    # --- 4. Save to CSV ---
    with open(out_path, 'w') as f:
        f.write("=== Weekly PnL ===\n")
        summary['Weekly_PnL'].to_csv(f, index=False)
        f.write("\n\n=== Top Strategies ===\n")
        summary['Top_Strategies'].to_csv(f, index=False)
        f.write("\n\n=== Portfolio Stats ===\n")
        for k, v in summary.get('Portfolio_Stats', {}).items():
            f.write(f"{k},{v}\n")

    print(f"📊 Dashboard summary exported to {out_path}")

def is_tradable_and_fractionable(symbol, api):
    try:
        asset = api.get_asset(symbol)
        return asset.tradable and asset.fractionable
    except:
        return False
def load_and_clean_portfolio():
    """Load portfolio, clean NaN/NaT, recalc used & avail."""
    global used, avail

    if os.path.exists(PORTFOLIO):
        port_df = pd.read_csv(PORTFOLIO)

        # Drop rows without a valid symbol
        port_df = port_df.dropna(subset=['Symbol'])
        port_df = port_df[port_df['Symbol'].astype(str).str.strip() != ""]

        # Fix date column (NaT if invalid)
        if 'Buy_Date' in port_df.columns:
            port_df['Buy_Date'] = pd.to_datetime(port_df['Buy_Date'], errors='coerce')

        # Ensure numeric values for Qty and Buy_Price
        if 'Qty' in port_df.columns:
            port_df['Qty'] = pd.to_numeric(port_df['Qty'], errors='coerce').fillna(0.0)
        if 'Buy_Price' in port_df.columns:
            port_df['Buy_Price'] = pd.to_numeric(port_df['Buy_Price'], errors='coerce').fillna(0.0)

        # Remove rows where Qty <= 0
        port_df = port_df[port_df['Qty'] > 0]

        # Save cleaned file
        port_df.to_csv(PORTFOLIO, index=False)

        # Calculate used and available budget
        used = (port_df['Buy_Price'] * port_df['Qty']).sum()
        avail = max(0.0, MAX_BUDGET - used)

    else:
        port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])
        # Create the portfolio file so subsequent reads don't fail
        port_df.to_csv(PORTFOLIO, index=False)
        used = 0.0
        avail = MAX_BUDGET

    return port_df

# ===========================
# SECTION 4: Main Loop with Weighted Scoring
# ===========================
ind_df = pd.read_csv(IND_CSV)
ind_df = ind_df.sort_values(by='Total_Score', ascending=False)
print("\U0001F501 Starting hourly trading loop. Press Ctrl+C to stop.")

## section 4.1
# ===========================
# NEW SECTION: Weekly Profit Target Tracker
# ===========================
def check_weekly_progress():
    try:
        if not os.path.exists(TRADES_LOG):
            return  # No trades yet

        df = pd.read_csv(TRADES_LOG)
        df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
        df = df.dropna(subset=['Time'])

        df['Week'] = df['Time'].dt.isocalendar().week
        df['Year'] = df['Time'].dt.year
        df['Day'] = df['Time'].dt.day_name()

        # Only use SELL trades with valid Spread
        sell_df = df[df['Action'] == 'SELL'].copy()
        sell_df['PnL'] = pd.to_numeric(sell_df['Spread'], errors='coerce')
        sell_df = sell_df.dropna(subset=['PnL'])

        week_now = datetime.today().isocalendar().week
        year_now = datetime.today().year

        week_df = sell_df[(sell_df['Week'] == week_now) & (sell_df['Year'] == year_now)]

        total_pnl = week_df['PnL'].sum()
        target = round(MAX_BUDGET * 0.04, 2)
        pct = round((total_pnl / MAX_BUDGET) * 100, 2)

        status = "✅ On Track" if pct >= ((datetime.today().weekday() + 1) / 5) * 4 else "⚠️ Behind"
        log = f"{date.today()},{total_pnl:.2f},{pct:.2f},{status}"

        print(f"📊 Weekly PnL: ${total_pnl:.2f} | {pct}% of Target ({target}) → {status}")

        # Avoid duplicate logs for today
        log_path = "weekly_pnl_log.csv"
        if os.path.exists(log_path):
            with open(log_path, "r", encoding='utf-8') as f:
                lines = f.readlines()
            lines = [line for line in lines if not line.startswith(str(date.today()))]
        else:
            lines = []

        lines.append(log + "\n")

        with open(log_path, "w", encoding='utf-8') as f:
            f.writelines(lines)

    except Exception as e:
        print(f"❗ Weekly PnL Check Error: {e}")


# Load indicators before main loop
if os.path.exists(IND_CSV):
    ind_df = pd.read_csv(IND_CSV)
else:
    # Run your indicator calculation if needed
    print("⚠️ Indicator file missing, running indicator calculation...")
    # [Add your indicator calculation code here]
    ind_df = pd.read_csv(IND_CSV)
def recalc_used_avail():
    global used, avail
    # Clean portfolio first
    if os.path.exists(PORTFOLIO):
        tmp = pd.read_csv(PORTFOLIO)

        # === CLEAN STEP ===
        tmp = tmp.dropna(subset=['Symbol'])
        tmp = tmp[tmp['Symbol'].astype(str).str.strip() != ""]
        if 'Buy_Date' in tmp.columns:
            tmp['Buy_Date'] = pd.to_datetime(tmp['Buy_Date'], errors='coerce')
        if 'Qty' in tmp.columns:
            tmp['Qty'] = pd.to_numeric(tmp['Qty'], errors='coerce').fillna(0.0)
        if 'Buy_Price' in tmp.columns:
            tmp['Buy_Price'] = pd.to_numeric(tmp['Buy_Price'], errors='coerce').fillna(0.0)
        tmp = tmp[tmp['Qty'] > 0]  # remove zero qty

        # Save cleaned portfolio
        tmp.to_csv(PORTFOLIO, index=False)

        used = float((tmp['Buy_Price'] * tmp['Qty']).sum()) if not tmp.empty else 0.0
    else:
        used = 0.0

    avail = max(0.0, MAX_BUDGET - used)

# -------------------- Regime detection & drawdown-tier helpers --------------------

# ====== Regime state + index data helpers (yfinance-backed) ======



REGIME_STATE_FILE = "regime_state.json"

# Use yfinance index ticker for the Dow Jones Industrial Average.
# '^DJI' is the Yahoo ticker for the Dow index. If you prefer the DIA ETF use 'DIA'.
INDEX_CONFIG = {
    'DJI': {'name': 'Dow', 'ticker': '^DJI'},
}
PRIMARY_INDEX = 'DJI'


def load_regime_state():
    if os.path.exists(REGIME_STATE_FILE):
        try:
            with open(REGIME_STATE_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ load_regime_state: failed parse {REGIME_STATE_FILE}: {e}")
            return {}
    return {}


def save_regime_state(state):
    try:
        tmp = REGIME_STATE_FILE + ".tmp"
        with open(tmp, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        os.replace(tmp, REGIME_STATE_FILE)
    except Exception as e:
        print(f"⚠️ save_regime_state: could not save regime state: {e}")


def _append_index_price(state, index_key, price_ts):
    """
    Append (price, iso_ts) to state[index_key]['prices'] and keep last 10 entries.
    """
    state.setdefault(index_key, {})
    state[index_key].setdefault('prices', [])
    state[index_key].setdefault('regime_history', [])
    state[index_key]['prices'].append(price_ts)
    state[index_key]['prices'] = state[index_key]['prices'][-10:]
    return state


def get_index_prev_open_via_yf(ticker='^DJI', lookback_days=7):
    """
    Robust fetch: daily (auto_adjust=False) then intraday fallback that selects the first minute
    on today's date (if daily Open is missing).
    Returns: {'prev_close': float|None, 'today_open': float|None, 'daily': DataFrame|None}
    """
    def flatten_columns(df):
        """Flatten MultiIndex columns if present (yfinance sometimes returns these)."""
        if df is None or df.empty:
            return df
        if isinstance(df.columns, pd.MultiIndex):
            # Take the first level (e.g., 'Close' from ('Close', '^DJI'))
            df.columns = df.columns.get_level_values(0)
        return df
    
    try:
        daily = yf.download(tickers=ticker, period=f"{lookback_days}d", interval='1d',
                            progress=False, threads=False, auto_adjust=False)
        
        # Flatten MultiIndex columns if present
        daily = flatten_columns(daily)
        
        if daily is None or daily.empty:
            print(f"[YF] daily empty for {ticker}")
            return {'prev_close': None, 'today_open': None, 'daily': None}

        # Check if 'Close' column exists
        if 'Close' not in daily.columns:
            print(f"[YF] 'Close' column missing for {ticker}. Columns: {list(daily.columns)}")
            return {'prev_close': None, 'today_open': None, 'daily': None}
            
        daily = daily.dropna(subset=['Close'])
        if len(daily) == 0:
            print(f"[YF] daily (post-dropna) empty for {ticker}")
            return {'prev_close': None, 'today_open': None, 'daily': None}

        prev_close = float(daily['Close'].iloc[-2]) if len(daily) >= 2 else None

        # try daily Open first (may be NaN)
        today_open = None
        if 'Open' in daily.columns:
            v = daily['Open'].iloc[-1]
            if not (v is None or (isinstance(v, float) and math.isnan(v))):
                today_open = float(v)

        # If missing, fetch intraday and pick first minute whose timestamp date == today
        if today_open is None:
            try:
                intraday = yf.download(tickers=ticker, period='2d', interval='1m',
                                       progress=False, threads=False, auto_adjust=False)
                # Flatten MultiIndex columns if present
                intraday = flatten_columns(intraday)
                if intraday is not None and not intraday.empty and 'Close' in intraday.columns:
                    intraday = intraday.dropna(subset=['Close'])
                    if not intraday.empty:
                        # index is DatetimeIndex; find first row whose date equals today's date (localize to UTC)
                        today = datetime.now(timezone.utc).date()
                        # intraday.index may be tz-aware or naive; compare dates in UTC
                        for idx, row in intraday.iterrows():
                            row_date = idx.tz_convert(timezone.utc).date() if getattr(idx, 'tzinfo', None) else idx.date()
                            if row_date == today:
                                # prefer Open value if present and valid
                                if 'Open' in intraday.columns:
                                    v = row['Open']
                                    if not (v is None or (isinstance(v, float) and math.isnan(v))):
                                        today_open = float(v)
                                        break
                                # else fallback to Close
                                today_open = float(row['Close'])
                                break
                        if today_open is not None:
                            print(f"[YF-INTRADAY] filled today_open from intraday for {ticker}: {today_open}")
            except Exception as e_intr:
                print(f"⚠️ get_index_prev_open_via_yf: intraday fetch failed for {ticker}: {e_intr}")

        print(f"[YF] ticker={ticker} prev_close={prev_close} today_open={today_open}")
        return {'prev_close': prev_close, 'today_open': today_open, 'daily': daily}
    except Exception as e:
        print(f"⚠️ get_index_prev_open_via_yf: yf daily fetch failed for {ticker}: {e}")
        return {'prev_close': None, 'today_open': None, 'daily': None}



def print_regime_state():
    st = load_regime_state()
    try:
        print("[REGIME STATE] full content:")
        print(json.dumps(st, indent=2, default=str))
    except Exception:
        print("[REGIME STATE] (unprintable)", repr(st))
    idx = st.get(PRIMARY_INDEX, {})
    prices = idx.get('prices', [])
    seeded_date = idx.get('seeded_date')
    regime_history = idx.get('regime_history', [])
    print(f"[REGIME STATE SUMMARY] PRIMARY_INDEX={PRIMARY_INDEX} seeded_date={seeded_date} samples={len(prices)} recent_prices={prices[-5:] if prices else []} regime_history_len={len(regime_history)}")


def ensure_index_seeded_from_yf(state, index_key=PRIMARY_INDEX, force=False):
    """
    Seed prev_close and today_open into state[index_key]['prices'] if not seeded for today (or force=True).
    Uses the index ticker from INDEX_CONFIG. Returns updated state.
    """
    today_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    s = state.setdefault(index_key, {})
    seeded_today = s.get('seeded_date') == today_str

    # if already seeded for today and not forcing, return
    if seeded_today and not force:
        return state

    ticker = INDEX_CONFIG.get(index_key, {}).get('ticker', '^DJI')
    yf_res = get_index_prev_open_via_yf(ticker=ticker, lookback_days=7)
    prev_close = yf_res.get('prev_close')
    today_open = yf_res.get('today_open')

    now_iso = datetime.now(timezone.utc).isoformat()
    # append prev_close and today_open only if we have them (and mark them as seeded)
    if prev_close is not None:
        s.setdefault('prices', [])
        s['prices'].append((float(prev_close), now_iso + "_seed_prev"))
    if today_open is not None:
        s.setdefault('prices', [])
        s['prices'].append((float(today_open), now_iso + "_seed_open"))

    s['seeded_date'] = today_str
    s['prices'] = s.get('prices', [])[-10:]
    state[index_key] = s

    print(f"[SEED] index={index_key} ticker={ticker} prev_close={prev_close} today_open={today_open} seeded_date={s['seeded_date']}")
    return state
# -----------------------------------------------------------------------------
def compute_breadth(ind_df, pivot=None, prefer_cols=None, regime_hint=None):
    """
    Robust breadth chooser that respects your preference hierarchy:
      - If prefer_cols is provided, try them in order (case-insensitive).
      - Else, if regime_hint == 'BUYUP' prefer Total_Score_BUYUP first.
             if regime_hint == 'ML' prefer Total_Score_ML first.
      - Else prefer Total_Score_ML -> Total_Score_BUYUP -> Total_Score.
    Fallback:
      - If no valid indicator column, use price advance/decline from pivot.
      - If no pivot or not enough rows, return 0.0 with diagnostics.
    Returns:
      (bread_frac: float [0..1], method: str, details: dict)
    """
    # normalize column priority
    if prefer_cols is None:
        if regime_hint is not None and isinstance(regime_hint, str):
            hint = regime_hint.strip().upper()
        else:
            hint = None

        if hint == 'BUYUP':
            prefer_cols = ['Total_Score_BUYUP', 'Total_Score_ML', 'Total_Score']
        elif hint == 'ML':
            prefer_cols = ['Total_Score_ML', 'Total_Score_BUYUP', 'Total_Score']
        else:
            prefer_cols = ['Total_Score_ML', 'Total_Score_BUYUP', 'Total_Score']

    # defensive: return details even on failure
    details = {'tried_cols': [], 'used_col': None, 'method': None}

    # try indicator-based breadth (case-insensitive matching)
    if ind_df is not None and len(ind_df) > 0:
        # map lower->actual column names for case-insensitive matching
        col_map = {c.lower(): c for c in ind_df.columns}
        for candidate in prefer_cols:
            if candidate is None:
                continue
            candidate_lower = candidate.lower()
            details['tried_cols'].append(candidate)
            if candidate_lower in col_map:
                actual_col = col_map[candidate_lower]
                non_null = ind_df[actual_col].notnull().sum()
                if non_null > 0 and len(ind_df) > 0:
                    thresh = ind_df[actual_col].quantile(0.5)
                    cnt = int((ind_df[actual_col] >= thresh).sum())
                    frac = float(cnt) / float(max(1, len(ind_df)))
                    details.update({'used_col': actual_col, 'col_non_null': int(non_null),
                                    'median': float(thresh), 'count_ge': cnt, 'universe': len(ind_df)})
                    details['method'] = 'indicator'
                    return frac, 'indicator', details
                else:
                    details.setdefault('col_non_null_info', {})[actual_col] = int(non_null)

    # fallback to price adv/decline breadth if available
    if pivot is not None and pivot.shape[0] >= 2 and pivot.shape[1] > 0:
        today = pivot.index[-1]
        prev = pivot.index[-2]
        adv = int((pivot.loc[today] > pivot.loc[prev]).sum())
        frac = float(adv) / float(pivot.shape[1])
        details.update({'method': 'price_adv_decline', 'today': str(today), 'prev': str(prev),
                        'adv': adv, 'universe': pivot.shape[1]})
        return frac, 'price_adv_decline', details

    # final fallback -> empty/no-data
    details.update({'method': 'none', 'note': 'no valid indicator column and pivot missing/too-small'})
    return 0.0, 'none', details


def get_market_regime(ind_df, index_key=PRIMARY_INDEX, api=None,
                      gap_thresh=None, curr_thresh=None, breadth_col=None, 
                      breadth_thresh_bull=None, sigma_thresh=None):
    """
    Intraday-Responsive Regime Detection with Live Price Injection.
    
    Uses EMA crossover (9/21) and RSI for regime determination.
    Includes flash crash protection for US markets (0.4% threshold).
    
    Returns:
        regime: 'STRONG_BULL', 'WEAK_BULL', 'NEUTRAL', or 'BEAR'
        diagnostics: dict with scoring details
        state: updated regime state
    """
    state = load_regime_state()
    idx_conf = INDEX_CONFIG.get(index_key, {'ticker': index_key})
    ticker = idx_conf.get('ticker', index_key)
    
    # 1. Fetch History (Base Data) - 60 days for EMA calculation
    try:
        idx_hist = yf.download(ticker, period='60d', interval='1d', progress=False)
        if idx_hist is None or idx_hist.empty:
            print(f"⚠️ Could not fetch index history for {ticker}")
            return "NEUTRAL", {'reason': 'no_history'}, state
            
        # Handle MultiIndex columns from newer yfinance
        if isinstance(idx_hist.columns, pd.MultiIndex):
            idx_hist.columns = idx_hist.columns.get_level_values(0)
            
        close_series = idx_hist['Close'].copy()
        
    except Exception as e:
        print(f"⚠️ Regime History Fetch Failed: {e}")
        return "NEUTRAL", {'reason': f'fetch_error: {e}'}, state

    # 2. LIVE INJECTION: Get Real-Time Index Price
    current_price = None
    try:
        # Try Alpaca API first using DIA ETF (tracks Dow Jones, tradeable symbol)
        # Note: Alpaca cannot fetch indices like ^DJI, only tradeable ETFs
        api_inst = api if api is not None else globals().get('api', None)
        if api_inst:
            try:
                # Use DIA ETF as proxy for Dow Jones - then scale to approximate ^DJI value
                # DIA trades at ~1/100th of the Dow Jones index value
                trade = api_inst.get_latest_trade('DJI')
                if trade and hasattr(trade, 'price'):
                    dia_price = float(trade.price)
                    # DIA ETF = ~1/100th of Dow Jones, so multiply by 100 for approximate index value
                    current_price = dia_price * 100.0
                    print(f"📡 Live DJI ETF: ${dia_price:.2f} → Approx ^DJI: ${current_price:.0f}")
            except Exception as e:
                print(f"⚠️ Alpaca DJI fetch failed: {e}")
        
        # Fallback: Download intraday from yfinance (try 5m first, then 1m)
        if not current_price:
            for interval in ['5m', '1m']:
                try:
                    live_data = yf.download(ticker, period='1d', interval=interval, progress=False)
                    if not live_data.empty:
                        if isinstance(live_data.columns, pd.MultiIndex):
                            live_data.columns = live_data.columns.get_level_values(0)
                        current_price = float(live_data['Close'].ffill().iloc[-1])
                        print(f"📊 yfinance {ticker} ({interval}): ${current_price:.2f}")
                        break
                except Exception:
                    continue

    except Exception as e:
        print(f"⚠️ Live Index Price Fetch Failed: {e}")


    # 3. Inject Live Price into History
    if current_price and current_price > 0:
        last_date = pd.to_datetime(close_series.index[-1]).date()
        today_date = datetime.now().date()
        
        if last_date == today_date:
            # Update today's candle with latest live price
            close_series.iloc[-1] = current_price
        else:
            # Append new candle for today
            new_index = pd.to_datetime(today_date)
            close_series[new_index] = current_price
            
        print(f"💉 Live Injection: {ticker} = ${current_price:.2f}")
    else:
        current_price = float(close_series.iloc[-1])
        print(f"⚠️ Using last historical price: ${current_price:.2f}")

    # 4. Calculate Indicators (On injected data)
    # EMA 9 / EMA 21 (Short-Term Swing Settings)
    ema_9 = float(close_series.ewm(span=9, adjust=False).mean().iloc[-1])
    ema_21 = float(close_series.ewm(span=21, adjust=False).mean().iloc[-1])
    
    # RSI 14
    delta = close_series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = float(gain.iloc[-1]) / float(loss.iloc[-1]) if float(loss.iloc[-1]) != 0 else 0
    rsi = 100 - (100 / (1 + rs)) if rs > 0 else 50
    
    # 5. Score the Regime
    score = 0
    
    # Trend (40 pts)
    if current_price > ema_9: 
        score += 20    # Price above fast EMA (Strong)
    if ema_9 > ema_21: 
        score += 20    # Fast EMA above Slow EMA (Uptrend)
    
    # Momentum (30 pts)
    if rsi > 50: 
        score += 15
    if rsi > 60: 
        score += 15
    
    # 6. INTRADAY CRASH PROTECTION (Flash Crash Circuit Breaker)
    prev_close = float(close_series.iloc[-2]) if len(close_series) >= 2 else current_price
    intraday_drop = (current_price - prev_close) / prev_close if prev_close > 0 else 0
    
    crash_threshold = globals().get('INTRADAY_CRASH_THRESHOLD', -0.004)
    if intraday_drop < crash_threshold:
        print(f"📉 Intraday Crash Detected ({intraday_drop:.2%}) → FORCING BEAR")
        return "BEAR", {
            'score': 0, 
            'drop': round(intraday_drop, 4), 
            'reason': 'crash_detected',
            'index_price': round(current_price, 2)
        }, state

    # 7. Final Mapping
    if score >= 65:
        regime = "STRONG_BULL"
    elif score >= 50:
        regime = "WEAK_BULL"  
    elif score >= 35:
        regime = "NEUTRAL"
    else:
        regime = "BEAR"
    
    # Diagnostics
    diagnostics = {
        'score': score,
        'index_price': round(current_price, 2),
        'ema_9': round(ema_9, 2),
        'ema_21': round(ema_21, 2),
        'rsi': round(rsi, 2),
        'intraday_drop': round(intraday_drop, 4),
        'prev_close': round(prev_close, 2)
    }
    
    print(f"🛡️ Regime: {regime} (Score: {score}) | {ticker}: ${current_price:.0f} | EMA9: {ema_9:.0f} | RSI: {rsi:.0f}")
    
    # Store intraday_drop globally for PAUSE tier override access
    globals()['_last_intraday_drop'] = diagnostics.get('intraday_drop', 0.0)
    
    return regime, diagnostics, state


def apply_regime_smoothing(state, index_key, new_regime, persistence=PERSISTENCE_READINGS):
    """
    Update state[index_key]['regime_history'] with the new_regime reading and compute
    a smoothed regime. Returns (smoothed_regime, state).

    Behavior:
      - Append the new reading into 'regime_history' (timestamped).
      - Keep only the last `persistence` entries.
      - If the last `persistence` entries are identical -> set smoothed_regime = that value.
      - Otherwise keep existing smoothed_regime if present, else set to most-common in history.
      - Persist the updated state to REGIME_STATE_FILE.
    """
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        s = state.setdefault(index_key, {})
        hist = s.setdefault('regime_history', [])

        # append
        hist.append({'regime': str(new_regime), 'ts': now_iso})
        # keep only last persistence entries
        hist = hist[-max(1, int(persistence)):]
        s['regime_history'] = hist

        # decide smoothed regime
        smoothed = s.get('smoothed_regime', None)

        if len(hist) >= persistence and all(h.get('regime') == new_regime for h in hist):
            # stable run detected — flip to new_regime
            smoothed = str(new_regime)
        else:
            # if no previous smoothed regime, pick most-common in small history
            if not smoothed:
                counts = {}
                for h in hist:
                    counts[h['regime']] = counts.get(h['regime'], 0) + 1
                if counts:
                    smoothed = max(counts.items(), key=lambda x: x[1])[0]
                else:
                    smoothed = str(new_regime)

        s['smoothed_regime'] = smoothed
        state[index_key] = s

        # persist state so restarts keep history
        try:
            save_regime_state(state)
        except Exception:
            # non-fatal; state still returned in-memory
            pass

        return smoothed, state
    except Exception as e:
        print(f"⚠️ apply_regime_smoothing failed: {e}")
        # fallback: return new_regime and unchanged state
        try:
            return str(new_regime), state
        except:
            return 'NEUTRAL', state



# -------------------- Drawdown tier helper --------------------
def apply_drawdown_tiers(equity, peak,
                         draw_caution=DRAW_CAUTION, draw_defensive=DRAW_DEFENSIVE, draw_pause=DRAW_PAUSE):
    """
    Returns: (tier_str, multipliers_dict)
    multipliers_dict includes:
      'risk_pct_mult', 'max_per_trade_mult', 'min_buy_amount_mult', 'cash_buffer'
    """
    draw = (peak - equity) / peak if peak and peak > 0 else 0.0
    if draw >= draw_pause:
        return 'PAUSE', {'risk_pct_mult': 0.0, 'max_per_trade_mult': 0.0, 'min_buy_amount_mult': 1.5, 'cash_buffer': 0.95}
    elif draw >= draw_defensive:
        return 'DEFENSIVE', {'risk_pct_mult': 0.2, 'max_per_trade_mult': 0.2, 'min_buy_amount_mult': 1.5, 'cash_buffer': 0.80}
    elif draw >= draw_caution:
        return 'CAUTION', {'risk_pct_mult': 0.5, 'max_per_trade_mult': 0.5, 'min_buy_amount_mult': 1.2, 'cash_buffer': 0.5}
    else:
        return 'NORMAL', {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0.0}

# -------------------- ATR stop helpers --------------------
def compute_initial_stop(price, atr, stop_atr_mult=STOP_ATR_MULT , min_stop_pct=MIN_STOP_PCT, max_stop_pct=MAX_STOP_PCT):
    """
    Returns stop_price (USD) --- stop is price - stop_amount (so stop_price < price)
    """
    try:
        stop_amount = stop_atr_mult * atr
        # clamp in % of price space
        min_amt = min_stop_pct * price
        max_amt = max_stop_pct * price
        stop_amount = max(min_amt, min(stop_amount, max_amt))
        stop_price = price - stop_amount
        return round(stop_price, 4)
    except Exception:
        return round(price * (1 - 0.03), 4)  # fallback 3%

def compute_trailing_level(price, atr, trailing_atr_mult=TRAILING_ATR_MULT):
    try:
        trail_price = price - trailing_atr_mult * atr
        return round(trail_price, 4)
    except Exception:
        return round(price * (1 - 0.03), 4)

# --- Drawdown guard helpers ---
PEAK_FILE = "equity_peak.txt"
DRAW_THRESHOLD = 0.12   # 12% drawdown triggers defensive mode

def read_equity_peak():
    if os.path.exists(PEAK_FILE):
        try:
            with open(PEAK_FILE, "r") as f:
                return float(f.read().strip() or 0.0)
        except:
            return 0.0
    return 0.0

def update_equity_peak(current_equity):
    peak = read_equity_peak()
    if current_equity > peak:
        with open(PEAK_FILE, "w") as f:
            f.write(str(round(current_equity, 2)))
        return current_equity
    return peak

def reset_equity_peak_if_fresh(current_cash, port_df=None):
    """
    Reset the equity peak to current cash when:
    1. Portfolio is empty (no positions)
    2. Current cash is significantly lower than recorded peak (would trigger PAUSE)
    
    This handles the case where the bot restarts fresh with just cash
    but has an old peak from previous trading sessions.
    """
    if port_df is not None and not port_df.empty:
        # Portfolio has positions, don't reset
        return
    
    peak = read_equity_peak()
    if peak <= 0:
        # No peak recorded, set it to current cash
        with open(PEAK_FILE, "w") as f:
            f.write(str(round(current_cash, 2)))
        print(f"📊 Initialized equity peak to ${current_cash:.2f}")
        return
    
    # Calculate what the drawdown would be
    draw = (peak - current_cash) / peak if peak > 0 else 0.0
    
    # If drawdown >= 20% (PAUSE tier) and portfolio is empty, reset peak
    if draw >= 0.20:
        print(f"📊 Resetting equity peak from ${peak:.2f} to ${current_cash:.2f} (empty portfolio)")
        with open(PEAK_FILE, "w") as f:
            f.write(str(round(current_cash, 2)))

def check_drawdown_mode(current_equity):
    peak = read_equity_peak() or current_equity
    draw = (peak - current_equity) / peak if peak > 0 else 0.0
    return draw >= DRAW_THRESHOLD
# ----------------- MVO daily-run helper (paste BEFORE the hourly loop) -----------------
import subprocess, os, pandas as pd, traceback

# Use absolute paths relative to THIS script's directory
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MVO_SCRIPT = os.path.join(_SCRIPT_DIR, "mvo_allocator.py")
MVO_OUTPUT = os.path.join(_SCRIPT_DIR, "mvo_weights.csv")
MVO_LAST_RUN = os.path.join(_SCRIPT_DIR, "mvo_last_run.txt")


def run_mvo_if_needed(verbose=True):
    today = date.today().isoformat()
    last = None
    if os.path.exists(MVO_LAST_RUN):
        try:
            last = open(MVO_LAST_RUN, "r").read().strip()
        except:
            last = None

    if last == today:
        if verbose: print(f"🔁 MVO already run today ({today}), loading weights...")
    else:
        if verbose: print(f"⚙️ Running daily MVO allocator ({MVO_SCRIPT}) for {today} ...")
        try:
            # prefer importing if you put mvo_allocator as a module, else call subprocess
            # run mvo and let errors print to console so failures are visible (do not mute stdout/stderr)
            subprocess.run([sys.executable, MVO_SCRIPT], check=True)
            open(MVO_LAST_RUN, "w").write(today)
            if verbose: print("✅ MVO completed and saved.")
        except Exception as e:
            print("❌ MVO run failed:", e)
            traceback.print_exc()
            # touch last-run only if you explicitly want; here we don't so it retries next run

    # load mvo_weights.csv into dict map
    mvo_map = {}
    try:
        if os.path.exists(MVO_OUTPUT):
            mvo_df = pd.read_csv(MVO_OUTPUT)
            # choose column to use: use 'MVO_Weight_ScaledVol' if present, else 'MVO_Weight'
            if 'MVO_Weight_ScaledVol' in mvo_df.columns:
                col = 'MVO_Weight_ScaledVol'
            elif 'MVO_Weight' in mvo_df.columns:
                col = 'MVO_Weight'
            else:
                # fallback to RP_Weight or uniform
                col = 'RP_Weight' if 'RP_Weight' in mvo_df.columns else None

            if col:
                mvo_map = dict(zip(mvo_df['Symbol'].astype(str), mvo_df[col].astype(float)))
            else:
                # fallback uniform
                syms = mvo_df['Symbol'].astype(str).tolist()
                mvo_map = {s: 1.0/len(syms) for s in syms}
            if verbose: print(f"📥 Loaded {len(mvo_map)} MVO weights from {MVO_OUTPUT}")
        else:
            if verbose: print(f"⚠️ {MVO_OUTPUT} not found; continuing without MVO.")
    except Exception as e:
        print("❌ Error loading mvo_weights.csv:", e)
        traceback.print_exc()
    return mvo_map

# run it once here and keep the map for the loop
mvo_map = run_mvo_if_needed()

# Call the function once before the loop starts
check_weekly_progress()
# 🧠 Run pattern miner before loop
mine_weekly_patterns()
pattern_miner_run = False
# load + seed index values from yfinance if needed
state = load_regime_state()
state = ensure_index_seeded_from_yf(state, PRIMARY_INDEX)
save_regime_state(state)
# optional: print to confirm
print_regime_state()

# ==============================================================================
# === CONTINUOUS SCORING HELPERS ===
# ==============================================================================

def calc_rsi_score(rsi_val):
    """
    Continuous RSI Score (0.0 - 1.0).
    Maps RSI 40->0.0, 50->0.33, 60->0.66, 70+->1.0.
    Linear interpolation.
    """
    try:
        val = float(rsi_val)
        if pd.isna(val): return 0.5
        # Slope: (1.0 - 0.0) / (70 - 40) = 1/30
        score = (val - 40.0) / 30.0
        return max(0.0, min(1.0, score))
    except:
        return 0.5

def calc_sma_trend_score(price, sma, atr=None):
    """
    Continuous SMA Trend Score.
    Uses ATR to normalize distance. (Price - SMA) / (2*ATR).
    If > 2*ATR above SMA, score -> 1.0.
    If < SMA, score -> <0.5.
    """
    try:
        p = float(price)
        s = float(sma)
        if pd.isna(p) or pd.isna(s) or s == 0: return 0.5
        
        diff = p - s
        
        # If ATR provided, use it to normalize (more robust)
        if atr and float(atr) > 0:
            norm_diff = diff / (2.0 * float(atr))
        else:
            # Fallback: use percentage (e.g. 5% move = max)
            norm_diff = (diff / s) / 0.05
            
        # Map: 0 diff -> 0.5
        # +1.0 norm_diff -> 1.0
        # -1.0 norm_diff -> 0.0
        score = 0.5 + (0.5 * norm_diff)
        return max(0.0, min(1.0, score))
    except:
        return 0.5

def scale_positive(x, cap):
    """
    Scale positive moves into [0,1] with a cap.
    """
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x <= 0:
        return 0.0
    return min(1.0, x / cap)

def calc_volume_score(current_vol, avg_vol, time_elapsed_fraction=1.0):
    """
    Projected Volume Score.
    projected = current / time_fraction
    ratio = projected / avg
    Score: 1.0 if ratio > 1.5, 0.5 if ratio=1.0
    """
    try:
        cur = float(current_vol)
        avg = float(avg_vol)
        if avg <= 0: return 0.5
        
        # Avoid divide by zero for time
        tf = max(0.05, float(time_elapsed_fraction))
        
        proj = cur / tf
        ratio = proj / avg
        
        # Sigmoid-ish map: 1.0 -> 0.5, 1.5 -> 0.8, 2.0 -> 1.0
        # Simple linear for now: (ratio - 0.5) scaled
        # If ratio < 0.5 -> 0.0
        # If ratio > 2.0 -> 1.0
        score = (ratio - 0.5) / 1.5
        return max(0.0, min(1.0, score))
    except:
        return 0.5

def calc_intraday_score(last, open_p, high, low):
    """
    Intraday Strength: Where is Close relative to High/Low?
    """
    try:
        l = float(last)
        o = float(open_p)
        h = float(high)
        lo = float(low)
        range_v = h - lo
        
        if range_v <= 0: return 0.5
        
        # Position in range (0..1)
        pos = (l - lo) / range_v
        return max(0.0, min(1.0, pos))
    except:
        return 0.5

def _continuous_score_row(row, weights_map):
    """
    Compute weighted average of continuous scores.
    Expects 'row' to have keys like 'score_RSI', 'score_Trend', etc.
    weights_map maps these keys to weights.
    """
    total_w = 0.0
    total_s = 0.0
    
    for k, w in weights_map.items():
        val = float(row.get(k, 0.5)) # Default neutral 0.5
        wd = float(w)
        total_s += val * wd
        total_w += wd
        
    return total_s / total_w if total_w > 0 else 0.0

# =========================================================
# === NEW HELPER: EWMC Correlation & Safe Execution ===
# =========================================================
def compute_ewmc_matrix(price_csv=OHLCV_CSV, halflife=None):
    """
    Compute Exponentially Weighted Moving Correlation (EWMC) matrix.
    
    Args:
        price_csv: Path to OHLCV CSV file
        halflife: Decay halflife in days (lower = more reactive to recent data)
                  Defaults to EWMA_HALFLIFE_DAYS constant
    
    Returns:
        DataFrame: index=Symbol, columns=Symbol, values=Correlation
    """
    try:
        # Use global constant if not specified
        if halflife is None:
            halflife = globals().get('EWMA_HALFLIFE_DAYS', 20)
            
        if not os.path.exists(price_csv):
            print(f"⚠️ EWMC: Price file {price_csv} not found")
            return pd.DataFrame()
            
        df = pd.read_csv(price_csv, parse_dates=['Date'])
        pivot = df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
        
        # Calculate daily returns first (more statistically sound than correlating prices)
        returns = pivot.pct_change().dropna()
        
        if returns.shape[0] < 20:
            print(f"⚠️ Insufficient data for EWMC: {returns.shape[0]} rows < 20 required")
            return pd.DataFrame()
        
        # Compute EWMC using halflife (min_periods ensures statistical significance)
        ewm_corr = returns.ewm(halflife=halflife, min_periods=20).corr()
        
        # The result is a MultiIndex (Date, Symbol) x Symbol
        # We want the LAST slice (most recent date)
        latest_date = ewm_corr.index.get_level_values(0).max()
        latest_matrix = ewm_corr.loc[latest_date]
        
        # Clean up NaN/Inf values
        latest_matrix = latest_matrix.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        return latest_matrix
        
    except Exception as e:
        print(f"⚠️ EWMC Calc Failed: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def apply_ewmc_boosts(candidates, port_df, price_csv=OHLCV_CSV, boost_pct=None):
    """
    Apply EWMC boosts using Momentum-Hedge Hybrid strategy:
    - Winners (PnL > 0) → Boost top 5 POSITIVELY correlated candidates
    - Losers (PnL < 0) → Boost top 5 NEGATIVELY correlated candidates (hedge)
    
    Saves daily correlation matrix to DAILY_CORR_FILE.
    Prints correlation relationships to terminal for visibility.
    """
    try:
        # Use global constants with fallbacks
        if boost_pct is None:
            boost_pct = globals().get('CORR_BOOST_PCT', 0.15)
        top_n = globals().get('CORR_TOP_N_TARGETS', 10)
        base_score_min = globals().get('CORR_BASE_SCORE_MIN', 50.0)
        boost_cap = globals().get('CORR_BOOST_CAP', 0.40)
        daily_corr_file = globals().get('DAILY_CORR_FILE', 'daily_correlations.csv')
        
        # Compute correlation matrix
        corr_matrix = compute_ewmc_matrix(price_csv)
        if corr_matrix.empty: 
            print("⚠️ No correlation matrix available for boosting")
            return candidates
            
        # Save daily snapshot
        try:
            corr_matrix.to_csv(daily_corr_file)
            print(f"📸 Saved EWMA correlation matrix to {daily_corr_file}")
        except Exception as e:
            print(f"⚠️ Could not save correlation CSV: {e}")
        
        # Initialize columns
        if 'Corr_Boost' not in candidates.columns:
            candidates['Corr_Boost'] = 0.0
        if 'Corr_Reason' not in candidates.columns:
            candidates['Corr_Reason'] = ""
            
        if port_df is None or port_df.empty:
            print("ℹ️ Portfolio empty - skipping correlation boosts")
            return candidates
            
        print(f"\n🔗 Checking Correlations ({len(port_df)} holdings)...")
        
        boost_map = {}  # Symbol -> (boost_amount, reasons_list)
        
        for _, pos in port_df.iterrows():
            sym = str(pos.get('Symbol', '')).strip()
            if not sym:
                continue
            
            try:
                bp = float(pos.get('Buy_Price', 0))
                if bp <= 0:
                    continue
                    
                # Get current price
                curr = None
                try:
                    trade = api.get_latest_trade(sym)
                    curr = float(trade.price)
                except Exception:
                    # Fallback to buy price (neutral PnL)
                    curr = bp
                
                if curr is None or curr <= 0:
                    continue
                    
                pnl_pct = (curr - bp) / bp
                
            except Exception:
                continue
                
            if sym not in corr_matrix.index:
                print(f"   ⏭️ {sym} not in correlation matrix")
                continue
                
            # Get correlations for this holding (drop self-correlation)
            stock_corrs = corr_matrix[sym].drop(index=sym, errors='ignore')
            
            if pnl_pct > 0:
                # WINNER: Boost top N MOST positively correlated (Momentum/Sympathy)
                top_targets = stock_corrs.sort_values(ascending=False).head(top_n)
                reason_tag = f"Corr({sym} +{pnl_pct:.1%})"
                print(f"   📈 {sym} WINNER (+{pnl_pct:.1%}) - checking top {top_n} correlated...")
                
                for target, corr_val in top_targets.items():
                    if corr_val < 0.2:  # Skip weak correlations
                        continue
                    if target in port_df['Symbol'].values:  # Skip own holdings
                        continue
                        
                    # Check base score threshold
                    target_rows = candidates[candidates['Symbol'] == target]
                    if target_rows.empty:
                        continue
                    # Use Total_Score_ML if available, else Total_Score
                    if 'Total_Score_ML' in target_rows.columns:
                        base_score = float(target_rows['Total_Score_ML'].iloc[0])
                    else:
                        base_score = float(target_rows['Total_Score'].iloc[0])
                    # Adjust threshold based on score scale (0-1 vs 0-100)
                    # If score > 10, assume 0-100 scale, else 0-1 scale
                    effective_min = base_score_min if base_score > 10 else base_score_min / 100.0
                    if base_score < effective_min:
                        continue
                        
                    # Terminal visibility
                    print(f"   ⚡ Boost {target} (Corr {corr_val:.2f}) → {reason_tag}")
                    
                    # Accumulate boost
                    if target not in boost_map:
                        boost_map[target] = (0.0, [])
                    old_boost, reasons = boost_map[target]
                    boost_map[target] = (old_boost + boost_pct, reasons + [reason_tag])
                    
            elif pnl_pct < 0:
                # LOSER: Boost top N MOST negatively correlated (Hedge)
                top_targets = stock_corrs.sort_values(ascending=True).head(top_n)
                reason_tag = f"Hedge({sym} {pnl_pct:.1%})"
                print(f"   📉 {sym} LOSER ({pnl_pct:.1%}) - checking top {top_n} anti-correlated... [min corr: {top_targets.min():.2f}]")
                
                for target, corr_val in top_targets.items():
                    if corr_val > -0.2:  # Skip weak anti-correlations
                        continue
                    if target in port_df['Symbol'].values:
                        continue
                        
                    target_rows = candidates[candidates['Symbol'] == target]
                    if target_rows.empty:
                        continue
                    # Use Total_Score_ML if available, else Total_Score
                    if 'Total_Score_ML' in target_rows.columns:
                        base_score = float(target_rows['Total_Score_ML'].iloc[0])
                    else:
                        base_score = float(target_rows['Total_Score'].iloc[0])
                    # Adjust threshold based on score scale (0-1 vs 0-100)
                    effective_min = base_score_min if base_score > 10 else base_score_min / 100.0
                    if base_score < effective_min:
                        continue
                        
                    print(f"   🛡️ Hedge {target} (Corr {corr_val:.2f}) → {reason_tag}")
                    
                    if target not in boost_map:
                        boost_map[target] = (0.0, [])
                    old_boost, reasons = boost_map[target]
                    boost_map[target] = (old_boost + boost_pct, reasons + [reason_tag])
        
        # Apply boosts with cap
        boosted_count = 0
        for sym, (boost_amt, reasons) in boost_map.items():
            if sym in candidates['Symbol'].values:
                # Cap the boost
                capped_boost = min(boost_amt, boost_cap)
                
                idx = candidates[candidates['Symbol'] == sym].index
                old_score = float(candidates.loc[idx, 'Total_Score'].iloc[0])
                new_score = old_score * (1.0 + capped_boost)
                
                candidates.loc[idx, 'Total_Score'] = new_score
                candidates.loc[idx, 'Corr_Boost'] = capped_boost
                candidates.loc[idx, 'Corr_Reason'] = ' | '.join(reasons)
                
                boosted_count += 1
                
        if boosted_count > 0:
            print(f"   📈 {boosted_count} candidates received correlation boosts")
        else:
            print("   ℹ️ No correlation boosts applied this cycle")
                
        return candidates
        
    except Exception as e:
        print(f"⚠️ EWMC Boost Error: {e}")
        import traceback
        traceback.print_exc()
        return candidates

def safe_sell(symbol, qty, order_type='market', time_in_force='day'):
    """
    Strictly checks position ownership before selling to prevent shorts.
    Returns the order object if successful, None if blocked or failed.
    """
    try:
        # Pre-flight Check - verify position exists in Alpaca
        try:
            pos = api.get_open_position(symbol)
            qty_owned = float(pos.qty)
            if qty_owned < float(qty):
                # Auto-correct qty
                print(f"⚠️ SafeSell Adjustment: Req {qty} > Owned {qty_owned}. Adjusting...")
                qty = qty_owned
                
            if qty <= 0:
                print(f"🚫 SafeSell Blocked: Qty {qty} <= 0")
                return None
        except Exception as e:
            # Check if this is actually a 404 "position not found" error
            error_str = str(e).lower()
            if '404' in error_str or 'not found' in error_str or 'no position' in error_str:
                print(f"🚫 SafeSell Blocked: Position for {symbol} not found in Alpaca.")
            else:
                # This is a different API error - log it properly
                print(f"⚠️ SafeSell API Error for {symbol}: {e}")
            return None
            
        # Execute
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        
        if order_type == 'market':
            req = MarketOrderRequest(
                symbol=symbol,
                qty=float(qty),
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
            order = api.submit_order(order_data=req)
            print(f"✅ SafeSell Order Submitted: {symbol} qty={qty}")
            return order
        return None
        
    except Exception as e:
        print(f"❌ SafeSell Exception for {symbol}: {e}")
        return None

## section 4.2
# ==============================================================================
# 🧠 DUAL-REGIME ML OPTIMIZATION (WEEKLY MONDAY CHECK)
# ==============================================================================
try:
    import ml_weight_optimizer_22
    # Check if today is Monday (0)
    if datetime.now().weekday() == 0:
        print("\n📅 It is Monday! Running Weekly ML Optimization...")
        
        # 1. Load Current Weights
        if os.path.exists(WEIGHTS_FILE_ML):
            with open(WEIGHTS_FILE_ML, 'r') as f: w_ml_current = json.load(f)
        else:
            w_ml_current = default_weights.copy()
            
        if os.path.exists(WEIGHTS_FILE_BUYUP):
            with open(WEIGHTS_FILE_BUYUP, 'r') as f: w_buyup_current = json.load(f)
        else:
            w_buyup_current = default_weights.copy()

        # 2. Run Optimization
        w_ml_new, w_buyup_new = ml_weight_optimizer_22.optimize_strategy_weights(w_ml_current, w_buyup_current)
        
        # 3. Apply to Runtime Variables
        weights_ml = w_ml_new
        weights_buyup = w_buyup_new
        weights = weights_ml.copy() # Sync fallback
        
        print("✅ [ML] Weights optimized and reloaded into memory.")
    else:
        print(f"ℹ️ Today is {datetime.now().strftime('%A')}, skipping ML optimization (Mondays only).")

except ImportError:
    print("⚠️ ml_weight_optimizer_22.py not found. Skipping ML step.")
except Exception as e:
    print(f"❌ ML Optimization Failed: {e}")

# ==============================================================================
# START MAIN LOOP
# ==============================================================================
while True:
    try:
        # ==================== ADD THIS ====================
        # Reload indicators at start of each loop iteration
        print("\n🔄 Refreshing indicator data...")
        if os.path.exists(IND_CSV):
            ind_df = pd.read_csv(IND_CSV)
            ind_df = ind_df.drop_duplicates(subset=['Symbol'], keep='last')

            # Sort by Total_Score descending
            ind_df = ind_df.sort_values(by='Total_Score', ascending=False)
            print(f"✅ Loaded {len(ind_df)} indicators")
        else:
            print(f"⚠️ Indicator file {IND_CSV} not found! Using empty DataFrame")
            ind_df = pd.DataFrame(columns=['Symbol', 'Price', 'Total_Score'])

        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date']) if os.path.exists(PORTFOLIO) else pd.DataFrame(
            columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty']
        )
        
        # Reset equity peak if portfolio is empty and we'd trigger PAUSE tier
        # This prevents false PAUSE triggering when starting fresh with just cash
        # Use globals().get since 'avail' may not be set yet on first iteration
        reset_equity_peak_if_fresh(globals().get('avail', MAX_BUDGET), port_df)

        # Load mined patterns (once per loop)
        try:
            if os.path.exists("weekly_success_patterns.csv"):
                pattern_df = pd.read_csv("weekly_success_patterns.csv")

                # Ensure Combo column exists and convert safely from string to tuple
                if 'Combo' in pattern_df.columns:
                    def safe_parse_combo(x):
                        try:
                            if isinstance(x, str):
                                # eval string representation like "(1,0,1,...)"
                                parsed = eval(x)
                                # ensure tuple
                                return tuple(parsed) if isinstance(parsed, (list, tuple)) else tuple()
                            elif isinstance(x, (list, tuple)):
                                return tuple(x)
                            else:
                                return tuple()
                        except Exception:
                            return tuple()


                    pattern_df['Combo'] = pattern_df['Combo'].apply(safe_parse_combo)
                else:
                    pattern_df['Combo'] = [tuple()] * len(pattern_df)

                # Build a set of winning combos for quick membership testing
                winning_combos = set(pattern_df['Combo'].dropna().tolist())
            else:
                # File doesn't exist, create empty fallbacks
                print("ℹ️ weekly_success_patterns.csv not found, skipping pattern matching.")
                pattern_df = pd.DataFrame(columns=['Symbol', 'Combo'])
                winning_combos = set()

        except Exception as e:
            print(f"❗ Error loading pattern file: {e}")
            pattern_df = pd.DataFrame(columns=['Symbol', 'Combo'])
            winning_combos = set()

        # ✅ Recalculate used & available budget
        recalc_used_avail()
        
        # --- ROBUST BUDGET CHECK (LIVE) ---
        try:
            acct = api.get_account()
            mkt_value_live = float(acct.long_market_value)
            
            # Use stricter of the two: (MAX - used_calculated) OR (MAX - live_mkt_val)
            real_used = mkt_value_live
            avail = max(0.0, MAX_BUDGET - real_used)
            
            # Sync global 'used'
            used = real_used
        except Exception:
             pass

        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n🕒 {now} | Budget Left: ${avail:.2f}")
        # Before doing buys/sells each loop
        port_df = load_and_clean_portfolio()

        # --- INSERT: Market regime check (paste right after printing now / budget) ---
        # --- Reuse regime computed at top-of-loop (avoid double-calling get_market_regime) ---
        try:
            # load persisted state (safe)
            state = load_regime_state() or {}

            # If top-of-loop computed regime exists, reuse it
            if globals().get('REGIME') is not None and globals().get('REGIME_STATE') is not None:
                regime = globals()['REGIME']
                regime_info = globals().get('REGIME_INFO', {})
                state = globals().get('REGIME_STATE', state)
            else:
                # Fallback: compute once (rare). Keep parameters as before for safety.
                immediate_regime, regime_info, state = get_market_regime(
                    ind_df,
                    index_key=PRIMARY_INDEX,
                    gap_thresh=0.001,
                    curr_thresh=0.001,
                    breadth_col='Total_Score',
                    breadth_thresh_bull=0.33,
                    sigma_thresh=0.02
                )
                try:
                    # Smoothing disabled per user request
                    # smoothed_regime, state = apply_regime_smoothing(state, PRIMARY_INDEX, immediate_regime,
                    #                                                 persistence=PERSISTENCE_READINGS)
                    smoothed_regime = None
                except TypeError:
                    # smoothed_regime, state = apply_regime_smoothing(state, PRIMARY_INDEX, immediate_regime)
                    smoothed_regime = None
                regime = immediate_regime # smoothed_regime if smoothed_regime else immediate_regime

                # Save for reuse
                save_regime_state(state)
                globals()['REGIME'] = regime
                globals()['REGIME_INFO'] = regime_info
                globals()['REGIME_STATE'] = state

            # now regime and regime_info are available for gating decisions
        except Exception as e:
            print(f"⚠️ get_market_regime() failed (reuse/fallback): {e}")
            regime = 'NEUTRAL'
            regime_info = {}
            state = load_regime_state() or {}

        # ==============================================================================
        # === LIVE INDICATOR UPDATE & SCORING RECALC ===
        # ==============================================================================
        print(f"🔄 Recalculating scores for Regime: {regime}...")
        
        # Select Weight Set based on regime
        # Check for any bullish regime (STRONG_BULL, WEAK_BULL, or legacy BULL)
        is_bullish_regime = regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL')
        if is_bullish_regime:
            active_weights = globals().get('weights_buyup', default_weights)
            print(f"   -> Using BULLISH weights (BuyUp) for {regime}")
        else:
            active_weights = globals().get('weights_ml', default_weights)
            print(f"   -> Using DEFENSIVE/NEUTRAL weights (ML) for {regime}")
            
        # Map "Continuous Keys" to "Indicator Columns"
        # We need to compute the raw scores first
        # Iterate over universe (ind_df)
        try:
            # Estimate time fraction for volume projection
            now_dt = datetime.now()
            # Market hours 9:30 - 16:00 (approx 6.5 hours)
            # Simplified: just use max(0.1, hours_since_930 / 6.5)
            # This is a hacky estimation, can be improved relative to actual market open
            market_open = now_dt.replace(hour=9, minute=30, second=0, microsecond=0)
            elapsed = (now_dt - market_open).total_seconds() / 3600.0
            time_frac = max(0.1, min(1.0, elapsed / 6.5))
            
            for idx, r in ind_df.iterrows():
                sym = r['Symbol']
                # Get live price if available (from Alpaca or fallbacks)
                try:
                    # Try to get live trade
                    current_p = get_current_price(sym)
                    if current_p is None:
                         raise ValueError("Price not found")
                except:
                    current_p = float(r.get('Price', 0.0)) # Fallback to last CSV price
                
                # Update basic data
                ind_df.at[idx, 'Price'] = current_p
                
                # Fetch key metrics for scoring
                # Note: We are approximating "live" values by updating the last knowns
                # ideally we would re-run the full TA lib, but that requires full history.
                # approximation: use current price against stored SMAs/ATRs (which are slow moving)
                
                sma20 = float(r.get('SMA_20', current_p))
                sma50 = float(r.get('SMA_50', current_p))
                atr14 = float(r.get('ATR_14', current_p*0.02))
                rsi14 = float(r.get('RSI_14', 50))
                avg_vol = float(r.get('Avg_Vol', 100000))
                
                # Calculate Continuous Features (0.0 - 1.0)
                # Map old binary keys to new continuous calculations
                # 'C_SMA3_gt_SMA20' -> Trend Score Short
                # 'C_SMA20_gt_SMA50' -> Trend Score Long
                
                # We will create a temporary 'scores' dict for this row
                row_scores = {}
                
                # 1. Trend
                row_scores['C_SMA3_gt_SMA20'] = calc_sma_trend_score(current_p, sma20, atr14) # Proxy: Price vs SMA20
                row_scores['C_SMA20_gt_SMA50'] = calc_sma_trend_score(sma20, sma50, atr14)    # SMA20 vs SMA50
                
                # 2. RSI / Momentum
                row_scores['C_RSI_Bullish'] = calc_rsi_score(rsi14)
                row_scores['C_RSI_neutral'] = 1.0 - abs(calc_rsi_score(rsi14) - 0.5) * 2 # High if near 0.5
                
                # 3. Volume
                # We don't have live volume easily in this loop efficiently for all, 
                # so we skip live volume projection unless we have it. 
                # fallback: use 0.5 neutral
                row_scores['C_Volume_gt_250k'] = scale_positive(avg_vol, 500000) # Simple size score
                
                # 4. Intraday (Price vs Open) - requires Open. Use 'Price_Row' if possible or fallback
                # For now assume neutral 0.5 if we don't have today's Open
                row_scores['C_Intraday_Up'] = 0.5 
                
                # 5. Volatility
                # Lower ATR relative to price is better? Or just "not too high"
                # 'C_ATR_not_too_high' -> 1.0 if Low Vol, 0.0 if High Vol
                atr_pct = atr14 / current_p if current_p > 0 else 0.05
                # if atr > 4% -> 0.0, if atr < 1% -> 1.0
                # map 0.01..0.04 -> 1.0..0.0
                row_scores['C_ATR_not_too_high'] = max(0.0, min(1.0, 1.0 - (atr_pct - 0.01)/0.03))
                
                # COMPUTE TOTAL LIST SCORE
                # Use the active weights map
                final_score = _continuous_score_row(row_scores, active_weights)
                
                # Update DataFrame
                ind_df.at[idx, 'Total_Score'] = round(final_score, 4)

                # DEBUG: Print breakdown for high potential stocks or first few
                if final_score > 0.6 or idx < 3: 
                    print(f"   [SCORE DEBUG] {sym} -> Final: {final_score:.2f} | TrendSq: {row_scores['C_SMA3_gt_SMA20']:.2f} | RSI: {row_scores['C_RSI_Bullish']:.2f} | Vol: {row_scores['C_Volume_gt_250k']:.2f}")

            print(f"✅ Live scoring update complete.")
            
        except Exception as e:
            print(f"⚠️ Live scoring update failed: {e}")
            
        # Sort candidates again by new Total_Score
        ind_df = ind_df.sort_values(by='Total_Score', ascending=False)


        # optional debug line (mirrors your original final print)
        try:
            print(
                f"🛰 Index regime: immediate={regime} | smoothed={regime} | samples={len(state.get(PRIMARY_INDEX, {}).get('regime_history', []))}")
        except Exception:
            # safe fallback print
            print(f"🛰 Index regime: {regime}")

        ## section 4.3:
        # --- Adjust strategy if behind weekly target after Wednesday ---
        strategy_boost = False
        try:
            df = pd.read_csv(TRADES_LOG)
            df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
            df['Week'] = df['Time'].dt.isocalendar().week
            df['Year'] = df['Time'].dt.year
            df['Day'] = df['Time'].dt.day_name()

            sell_df = df[df['Action'] == 'SELL'].copy()
            sell_df['PnL'] = pd.to_numeric(sell_df['Spread'], errors='coerce')
            week_df = sell_df[
                (sell_df['Week'] == datetime.today().isocalendar().week) &
                (sell_df['Year'] == datetime.today().year)
                ]
            total_pnl = week_df['PnL'].sum()
            pct = round((total_pnl / MAX_BUDGET) * 100, 2)

            if datetime.today().weekday() >= 2 and pct < ((datetime.today().weekday() + 1) / 5) * 4:
                if not globals().get("strategy_already_adjusted", False):
                    strategy_boost = True
                    strategy_already_adjusted = True
                    print("⚠️ Behind weekly target — boosting strategy AND lowering threshold...")
            else:
                strategy_boost = False
                strategy_already_adjusted = False

            # If it's Wednesday (2) or later and we're behind, trigger adjustment
            if datetime.today().weekday() >= 2 and pct < ((datetime.today().weekday() + 1) / 5) * 4:
                strategy_boost = True
                print(f"⚠️ Behind weekly target! Boosting strategy...")

                # Sell all deadweight
                for i, row in port_df.iterrows():
                    try:
                        entry = port_df[port_df['Symbol'] == row['Symbol']].iloc[0]
                        sym = entry['Symbol']
                        bp = float(entry['Buy_Price'])
                        qty = float(entry['Qty'])
                        dh = days_held(entry['Buy_Date'])  # Ensure days_held returns int

                        # Skip if held less than hold_buffer_days
                        if not approve_sell(sym, entry['Buy_Date'], reason="ForceSell",
                                            hold_buffer_days=hold_buffer_days):
                            continue

                        time.sleep(0.3)
                        price = get_current_price(sym)
                        gain_pct = (price - bp) / bp * 100

                        if gain_pct < 0.1: # Breakeven or losing
                            print(f"💣 Trimming weak position: {sym} ({gain_pct:.2f}%)")
                            # Get accurate available qty from API first
                            try:
                                position = api.get_open_position(sym)
                                available_qty = float(position.qty_available)
                            except:
                                available_qty = qty  # fallback if position not fetched

                            # Ensure qty doesn't exceed available by mistake
                            safe_qty = min(qty, available_qty)
                            safe_qty = Decimal(str(safe_qty)).quantize(Decimal('0.000000001'), rounding=ROUND_DOWN)

                            try:
                                safe_sell(sym, safe_qty)

                                # Safely read buy price
                                try:
                                    bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                                except Exception:
                                    bp = 0.0

                                SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.001)
                                per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                                total_pnl = per_share * float(qty)

                                # Log trade using helper
                                log_trade("SELL", sym, price, qty, "ForceSell", total_pnl)
                                print(f"✅ Force-sell {sym} qty={qty} @ {price:.2f} | PnL=${total_pnl:.2f}")

                                # Remove from portfolio once
                                port_df = port_df[port_df.Symbol != sym]
                                port_df.to_csv(PORTFOLIO, index=False)

                            except Exception as e:
                                print(f"❌ Force-sell failed for {sym}: {e}")
                    except Exception as e:
                        print(f"❗ Error during force-sell loop: {e}")

        except Exception as e:
            print(f"❗ Strategy Boost Error: {e}")

        ## section 4.4
        # Condition columns must match the order used when saving Combos -> use default_weights keys for consistency
        condition_cols = list(default_weights.keys())
        nconds = len(condition_cols)

        # Start with universe excluding holdings
        candidates = ind_df[~ind_df['Symbol'].isin(port_df['Symbol'])].copy()

        # If empty short-circuit
        if candidates.empty:
            top_buy_candidates = pd.DataFrame(columns=ind_df.columns)
        else:
            # ---------------- Regime check & drawdown-aware gating (non-drastic insertion) ----------------
            # ---------------- Regime check & drawdown-aware gating (non-drastic insertion) ----------------
            # --- SINGLE TOP-OF-LOOP Regime compute + smoothing (one call per loop) ---
            try:
                # immediate regime from price + indicators
                immediate_regime, regime_info, regime_state = get_market_regime(
                    ind_df,
                    index_key=PRIMARY_INDEX,
                    gap_thresh=GAP_THRESH,
                    curr_thresh=CURR_THRESH,
                    breadth_col='Total_Score',
                    breadth_thresh_bull=BREADTH_THRESH_BULL,
                    sigma_thresh=MARKET_SIGMA_THRESH
                )

                # apply smoothing/persistence (requires apply_regime_smoothing to exist)
                # apply smoothing/persistence (requires apply_regime_smoothing to exist)
                try:
                    # Smoothing disabled per user request
                    # smoothed_regime, regime_state = apply_regime_smoothing(
                    #     regime_state, PRIMARY_INDEX, immediate_regime, persistence=PERSISTENCE_READINGS
                    # )
                    smoothed_regime = None
                except TypeError:
                    # older signature fallback (if your apply_regime_smoothing doesn't accept persistence kwarg)
                    # smoothed_regime, regime_state = apply_regime_smoothing(
                    #     regime_state, PRIMARY_INDEX, immediate_regime
                    # )
                    smoothed_regime = None

                # final regime (prefer the smoothed value)
                # CRASH OVERRIDE: If immediate regime is BEAR due to crash, force it (bypass smoothing)
                if regime_info.get('reason') == 'crash_detected':
                    regime = 'BEAR'
                    # Force update the state to reflect this crash to avoid future smoothing fighting it
                    regime_state[PRIMARY_INDEX]['smoothed_regime'] = 'BEAR'
                    # Also clear history or fill with BEAR to ensure persistence kicks in for stability if needed
                    # For now, just forced override is enough for this loop iteration
                    print(f"📉 CRASH OVERRIDE: Forcing regime to BEAR (Score: {regime_info.get('score', 0)})")
                else:
                    regime = immediate_regime # smoothed_regime if smoothed_regime else immediate_regime

                # persist and expose for the rest of the loop so we don't call get_market_regime again
                save_regime_state(regime_state)
                globals()['REGIME_INFO'] = regime_info
                globals()['REGIME_STATE'] = regime_state
                globals()['REGIME'] = regime

                # Explicit logging as requested
                print(f"ℹ️ Market regime={regime} (Score: {regime_info.get('score', 0)}) | Smoothed from: {immediate_regime}")

                # safe printing using .get()
                # print(
                #     f"🔔 Market Regime -> {regime} | score={regime_info.get('score', 0):.3f} | gap={regime_info.get('gap', 0):.3f} | breadth={regime_info.get('breadth', 0):.2%} | sigma={regime_info.get('market_sigma', 0):.4f} | samples={regime_info.get('samples_count', 0)}")

            except Exception as e:
                print(f"⚠️ Regime check failed: {e}")
                regime = 'NEUTRAL'
                regime_info = {}
                regime_state = {}
                # ensure globals cleared to avoid stale reuse later
                globals().pop('REGIME_INFO', None)
                globals().pop('REGIME_STATE', None)
                globals().pop('REGIME', None)

                # ensure state exists
                state = load_regime_state() or {}
                print(
                    f"🛰 Index regime: immediate={immediate_regime} | smoothed={regime} | samples={len(load_regime_state().get(PRIMARY_INDEX, {}).get('regime_history', []))}")

            # --- compute current equity (robust) and apply drawdown tiers ---
            try:
                # compute equity safely (try broker API first if available)
                try:
                    equity = get_current_equity(api=globals().get('api', None),
                                                port_df=port_df if 'port_df' in globals() else None,
                                                cash_available=globals().get('avail', None))
                except Exception:
                    equity = float(globals().get('equity', 0.0))

                # read historically recorded peak equity and fallback to current equity if missing
                try:
                    peak_val = read_equity_peak() or float(equity)
                except Exception:
                    peak_val = float(globals().get('equity_peak', equity))

            except Exception as e:
                print(f"⚠️ Equity determination failed: {e}")
                equity = float(globals().get('equity', 0.0))
                peak_val = float(globals().get('equity_peak', equity))

            # Now call apply_drawdown_tiers() with the computed values
            try:
                tier, tier_mult = apply_drawdown_tiers(equity, peak_val,
                                                       draw_caution=DRAW_CAUTION,
                                                       draw_defensive=DRAW_DEFENSIVE,
                                                       draw_pause=DRAW_PAUSE)
            except Exception as e:
                # fallback to safe defaults if tier calc fails
                print(f"⚠️ apply_drawdown_tiers() failed: {e}")
                tier = 'NORMAL'
                tier_mult = {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0,
                             'min_buy_amount_mult': 1.0, 'cash_buffer': 0.0}

            local_MAX_PER_TRADE = int(
                globals().get('MAX_PER_TRADE', DEFAULT_MAX_PER_TRADE) * tier_mult.get('max_per_trade_mult', 1.0))
            local_MIN_BUY_AMOUNT = max(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT),
                                       int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT) * tier_mult.get(
                                           'min_buy_amount_mult', 1.0)))
            per_stock_limit = min(local_MAX_PER_TRADE, avail * 0.15)

            # Defensive gating: tighten thresholds or block buys in bad regimes / tiers
            # Check for bearish conditions (BEAR regime or defensive tiers)
            is_bearish = regime == 'BEAR' or regime.endswith('_BEAR') if isinstance(regime, str) else False
            if is_bearish or tier in ('DEFENSIVE', 'PAUSE'):
                print(
                    f"⚠️ Defensive gating active: Regime={regime} | Tier={tier} -> tightening thresholds and disabling strategy boost.")
                strategy_boost = False

                # PAUSE = complete block, DEFENSIVE = very strict, BEAR = stricter than neutral but not full block
                if tier == 'PAUSE':
                    # completely block buys in PAUSE tier
                    candidates = candidates.iloc[0:0]
                    print("🐻 Bear Market Detected: Tightening all filters.")
                else:
                    # Set floor according to situation
                    if tier == 'DEFENSIVE':
                        floor = 75.0  # slightly relaxed from 90 but still strict
                    elif is_bearish:
                        # BEAR REGIME: Use ML weights with 69.0 floor
                        # User observation: stocks with Total_Score_ML >= 69 are profitable even in bear markets
                        floor = 69.0
                        print(f"🐻 Bear Market Active: Using ML scores with floor={floor}. High-quality stocks can still be bought.")
                    else:
                        # fallback safety
                        floor = 70.0

                    # In BEAR regime, ALWAYS filter on ML score (proven to identify profitable stocks in downturns)
                    if is_bearish and TOTAL_SCORE_ML_COL in candidates.columns:
                        candidates = candidates[candidates[TOTAL_SCORE_ML_COL] >= floor].copy()
                        print(f"   📊 Filtering on {TOTAL_SCORE_ML_COL} >= {floor}: {len(candidates)} candidates remaining")
                    elif TOTAL_SCORE_ML_COL in candidates.columns:
                        candidates = candidates[candidates[TOTAL_SCORE_ML_COL] >= floor].copy()
                    elif 'Total_Score' in candidates.columns:
                        candidates = candidates[candidates['Total_Score'] >= floor].copy()
                    else:
                        candidates = candidates.iloc[0:0]

            else:
                # Not defensive/paused — pick quantiles based on regime granularity
                # Handle STRONG_BULL, WEAK_BULL, NEUTRAL
                if regime == 'STRONG_BULL' and tier == 'NORMAL':
                    quantile_level = 0.60 if strategy_boost else 0.70  # Most aggressive
                    floor = 55.0
                elif regime == 'WEAK_BULL' and tier == 'NORMAL':
                    quantile_level = 0.75 if strategy_boost else 0.80
                    floor = 60.0
                elif regime == 'BULL' and tier == 'NORMAL':
                    # Legacy BULL: treat like WEAK_BULL for compatibility
                    quantile_level = 0.80 if not strategy_boost else 0.70
                    floor = 58.0
                elif regime == 'NEUTRAL' and tier == 'NORMAL':
                    # keep neutral a bit more permissive (you requested >= 0.60 floor, quantile drives additional selectivity)
                    quantile_level = 0.85 if not strategy_boost else 0.75
                    floor = 70.0
                else:
                    quantile_level = 0.85 if not strategy_boost else 0.75
                    floor = 58.0

            # ---------------- end gating ----------------
            # If still non-empty, choose score column and compute dynamic threshold and filter
            if not candidates.empty:
                # --- Decide which score column to use this loop (regime-aware) ---
                try:
                    # Check for any bullish regime (STRONG_BULL, WEAK_BULL, or legacy BULL)
                    is_bullish = regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL')
                    if is_bullish and tier == 'NORMAL' and TOTAL_SCORE_BUYUP_COL in candidates.columns:
                        score_col = TOTAL_SCORE_BUYUP_COL
                    else:
                        score_col = TOTAL_SCORE_ML_COL if TOTAL_SCORE_ML_COL in candidates.columns else (
                            'Total_Score' if 'Total_Score' in candidates.columns else None)
                except Exception:
                    score_col = 'Total_Score' if 'Total_Score' in candidates.columns else None

                print(f"ℹ️ Market regime={regime} | Draw tier={tier} -> using score column: {score_col}")

                # Guarantee column exists (if not, create it from Total_Score or zeros)
                if score_col is None:
                    candidates['__score_fallback__'] = candidates.get('Total_Score', 0.0)
                    score_col = '__score_fallback__'
                elif score_col not in candidates.columns:
                    candidates[score_col] = candidates.get('Total_Score', 0.0)

                # Determine absolute floor per regime
                # Note: floor was already set in the regime block above, use that value
                # Only override if not already set
                if 'floor' not in locals() or floor is None:
                    if regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL'):
                        floor = 58.0
                    elif regime == 'BEAR':
                        floor = 69.0  # ML-based threshold for bear market (stocks with ML>=69 are profitable)
                    elif regime == 'NEUTRAL':
                        floor = 70.0
                    else:
                        floor = 58.0

                # If tier is DEFENSIVE or PAUSE we already filtered above, but safety:
                if tier == 'PAUSE':
                    candidates = candidates.iloc[0:0]

                # Compute dynamic threshold using quantile but never below the absolute floor
                # Ensure quantile_level is set (it should have been set above); fallback to 0.85
                quantile_level = locals().get('quantile_level', 0.85)
                dynamic_quantile_value = candidates[score_col].quantile(quantile_level) if len(candidates) > 0 else 0.0
                dynamic_thresh = max(floor, float(dynamic_quantile_value))

                # Informative prints
                print(
                    f"🔎 Dynamic threshold (quantile {quantile_level}) on {score_col}: {dynamic_thresh:.3f} (floor {floor})")

                # If the regime is bullish but BUYUP column isn't present and we fell back to ML,
                # keep the user's requested minimum baseline.
                if regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL') and score_col != TOTAL_SCORE_BUYUP_COL:
                    # warn user that BUYUP was not found, but enforce baseline
                    print(
                        f"⚠️ BUYUP column not found; falling back to {score_col} but enforcing {regime} baseline floor=58.0")
                    dynamic_thresh = max(dynamic_thresh, 58.0)

                # Filter by dynamic threshold on chosen score column
                candidates = candidates[candidates[score_col] >= dynamic_thresh].copy()

            else:
                # candidates already empty due to defensive gating
                print("🔎 No candidates after defensive gating (candidates empty).")

                # --- THIS IS THE NEW LINE YOU MUST ADD ---
                # Define a fallback score_col so the *next* block doesn't crash
                score_col = TOTAL_SCORE_ML_COL if TOTAL_SCORE_ML_COL in ind_df.columns else 'Total_Score'

            # --- Safe Pattern Matching & Boosting ---
            try:
                if os.path.exists("weekly_success_patterns.csv"):
                    pattern_df = pd.read_csv("weekly_success_patterns.csv")
                    # safe parse Combo -> tuple
                    if 'Combo' in pattern_df.columns:
                        import ast


                        def _safe_parse(x):
                            try:
                                if isinstance(x, str):
                                    # prefer ast.literal_eval for safety
                                    parsed = ast.literal_eval(x)
                                    return tuple(parsed) if isinstance(parsed, (list, tuple)) else tuple()
                                elif isinstance(x, (list, tuple)):
                                    return tuple(x)
                                else:
                                    return tuple()
                            except Exception:
                                return tuple()


                        pattern_df['Combo'] = pattern_df['Combo'].apply(_safe_parse)
                    else:
                        pattern_df['Combo'] = [tuple()] * len(pattern_df)

                    pattern_combos = [pc for pc in pattern_df['Combo'].tolist()
                                      if isinstance(pc, (list, tuple)) and len(pc) == nconds]

                    if pattern_combos and not candidates.empty:
                        match_scores = []
                        for _, crow in candidates.iterrows():
                            try:
                                current_combo = tuple(int(crow[col]) for col in condition_cols)
                            except Exception:
                                match_scores.append(0.0)
                                continue
                            best_match = 0.0
                            for pcombo in pattern_combos:
                                # compare only when lengths match
                                matches = sum(1 for i in range(nconds) if current_combo[i] == pcombo[i])
                                score = matches / nconds
                                if score > best_match:
                                    best_match = score
                            match_scores.append(float(best_match))
                        candidates['Pattern_Match'] = match_scores
                        # linear boost: up to +10% to chosen score for perfect match
                        if score_col in candidates.columns:
                            candidates[score_col] = candidates[score_col] * (1.0 + candidates['Pattern_Match'] * 0.1)
                        else:
                            candidates['Total_Score'] = candidates.get('Total_Score', 0.0) * (
                                        1.0 + candidates['Pattern_Match'] * 0.1)
                    else:
                        candidates['Pattern_Match'] = 0.0
            except Exception as e:
                print(f"⚠️ Pattern matching failed: {e}")
                if 'Pattern_Match' not in candidates.columns:
                    candidates['Pattern_Match'] = 0.0

            # ============================================================
            # 🔗 CORRELATION-BASED BOOSTING (ENHANCED VERSION)
            # ============================================================
            # Thresholds: Positive Correlation > 0.4, Negative Correlation <= -0.3
            # Applies to ALL matching stocks (not just top N)
            # Dynamic boost scaling based on correlation strength
            # ============================================================
            CORR_FILE = 'daily_correlations.csv'
            CORR_LOG_FILE = 'correlation_boost_log.csv'
            BASE_BOOST = 0.15  # 15% Standard Boost Base
            MAX_TOTAL_BOOST = 0.50  # Maximum 50% total boost cap
            
            # Thresholds
            POS_CORR_THRESH = 0.4   # Positive correlation threshold for spillover
            NEG_CORR_THRESH = -0.3  # Negative correlation threshold for hedging
            MIN_SCORE_FOR_LOG = 50.0  # Minimum base score to log (0-100 scale)
            
            # Ensure log header exists
            if not os.path.exists(CORR_LOG_FILE):
                with open(CORR_LOG_FILE, 'w') as f:
                    f.write("Date,Candidate,Base_Score,Boost_Amt,Final_Score,Port_Stock,Port_PnL,Correlation,Regime\n")
            
            if os.path.exists(CORR_FILE) and not port_df.empty and not candidates.empty:
                try:
                    corr_matrix = pd.read_csv(CORR_FILE, index_col=0)
                    
                    # Initialize boost columns if not present
                    if 'Boost_Factor' not in candidates.columns:
                        candidates['Boost_Factor'] = 0.0
                    if 'Boost_Reason' not in candidates.columns:
                        candidates['Boost_Reason'] = ""
                    
                    print(f"\n🔗 Checking Correlations ({len(port_df)} holdings, thresholds: +{POS_CORR_THRESH}/≤{NEG_CORR_THRESH})...")
                    
                    # Collect log rows for batch write
                    log_rows = []
                    boost_count = 0
                    
                    for _, position in port_df.iterrows():
                        held_sym = str(position.get('Symbol', '')).strip()
                        if not held_sym:
                            continue
                        
                        try:
                            buy_price = float(position.get('Buy_Price', 0))
                            if buy_price <= 0:
                                continue
                        except:
                            continue
                        
                        # Get Current Price for PnL calculation
                        curr_p = 0.0
                        try:
                            trade = api.get_latest_trade(held_sym)
                            curr_p = float(trade.price)
                        except:
                            # Fallback to ind_df
                            if not ind_df.empty:
                                match = ind_df[ind_df['Symbol'] == held_sym]
                                if not match.empty:
                                    curr_p = float(match.iloc[0].get('Price', 0))
                        
                        if curr_p <= 0:
                            continue
                        
                        # Calculate PnL percentage
                        pnl_pct = (curr_p - buy_price) / buy_price
                        
                        if held_sym not in corr_matrix.index:
                            continue
                        
                        # Get correlations for this held stock
                        stock_corrs = corr_matrix[held_sym].drop(index=held_sym, errors='ignore')
                        
                        # Determine score column
                        sc_col = score_col if 'score_col' in locals() and score_col in candidates.columns else 'Total_Score'
                        if sc_col not in candidates.columns:
                            sc_col = 'Total_Score_ML' if 'Total_Score_ML' in candidates.columns else 'Total_Score'
                        
                        # Iterate through ALL candidates to find matches
                        for cand_sym in candidates['Symbol'].values:
                            if cand_sym not in stock_corrs.index:
                                continue
                            
                            correlation = float(stock_corrs[cand_sym])
                            should_boost = False
                            boost_type = ""
                            
                            # LOGIC 1: Positive Correlation (Spillover/Momentum)
                            # Portfolio Stock is WINNING + Correlation > 0.4
                            if pnl_pct > 0 and correlation > POS_CORR_THRESH:
                                should_boost = True
                                boost_type = "WIN_SPILLOVER"
                            
                            # LOGIC 2: Negative Correlation (Hedge)
                            # Portfolio Stock is LOSING + Correlation <= -0.3
                            elif pnl_pct < 0 and correlation <= NEG_CORR_THRESH:
                                should_boost = True
                                boost_type = "LOSS_HEDGE"
                            
                            if should_boost:
                                # Dynamic Boost: Higher correlation = Higher Boost
                                if correlation > 0:
                                    # Scale from 0.4 to 1.0: correlation 0.4 = 1x boost, 0.8 = 2x boost
                                    boost_amt = BASE_BOOST * (correlation / POS_CORR_THRESH)
                                else:
                                    # Scale from -0.3 to -1.0: abs(-0.3)/0.3 = 1x, abs(-0.6)/0.3 = 2x
                                    boost_amt = BASE_BOOST * (abs(correlation) / abs(NEG_CORR_THRESH))
                                
                                # Cap individual boost at 25%
                                boost_amt = min(boost_amt, 0.25)
                                
                                # Apply Boost
                                idx = candidates[candidates['Symbol'] == cand_sym].index
                                if len(idx) == 0:
                                    continue
                                    
                                candidates.loc[idx, 'Boost_Factor'] += boost_amt
                                candidates.loc[idx, 'Boost_Reason'] += f" {boost_type}({held_sym}:{correlation:.2f})"
                                boost_count += 1
                                
                                # Print each boost event
                                base_score = float(candidates.loc[idx, sc_col].iloc[0])
                                print(f"   ⚡ {boost_type}: {cand_sym} +{boost_amt:.1%} (Corr {correlation:.2f} with {held_sym} {pnl_pct:+.1%})")
                                
                                # LOGGING: Only log if Base Score > 50 (0-100 scale) or > 0.5 (0-1 scale)
                                effective_min = MIN_SCORE_FOR_LOG if base_score > 10 else MIN_SCORE_FOR_LOG / 100.0
                                if base_score > effective_min:
                                    final_score = base_score * (1.0 + candidates.loc[idx, 'Boost_Factor'].iloc[0])
                                    log_rows.append(
                                        f"{datetime.now().strftime('%Y-%m-%d %H:%M')},"
                                        f"{cand_sym},"
                                        f"{base_score:.4f},"
                                        f"{boost_amt:.4f},"
                                        f"{final_score:.4f},"
                                        f"{held_sym},"
                                        f"{pnl_pct:.2%},"
                                        f"{correlation:.4f},"
                                        f"{regime}\n"
                                    )
                    
                    # Apply total boost cap and update scores
                    if 'Boost_Factor' in candidates.columns:
                        candidates['Boost_Factor'] = candidates['Boost_Factor'].clip(upper=MAX_TOTAL_BOOST)
                        if sc_col in candidates.columns:
                            candidates[sc_col] = candidates[sc_col] * (1.0 + candidates['Boost_Factor'])
                    
                    # Summary
                    if boost_count > 0:
                        print(f"   📈 Applied {boost_count} correlation boosts across candidates")
                    else:
                        print(f"   ℹ️ No correlation boosts applied this cycle")
                    
                    # Batch write logs
                    if log_rows:
                        with open(CORR_LOG_FILE, 'a') as f:
                            f.writelines(log_rows)
                        print(f"   📝 Logged {len(log_rows)} correlation boost events → {CORR_LOG_FILE}")
                    
                    # Also save correlation matrix (for reference)
                    corr_matrix.to_csv(CORR_FILE)
                    print(f"   📸 Correlation matrix saved → {CORR_FILE}")
                    
                except Exception as e:
                    print(f"⚠️ Correlation Boosting Failed: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                if not os.path.exists(CORR_FILE):
                    print(f"   ⚠️ Correlation file not found: {CORR_FILE}")
                    
            # --- end correlation boosting ---
            # Final sorting and limit to MAX_CANDIDATES using chosen score (fallback to Total_Score)
            score_for_sort = score_col if score_col in candidates.columns else 'Total_Score'
            candidates = candidates.sort_values(by=score_for_sort, ascending=False).head(MAX_CANDIDATES)
            top_buy_candidates = candidates.sort_values(by=[score_for_sort, 'Price'],
                                                        ascending=[False, True]).reset_index(drop=True)

            # Provide an alias so downstream code expecting 'Total_Score' still works
            top_buy_candidates['Total_Score'] = top_buy_candidates[score_for_sort]
        # ---------------- Beta & Liquidity Filters (regime-aware) ----------------
        try:
            # thresholds (tunable)
            base_min_avg_vol = BASE_MIN_AVG_VOL
            base_beta_thresh = BASE_BETA_THRESH
            beta_lookback_days = BETA_LOOKBACK_DAYS  # compute beta over 21..63-day window (use 63 for robustness)

            # tighten thresholds if defensive
            if tier == 'DEFENSIVE':
                min_avg_vol = int(base_min_avg_vol * 1.5)  # require more liquidity in defensive
                beta_thresh = min(base_beta_thresh, 1.0)  # stricter beta
            elif tier == 'PAUSE' or regime == 'BEAR':
                min_avg_vol = int(base_min_avg_vol * 2.0)
                beta_thresh = 0.9
            else:
                min_avg_vol = base_min_avg_vol
                beta_thresh = base_beta_thresh

            # load OHLCV history (fast path)
            price_df = None
            if os.path.exists(OHLCV_CSV):
                try:
                    price_df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
                except Exception as _:
                    price_df = None

            # prepare list of symbols to compute beta for
            cand_syms = top_buy_candidates['Symbol'].tolist()
            betas = {}
            avg_vols = {}

            if price_df is not None and not price_df.empty:
                # pivot to Date x Symbol close prices and volume
                try:
                    price_pivot = price_df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
                    vol_pivot = price_df.pivot(index='Date', columns='Symbol', values='Volume').sort_index()
                    # index price series for beta (use PRIMARY_INDEX ticker if present in pivot else try fallback)
                    idx_ticker = INDEX_CONFIG.get(PRIMARY_INDEX, {}).get('ticker', PRIMARY_INDEX)
                    if idx_ticker in price_pivot.columns:
                        idx_series = price_pivot[idx_ticker].dropna().astype(float)
                    else:
                        # fallback: use first column as proxy if index missing
                        idx_series = price_pivot.iloc[:, 0].dropna().astype(float)

                    # compute daily returns
                    idx_ret = idx_series.pct_change().dropna()

                    for s in cand_syms:
                        try:
                            sym_close = price_pivot[s].dropna().astype(float)
                            # align on same dates as index returns for covariance
                            merged = pd.concat([idx_ret, sym_close.pct_change().rename('sym_ret')], axis=1).dropna()
                            if merged.shape[0] >= 21:
                                # compute beta = cov(sym,idx)/var(idx) over the most recent beta_lookback_days
                                merged = merged.tail(beta_lookback_days)
                                cov = merged['sym_ret'].cov(merged[idx_ret.name])
                                var = merged[idx_ret.name].var()
                                beta_val = float(cov / var) if var and not pd.isna(cov) else 0.0
                            else:
                                beta_val = 0.0
                            betas[s] = beta_val
                        except Exception:
                            betas[s] = 0.0

                        # avg vol over recent window
                        try:
                            avg_v = int(vol_pivot[s].tail(20).mean())
                        except Exception:
                            avg_v = 0
                        avg_vols[s] = avg_v
                except Exception as e:
                    print(f"⚠️ Beta calc pivoting error: {e}")
                    price_pivot = None
                    idx_series = None

            # fallback per-symbol yfinance approach if pivot not usable
            if (not betas or not avg_vols) and top_buy_candidates.shape[0] > 0:
                for s in cand_syms:
                    if s in betas and s in avg_vols:
                        continue
                    try:
                        tdf = yf.download(tickers=s, period='1y', interval='1d', progress=False, threads=False)
                        t_idx = INDEX_CONFIG.get(PRIMARY_INDEX, {}).get('ticker', PRIMARY_INDEX)
                        idxdf = yf.download(tickers=t_idx, period='1y', interval='1d', progress=False, threads=False)
                        if tdf is None or idxdf is None or tdf.empty or idxdf.empty:
                            betas[s] = 0.0
                            avg_vols[s] = 0
                            continue
                        sret = tdf['Close'].pct_change().dropna()
                        idxret = idxdf['Close'].pct_change().dropna()
                        merged = pd.concat([sret, idxret], axis=1).dropna()
                        if merged.shape[0] >= 21:
                            merged = merged.tail(beta_lookback_days)
                            cov = merged.iloc[:, 0].cov(merged.iloc[:, 1])
                            var = merged.iloc[:, 1].var()
                            beta_val = float(cov / var) if var and not pd.isna(cov) else 0.0
                        else:
                            beta_val = 0.0
                        betas[s] = beta_val
                        avg_vols[s] = int(tdf['Volume'].tail(20).mean()) if 'Volume' in tdf.columns else 0
                    except Exception:
                        betas[s] = 0.0
                        avg_vols[s] = 0

            # attach beta & avg_vol columns and filter out poor candidates
            top_buy_candidates['Beta'] = top_buy_candidates['Symbol'].map(lambda x: round(float(betas.get(x, 0.0)), 4))
            top_buy_candidates['Avg_Vol'] = top_buy_candidates['Symbol'].map(lambda x: int(avg_vols.get(x, 0)))

            # Build filter mask
            beta_mask = top_buy_candidates['Beta'].fillna(0.0).abs() <= beta_thresh
            vol_mask = top_buy_candidates['Avg_Vol'].fillna(0) >= min_avg_vol

            # In BULL regime be slightly relaxed on beta (allow up to 1.4)
            if regime == 'BULL' and tier == 'NORMAL':
                beta_mask = top_buy_candidates['Beta'].fillna(0.0).abs() <= max(beta_thresh, 1.4)

            # Apply the masks (preserve the DataFrame rows that pass)
            passed_mask = beta_mask & vol_mask
            removed = top_buy_candidates[~passed_mask]
            if not removed.empty:
                print(
                    f"⚠️ Removing {len(removed)} candidate(s) due to beta/liquidity filters (beta>={beta_thresh} or avg_vol<{min_avg_vol}): {removed['Symbol'].tolist()}")
            top_buy_candidates = top_buy_candidates[passed_mask].reset_index(drop=True)

        except Exception as e:
            print(f"⚠️ Beta & liquidity filtering failed: {e}")

        # Print top picks
        print("\n🔍 Top Buy Candidates:")
        if not top_buy_candidates.empty:
            # show both ML and BuyUp scores if present for debugging
            cols_show = ['Symbol', 'Price']
            if TOTAL_SCORE_ML_COL in top_buy_candidates.columns:
                cols_show.append(TOTAL_SCORE_ML_COL)
            if TOTAL_SCORE_BUYUP_COL in top_buy_candidates.columns:
                cols_show.append(TOTAL_SCORE_BUYUP_COL)
            cols_show.append('Total_Score')
            print(top_buy_candidates[cols_show])
        else:
            print("⚠️ No buy candidates found after filtering")
            print(f" - Portfolio symbols: {port_df['Symbol'].tolist()}")
            print(f" - Strategy boost: {strategy_boost}")
            print(f" - Available budget: ${avail:.2f}")

        # ✅ Check if we need to bank profits
        trigger_banking_all(top_buy_candidates)

        # 🔄 Reload portfolio after banking so we don’t try to sell same stock again
        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date']) if os.path.exists(PORTFOLIO) else pd.DataFrame(
            columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])
        trigger_banking_all(top_buy_candidates)

        # Reload portfolio after banking
        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date']) if os.path.exists(PORTFOLIO) else pd.DataFrame(
            columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])

        # ===========================
        # === SECTION 4.5: SELL LOOP (Held Stocks) — replaced with partial TP + trailing stop logic
        # ===========================
        manage_positions()

        for _, entry in port_df.iterrows():
            sym = entry['Symbol']
            # Use the fixed get_current_price helper
            price = get_current_price(sym)
            if price is None:
                print(f"⚠️ Could not fetch price for {sym}, skipping.")
                continue

            if sym not in ind_df['Symbol'].values:
                print(f"⚠️ {sym} missing from indicators, skipping.")
                continue

            row = ind_df[ind_df['Symbol'] == sym].iloc[0]

            bp = float(entry.get('Buy_Price', 0.0))
            q_owned = float(entry.get('Qty', 0.0))
            remaining = float(entry.get('Remaining_Qty', q_owned)) if 'Remaining_Qty' in entry else q_owned
            trailing_stop = float(entry.get('Trailing_Stop', bp * (1 - 0.03)))
            take_target1 = float(entry.get('Take_Target1', bp * (1 + 0.07)))
            take_ratio1 = float(entry.get('Take_Ratio1', 0.5))

            dh = days_held(entry['Buy_Date'])
            try:
                dynamic_days = get_dynamic_hold_days(
                    rsi=row.get('RSI_14', 50),
                    atr=row.get('ATR_14', 0.0),
                    sma_short=row.get('SMA_3', 0.0),
                    sma_long=row.get('SMA_20', 0.0)
                )
            except:
                dynamic_days = MIN_HOLD_DAYS

            gain_pct = (price - bp) / bp * 100

            print(f"\n🔍 Checking SELL for {sym} | Price ${price:.2f} | BP ${bp:.2f} | Remaining {remaining}")

            # --- 1) Partial Take-Profit (Tier 1)
            if remaining > 0 and price >= take_target1:
                sell_qty = round(remaining * take_ratio1, 6)
                try:
                    order = safe_sell(sym, sell_qty)
                    
                    # Only log and update portfolio if sell actually succeeded
                    if order is not None:
                        try:
                            bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                        except Exception:
                            bp = 0.0

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.001)
                        per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                        total_pnl = per_share * float(sell_qty)

                        log_trade("SELL", sym, price, sell_qty, "TakeProfit1", total_pnl)
                        print(f"✅ Partial TP executed: {sym} sold {sell_qty} @ {price:.2f} | PnL=${total_pnl:.2f}")

                        # update remaining qty and trailing stop
                        remaining = max(0.0, remaining - sell_qty)
                        new_trailing = price * (1 - 0.03)  # set trailing 3% below current price (tunable)
                        port_df.loc[port_df['Symbol'] == sym, 'Remaining_Qty'] = remaining
                        port_df.loc[port_df['Symbol'] == sym, 'Trailing_Stop'] = round(new_trailing, 4)

                        if remaining == 0:
                            port_df = port_df[port_df['Symbol'] != sym]
                        port_df.to_csv(PORTFOLIO, index=False)
                    else:
                        print(f"⚠️ Partial TP sell blocked for {sym} - position may not exist in Alpaca")

                except Exception as e:
                    print(f"❌ Partial TP failed for {sym}: {e}")

                # after partial TP move on
                continue

            # --- 2) Trailing stop: sell remaining if price <= trailing_stop
            try:
                if remaining > 0 and price <= trailing_stop:
                    sell_qty = remaining
                    order = safe_sell(sym, sell_qty)
                    
                    # Only log and update portfolio if sell actually succeeded
                    if order is not None:
                        try:
                            bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                        except Exception:
                            bp = 0.0

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.001)
                        per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                        total_pnl = per_share * float(sell_qty)

                        log_trade("SELL", sym, price, sell_qty, "TrailingStop", total_pnl)
                        print(
                            f"💥 Trailing stop fired for {sym}, sold remaining {sell_qty} @ {price:.2f} | PnL=${total_pnl:.2f}")

                        port_df = port_df[port_df['Symbol'] != sym]
                        port_df.to_csv(PORTFOLIO, index=False)
                    else:
                        print(f"⚠️ Trailing stop sell blocked for {sym} - position may not exist in Alpaca")
                    continue
            except Exception as e:
                print(f"❌ Trailing stop sell failed for {sym}: {e}")

            # --- 3) Fallback / original hybrid logic (early exit, hybrid target, SMA break, stop loss)
            decision, reason, spread = 'HOLD', '', 0.0
            try:
                if dh < dynamic_days:
                    if gain_pct >= EARLY_EXIT_PCT:
                        decision, reason, spread = 'SELL', "Early +7%", round(price - bp, 2)
                    elif gain_pct <= -EARLY_EXIT_PCT:
                        decision, reason, spread = 'SELL', "Early -7%", round(price - bp, 2)
                else:
                    hybrid_target = max(0.35, bp * 0.011)
                    if price >= (bp + hybrid_target):
                        decision, reason, spread = 'SELL', f"Hybrid Target Hit (+{round(hybrid_target, 2)})", round(
                            price - bp, 2)
                    elif gain_pct <= -STOP_LOSS:
                        decision, reason, spread = 'SELL', "Stop -4%", round(price - bp, 2)
                    elif row.get('C_SMA3_gt_SMA20', 1) == 0:
                        decision, reason, spread = 'SELL', "SMA3<20", round(price - bp, 2)

                if decision == 'SELL':
                    try:
                        alpaca_position = api.get_open_position(sym)
                        alpaca_qty = float(alpaca_position.qty)
                        safe_qty = min(remaining, alpaca_qty)
                        qty = float(Decimal(str(safe_qty)).quantize(Decimal('0.000000001'), rounding=ROUND_DOWN))

                        safe_sell(sym, qty)

                        try:
                            bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                        except Exception:
                            bp = 0.0

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.001)
                        per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                        total_pnl = per_share * float(qty)

                        log_trade("SELL", sym, price, qty, reason, total_pnl)
                        print(f"💸 Selling {sym} → Reason: {reason} | Qty: {qty} | PnL=${total_pnl:.2f}")

                        port_df = port_df[port_df['Symbol'] != sym]
                        port_df.to_csv(PORTFOLIO, index=False)

                    except Exception as e:
                        print(f"❌ Sell error for {sym}: {e}")
            except Exception as e:
                print(f"❗ Sell loop error for {sym}: {e}")

        ## === MICRO POSITION TRIMMER + BANKING ===
        try:
            positions = api.get_all_positions()
            # Ensure portfolio file exists before reading
            if not os.path.exists(PORTFOLIO):
                port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])
                port_df.to_csv(PORTFOLIO, index=False)
                print(f"📁 Created empty portfolio file: {PORTFOLIO}")
            else:
                port_df = pd.read_csv(PORTFOLIO)  # ✅ Sync latest portfolio

            for pos in positions:
                qty = float(pos.qty)
                value = float(pos.market_value)
                sym = pos.symbol

                if value <= 0.01 or qty <= 0.005:
                    qty = float(Decimal(str(min(pos.qty, pos.qty_available)))
                                .quantize(Decimal('0.000000001'), rounding=ROUND_DOWN))

                    try:
                        print(f"💣 Trimming micro position: {sym} (${value:.4f})")
                        safe_sell(sym, qty)

                        # Safely get buy price
                        try:
                            bp = float(port_df[port_df['Symbol'] == sym]['Buy_Price'].values[0]) if sym in port_df[
                                'Symbol'].values else 0.0
                        except Exception:
                            bp = 0.0

                        price = float(pos.current_price)

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.001)
                        per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                        total_pnl = per_share * float(qty)

                        # Log the trim
                        log_trade("TRIM", sym, price, qty, "Auto-Trim", total_pnl)

                        # Weekly profit log (total profit for this trim)
                        date_str = datetime.today().strftime('%Y-%m-%d')
                        try:
                            header2 = "Date,Symbol,PnL\n"
                            if not os.path.exists("weekly_profit_log.csv"):
                                with open("weekly_profit_log.csv", "w", encoding="utf-8", newline="") as f:
                                    f.write(header2)
                            with open("weekly_profit_log.csv", "a", encoding="utf-8", newline="") as f:
                                f.write(f"{date_str},{sym},{total_pnl:.2f}\n")
                        except Exception as e:
                            print(f"⚠️ Could not write weekly profit log: {e}")

                        # Update banked cash only if profit is positive
                        if total_pnl > 0:
                            try:
                                if not os.path.exists("banked_cash.txt"):
                                    with open("banked_cash.txt", "w", encoding="utf-8") as b:
                                        b.write("0.0")
                                with open("banked_cash.txt", "r", encoding="utf-8") as b:
                                    current_banked = float(b.read().strip() or 0.0)
                            except Exception:
                                current_banked = 0.0

                            current_banked += total_pnl
                            try:
                                with open("banked_cash.txt", "w", encoding="utf-8") as b:
                                    b.write(str(round(current_banked, 2)))
                                print(f"💰 Banked ${total_pnl:.2f} from {sym}. Total banked: ${current_banked:.2f}")
                            except Exception as e:
                                print(f"⚠️ Could not update banked cash: {e}")
                        else:
                            print(f"📉 Logged loss of ${total_pnl:.2f} for {sym}")

                        # Remove from portfolio and persist
                        port_df = port_df[port_df['Symbol'] != sym]
                        port_df.to_csv(PORTFOLIO, index=False)

                    except Exception as e:
                        print(f"⚠️ Could not trim {sym}: {e}")
        except Exception as e:
            print(f"❌ Could not fetch positions for trimming: {e}")


        # === BOT-CENTRIC Daily Profit Banking (robust) ===
        try:
            # load banked cash safely
            banked_file = "banked_cash.txt"
            if os.path.exists(banked_file):
                with open(banked_file, "r") as f:
                    try:
                        banked_cash = float(f.read().strip())
                    except:
                        banked_cash = 0.0
            else:
                banked_cash = 0.0

            # get current positions from Alpaca (map symbol -> position) for fallback/live prices
            try:
                positions = api.get_all_positions()
                positions_map = {p.symbol: p for p in positions}
            except Exception:
                positions_map = {}

            # compute current market value and used (money currently invested)
            current_market_value = 0.0
            used_calc = 0.0

            if not port_df.empty:
                # primary source: PORTFOLIO file (trusted)
                for _, r in port_df.iterrows():
                    sym = r['Symbol']
                    try:
                        qty = float(r['Qty'])
                    except:
                        qty = 0.0
                    try:
                        bp = float(r['Buy_Price'])
                    except:
                        bp = 0.0

                    # prefer live price from Alpaca position if available, else query last trade
                    if sym in positions_map:
                        live_price = float(positions_map[sym].current_price)
                    else:
                        live_price = get_current_price(sym) or 0.0

                    current_market_value += live_price * qty
                    used_calc += bp * qty

            else:
                # fallback: rebuild market value from Alpaca positions (if PORTFOLIO got out-of-sync)
                for sym, p in positions_map.items():
                    try:
                        qty = float(p.qty)
                        live_price = float(p.current_price)
                        # use avg_entry_price if available to compute used/cost basis
                        try:
                            entry = float(p.avg_entry_price)
                        except:
                            entry = live_price
                        current_market_value += live_price * qty
                        used_calc += entry * qty
                    except Exception:
                        continue

            used = float(used_calc)
            avail = max(0.0, MAX_BUDGET - used)

            # Bot equity defined as realized banked cash + unrealized market value
            bot_equity = banked_cash + current_market_value
            profit_today = bot_equity - MAX_BUDGET

            print(
                f"💹 Bot Equity: ${bot_equity:.2f} | MarketValue: ${current_market_value:.2f} | Banked: ${banked_cash:.2f} | Profit: ${profit_today:.2f} | Used: ${used:.2f} | Avail: ${avail:.2f}")

            # Update peak and check drawdown
            try:
                update_equity_peak(bot_equity)
                defensive_mode = check_drawdown_mode(bot_equity)
            except:
                defensive_mode = False

            if defensive_mode:
                print(f"⚠️ Defensive mode ON — drawdown exceeded {DRAW_THRESHOLD * 100:.1f}%")
                # reduce Kelly aggressiveness OR pause buys
                KELLY_ALPHA = 0.10  # override when defensive
            else:
                KELLY_ALPHA = 0.25  # normal

            # run banking only if profit target met
            if profit_today >= DAILY_PROFIT_TARGET:
                print(
                    f"🎯 Bot daily profit target hit (${profit_today:.2f} ≥ ${DAILY_PROFIT_TARGET:.2f}) → Banking gains")

                # Build sell candidates from port_df (prefer profitable ones)
                # if port_df empty fall back to positions_map
                candidates = []
                if not port_df.empty:
                    for _, r in port_df.iterrows():
                        sym = r['Symbol']
                        qty = float(r['Qty'])
                        bp = float(r['Buy_Price'])
                        if sym in positions_map:
                            live_price = float(positions_map[sym].current_price)
                        else:
                            live_price = get_current_price(sym) or 0.0
                        unrealized = (live_price - bp) * qty
                        candidates.append((sym, qty, live_price, bp, unrealized))
                else:
                    for sym, p in positions_map.items():
                        qty = float(p.qty)
                        live_price = float(p.current_price)
                        bp = float(p.avg_entry_price) if getattr(p, 'avg_entry_price', None) else live_price
                        unrealized = (live_price - bp) * qty
                        candidates.append((sym, qty, live_price, bp, unrealized))

                # sort profitable candidates by unrealized profit (desc)
                profitable = sorted([c for c in candidates if c[4] > 0], key=lambda x: x[4], reverse=True)

                banked_now = 0.0
                for sym, qty, live_price, bp, unrealized in profitable:
                    if banked_now >= DAILY_PROFIT_TARGET:
                        break
                    safe_sell(sym, qty)

                    realized = round((live_price - bp) * qty, 2)
                    banked_now += max(0.0, realized)

                    # update port_df and used/avail
                    if sym in port_df['Symbol'].values:
                        port_df = port_df[port_df['Symbol'] != sym]
                        port_df.to_csv(PORTFOLIO, index=False)
                    recalc_used_avail()

                    # update banked file
                    banked_cash += realized
                    with open(banked_file, "w") as f:
                        f.write(str(round(banked_cash, 2)))

                    # log
                    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    with open(TRADES_LOG, 'a') as f:
                        f.write(f"SELL,{sym},{now_str},{live_price},{qty},DailyBanking,{realized}\n")
                    print(
                        f"✅ Banked ${realized:.2f} from {sym}. Banked this run: ${banked_now:.2f} (Total banked: ${banked_cash:.2f})")

                if banked_now <= 0:
                    print("⚠️ No profitable positions available to bank right now.")
        except Exception as e:
            print(f"❗ BOT Daily Banking Check Failed: {e}")

            # === Weekly Profit Banking on Friday Late Night ===
        now = datetime.now()
        if now.strftime('%A') == 'Saturday' and now.time() >= datetime.strptime("00:30", "%H:%M").time():
                print("🏦 Weekly profit banking window triggered")
                try:
                    for _, entry in port_df.iterrows():
                        sym = entry['Symbol']
                        try:
                            # Get all current positions only once
                            all_positions = {p.symbol: p for p in api.get_all_positions()}

                            if sym not in all_positions:
                                print(f"⚠️ {sym} not found in current positions, skipping banking.")
                                continue

                            price = get_current_price(sym)
                            bp = float(entry['Buy_Price'])
                            live_qty = float(all_positions[sym].qty)
                            qty = min(entry['Qty'], live_qty)
                            qty = round(qty, 9)

                            gain = price - bp
                            if gain <= 0:
                                continue  # Skip non-profitable positions

                            sale_value = qty * price
                            principal = qty * bp
                            net_gain = sale_value - principal

                            # Sell the position (modern alpaca-py syntax)
                            safe_sell(sym, qty)

                            print(
                                f"✅ Sold {sym} at ${price:.2f} | Principal: ${principal:.2f} | Profit: ${net_gain:.2f}")

                            # Update portfolio and bank
                            used -= principal
                            avail = max(0.0, MAX_BUDGET - used)
                            port_df = port_df[port_df['Symbol'] != sym]
                            port_df.to_csv(PORTFOLIO, index=False)

                            # Load current banked
                            if not os.path.exists("banked_cash.txt"):
                                with open("banked_cash.txt", "w") as f:
                                    f.write("0.0")

                            with open("banked_cash.txt", "r") as f:
                                current_banked = float(f.read().strip())

                            current_banked += net_gain
                            with open("banked_cash.txt", "w") as f:
                                f.write(str(round(current_banked, 2)))

                            print(f"💰 Banked ${net_gain:.2f}. Total banked: ${current_banked:.2f}")

                            # === NEW: Update banking_status.txt ===
                            bot_equity = current_banked + float(sum(
                                float(p.market_value) for p in api.get_all_positions()
                            ))
                            with open("banking_status.txt", "w") as f:
                                f.write(f"{now.strftime('%Y-%m-%d')},True,{bot_equity:.2f}")

                        except Exception as e:
                            print(f"⚠️ Could not bank {sym}: {e}")

                except Exception as e:
                    print(f"❗ Weekly realized banking failed: {e}")

                ## === SECTION 4.6: BUY LOOP ===
        # === BEAR REGIME CHECK: Skip normal buys, use Relative Strength strategy instead ===
        is_bearish_regime = regime in ['BEAR', 'CRASH', 'Correction', 'NEUTRAL']
        if is_bearish_regime:
            print(f"🐻 BEAR REGIME DETECTED ({regime}): Skipping normal buy loop. Using Relative Strength Strategy exclusively.")
        
        if not top_buy_candidates.empty and not is_bearish_regime:
            dynamic_cap = min(MAX_PER_TRADE, avail * 0.15)
            per_stock_limit = min(MAX_PER_TRADE, avail * 0.20)
            MIN_BUY_AMOUNT = 25

            # Risk / sizing / Kelly / vol-scaling params (tune in backtest)
            BASE_KELLY_ALPHA = 0.25  # normal fractional Kelly multiplier
            DEFENSIVE_KELLY_ALPHA = 0.10  # reduced when drawdown guard fires
            RISK_PER_TRADE_PCT = 0.005  # risk per trade as fraction of equity (0.5%)
            STOP_ATR_MULT = STOP_ATR_MULT   # stop = STOP_ATR_MULT * ATR_14 / price
            TARGET_WEEKLY_VOL = 0.06  # target weekly vol (6% example)
            SLIPPAGE_BPS = 0.001  # 0.1% slippage assumption for cost checks
            DRAW_THRESHOLD = 0.12  # 12% drawdown to enter defensive mode
            PEAK_FILE = "equity_peak.txt"


            # Helper: read/update peak equity for drawdown guard
            def read_equity_peak():
                try:
                    if os.path.exists(PEAK_FILE):
                        with open(PEAK_FILE, "r") as f:
                            return float(f.read().strip() or 0.0)
                except:
                    pass
                return 0.0


            def write_equity_peak(val):
                try:
                    with open(PEAK_FILE, "w") as f:
                        f.write(str(round(val, 2)))
                except:
                    pass


            # compute conservative "equity": banked + market value + avail
            try:
                with open("banked_cash.txt", "r") as b:
                    banked = float(b.read().strip() or 0.0)
            except:
                banked = 0.0

            current_market_value = 0.0
            try:
                if os.path.exists(PORTFOLIO):
                    tmp_pf = pd.read_csv(PORTFOLIO)
                    for _, r in tmp_pf.iterrows():
                        s = r['Symbol']
                        q = float(r.get('Qty', 0.0))
                        try:
                            p = float(ind_df.loc[ind_df['Symbol'] == s, 'Price'].iloc[0])
                        except:
                            p = get_current_price(s) or 0.0
                        current_market_value += q * p
            except Exception as e:
                print(f"⚠️ Could not compute current_market_value: {e}")

            equity = banked + current_market_value + avail

            # drawdown guard: update peak and set defensive flag
            # --- INSERT: robust tiered drawdown handling (replaces old block) ---
            try:
                # get equity and peak in a safe, consistent way
                # Define get_equity_and_peak inline if not already defined
                def get_equity_and_peak(api, port_df, cash_available):
                    """Calculate current equity (banked + market value) and read peak."""
                    try:
                        banked = 0.0
                        if os.path.exists("banked_cash.txt"):
                            with open("banked_cash.txt", "r") as f:
                                banked = float(f.read().strip() or 0.0)
                    except Exception:
                        banked = 0.0
                    market_value = 0.0
                    try:
                        if api:
                            acct = api.get_account()
                            market_value = float(acct.long_market_value)
                    except Exception:
                        if port_df is not None and not port_df.empty:
                            for _, r in port_df.iterrows():
                                qty = float(r.get('Qty', 0))
                                bp = float(r.get('Buy_Price', 0))
                                market_value += qty * bp
                    equity = banked + market_value + (cash_available or 0.0)
                    peak = 0.0
                    try:
                        if os.path.exists("equity_peak.txt"):
                            with open("equity_peak.txt", "r") as f:
                                peak = float(f.read().strip() or 0.0)
                    except Exception:
                        peak = equity
                    return equity, max(peak, equity)
                try:
                    equity, peak_val = get_equity_and_peak(api=globals().get('api', None),
                                                           port_df=port_df if 'port_df' in globals() else None,
                                                           cash_available=globals().get('avail', None))
                except Exception:
                    # fallback to existing globals if helper missing
                    equity = float(globals().get('equity', 0.0))
                    try:
                        peak_val = read_equity_peak() or float(globals().get('equity_peak', equity))
                    except Exception:
                        peak_val = float(globals().get('equity_peak', equity))

                # update stored peak if current equity exceeds it
                try:
                    if equity > (peak_val or 0.0):
                        write_equity_peak(equity)
                        peak_val = float(equity)
                except Exception:
                    # non-fatal if write fails
                    pass

                # call drawdown tier logic safely
                try:
                    # use your pre-defined draw thresholds, fallback defaults if not present
                    draw_caution = globals().get('DRAW_CAUTION', 0.05)
                    draw_defensive = globals().get('DRAW_DEFENSIVE', 0.10)
                    draw_pause = globals().get('DRAW_PAUSE', 0.20)

                    tier, multipliers = apply_drawdown_tiers(float(equity), float(peak_val),
                                                             draw_caution=draw_caution,
                                                             draw_defensive=draw_defensive,
                                                             draw_pause=draw_pause)
                except Exception as e:
                    print(f"⚠️ apply_drawdown_tiers() failed inside tier block: {e}")
                    tier = 'NORMAL'
                    multipliers = {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0,
                                   'min_buy_amount_mult': 1.0, 'cash_buffer': 0.0}

                # === MARKET DROP PAUSE OVERRIDE ===
                # If intraday market drop exceeds MARKET_DROP_PAUSE_THRESHOLD, force PAUSE tier
                try:
                    market_drop_pause_threshold = globals().get('MARKET_DROP_PAUSE_THRESHOLD', -0.005)  # 0.5%
                    intraday_drop_val = globals().get('_last_intraday_drop', 0.0)
                    if intraday_drop_val < market_drop_pause_threshold:
                        print(f"🛑 MARKET DROP PAUSE: Intraday drop {intraday_drop_val:.2%} exceeds {market_drop_pause_threshold:.2%} → forcing PAUSE tier")
                        tier = 'PAUSE'
                        multipliers = {'risk_pct_mult': 0.0, 'max_per_trade_mult': 0.0, 'min_buy_amount_mult': 1e9, 'cash_buffer': 1.0}
                except Exception as e:
                    print(f"⚠️ Market drop pause check failed: {e}")
                # === END MARKET DROP PAUSE OVERRIDE ===

                # safe base defaults (if your globals are not set)
                BASE_KELLY_ALPHA = globals().get('BASE_KELLY_ALPHA', globals().get('KELLY_ALPHA', 0.25))
                DEFENSIVE_KELLY_ALPHA = globals().get('DEFENSIVE_KELLY_ALPHA', 0.12)
                base_risk_pct = float(
                    globals().get('BASE_RISK_PER_TRADE_PCT', globals().get('RISK_PER_TRADE_PCT', 0.005)))

                # use canonical default if missing
                current_max_per_trade = int(globals().get('MAX_PER_TRADE', DEFAULT_MAX_PER_TRADE))

                # compute drawdown percentage safely
                try:
                    draw_pct = ((peak_val - equity) / peak_val) if (peak_val and peak_val > 0) else 0.0
                except Exception:
                    draw_pct = 0.0

                # choose action per tier
                if tier == 'NORMAL':
                    KELLY_ALPHA = float(BASE_KELLY_ALPHA)
                    RISK_PER_TRADE_PCT = float(base_risk_pct)
                    MAX_PER_TRADE = int(current_max_per_trade)
                elif tier == 'CAUTION':
                    KELLY_ALPHA = max(float(BASE_KELLY_ALPHA) * 0.8, 0.01)
                    RISK_PER_TRADE_PCT = float(base_risk_pct) * float(multipliers.get('risk_pct_mult', 0.5))
                    MAX_PER_TRADE = max(1,
                                        int(current_max_per_trade * float(multipliers.get('max_per_trade_mult', 0.5))))
                    MIN_BUY_AMOUNT = max(int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT)),
                                         int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT) * float(
                                             multipliers.get('min_buy_amount_mult', 1.0))))
                elif tier == 'DEFENSIVE':
                    KELLY_ALPHA = float(DEFENSIVE_KELLY_ALPHA)
                    RISK_PER_TRADE_PCT = float(base_risk_pct) * float(multipliers.get('risk_pct_mult', 0.2))
                    # use a conservative MAX_PER_TRADE (e.g., min 20) in defensive
                    MAX_PER_TRADE = max(20,
                                        int(current_max_per_trade * float(multipliers.get('max_per_trade_mult', 0.2))))
                    MIN_BUY_AMOUNT = max(int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT)),
                                         int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT) * float(
                                             multipliers.get('min_buy_amount_mult', 1.0))))
                else:  # PAUSE (or unknown)
                    KELLY_ALPHA = 0.0
                    RISK_PER_TRADE_PCT = 0.0
                    MAX_PER_TRADE = 0
                    # optionally raise MIN_BUY_AMOUNT to a very large value to block buys
                    MIN_BUY_AMOUNT = int(1e9)

                # persist chosen values into globals for downstream code that expects them
                globals()['KELLY_ALPHA'] = float(KELLY_ALPHA)
                globals()['RISK_PER_TRADE_PCT'] = float(RISK_PER_TRADE_PCT)
                globals()['MAX_PER_TRADE'] = int(MAX_PER_TRADE)
                # MIN_BUY_AMOUNT may or may not exist globally — set it if we changed it
                if 'MIN_BUY_AMOUNT' in globals() or 'MIN_BUY_AMOUNT' not in globals():
                    globals()['MIN_BUY_AMOUNT'] = int(globals().get('MIN_BUY_AMOUNT', 25))

                # show informative message
                print(
                    f"🔐 Drawdown tier: {tier} | multipliers: {multipliers} | draw_pct={draw_pct:.3f} | KELLY_ALPHA={KELLY_ALPHA:.3f} | RISK%={RISK_PER_TRADE_PCT:.5f} | MAX_PER_TRADE=${MAX_PER_TRADE}")
            except Exception as e:
                print(f"⚠️ Drawdown tiering failed (outer): {e}")
                # safe fallback
                globals()['KELLY_ALPHA'] = float(globals().get('BASE_KELLY_ALPHA', 0.25))
                globals()['RISK_PER_TRADE_PCT'] = float(globals().get('BASE_RISK_PER_TRADE_PCT', 0.005))
                globals()['MAX_PER_TRADE'] = int(globals().get('MAX_PER_TRADE', 50))
            # --- END INSERT ---

            # baseline score-based allocation (use the chosen score_col)
            if len(top_buy_candidates) == 0:
                print("⚠️ No candidates after filtering.")
            else:
                # ensure column exists
                if score_col not in top_buy_candidates.columns:
                    top_buy_candidates['Total_Score'] = top_buy_candidates.get('Total_Score', 0.0)
                    score_col_local = 'Total_Score'
                else:
                    score_col_local = score_col

                total_score = top_buy_candidates[score_col_local].sum()
                if total_score <= 0:
                    print("⚠️ Total score is 0. Skipping allocation.")
                else:
                    top_buy_candidates['Budget_Weight'] = top_buy_candidates[score_col_local] / total_score
                    top_buy_candidates['Alloc'] = top_buy_candidates['Budget_Weight'] * avail
                    top_buy_candidates['Alloc'] = top_buy_candidates['Alloc'].apply(
                        lambda x: max(local_MIN_BUY_AMOUNT, min(x, per_stock_limit))
                    )

                # ---------- PREP: renormalize MVO weights across the current buy candidate subset ----------
                # Use the mvo_map loaded earlier (mvo_map = {symbol: weight})
                # If mvo_map missing some symbols, fallback to uniform weights across the subset.

                try:
                    cand_symbols = top_buy_candidates['Symbol'].astype(str).tolist()
                except Exception:
                    cand_symbols = []

                # Use available cash for the cap calculation (use 'avail' or choose another metric)
                equity_for_caps = float(globals().get('avail', MAX_BUDGET))  # prefer 'avail' (cash left)

                if cand_symbols:
                    # Collect raw MVO weights for this subset
                    mvo_raw = np.array([mvo_map.get(s, 0.0) for s in cand_symbols], dtype=float)

                    # If all zeros (MVO didn't include these symbols), fallback to uniform
                    if mvo_raw.sum() <= 1e-9:
                        mvo_subset_ws = np.ones(len(mvo_raw)) / len(mvo_raw)
                        mvo_note = "uniform/fallback"
                    else:
                        # normalize weights across subset
                        mvo_subset_ws = mvo_raw / mvo_raw.sum()
                        mvo_note = "normalized-from-mvo_map"

                    # map symbol -> renormalized weight
                    mvo_subset_map = dict(zip(cand_symbols, mvo_subset_ws))

                    # diagnostic print (optional)
                    print(
                        f"[MVO-RENORM] mode={mvo_note} | sum={(mvo_subset_ws.sum()):.6f} | equity_for_caps=${equity_for_caps:.2f}")
                else:
                    mvo_subset_map = {}
                # --------------------------------------------------------------------

                # iterate candidates and apply Kelly cap, vol scaling, ATR risk sizing, slippage buffer
                for _, row in top_buy_candidates.iterrows():
                    sym = row['Symbol']
                    print(f"🔎 Evaluating Buy: {sym}")

                    # small pacing
                    try:
                        time.sleep(0.15)
                    except Exception:
                        pass

                    # fetch current price (Alpaca preferred, fallback to yfinance)
                    try:
                        price = None
                        try:
                            price = float(api.get_latest_trade(sym)._raw['p'])
                        except Exception:
                            # fallback to reading last price from ind_df if available
                            price = float(ind_df.loc[ind_df['Symbol'] == sym, 'Price'].iloc[0])
                    except Exception as e:
                        print(f"⚠️ Skipping {sym}: cannot get price ({e})")
                        continue

                    # tradability check
                    if not is_tradable_and_fractionable(sym, api):
                        print(f"🚫 Skipping {sym}: Not tradable or not fractionable.")
                        continue

                    # ---------- chosen strategy & score for logging ----------
                    try:
                        # prefer BuyUp in bull regime when available (we set alias Total_Score earlier)
                        if regime == 'BULL' and TOTAL_SCORE_BUYUP_COL in row.index:
                            chosen_score = float(row.get(TOTAL_SCORE_BUYUP_COL, row.get('Total_Score', 0.0)))
                            chosen_strategy = 'BUYUP'
                        else:
                            chosen_score = float(row.get(TOTAL_SCORE_ML_COL, row.get('Total_Score', 0.0)))
                            chosen_strategy = 'ML'
                    except Exception:
                        chosen_score = float(row.get('Total_Score', 0.0))
                        chosen_strategy = 'ML'

                    # ---------- ATR fetch ----------
                    try:
                        atr = float(ind_df.loc[ind_df['Symbol'] == sym, 'ATR_14'].iloc[0])
                    except Exception:
                        atr = float(row.get('ATR_14', 0.0)) if 'ATR_14' in row else 0.0

                    # ---------- compute stops ----------
                    STOP_ATR_MULT_local = globals().get('STOP_ATR_MULT', 1.5)
                    initial_stop = compute_initial_stop(price, atr, stop_atr_mult=STOP_ATR_MULT_local,
                                                        min_stop_pct=MIN_STOP_PCT, max_stop_pct=MAX_STOP_PCT)
                    trailing_level = compute_trailing_level(price, atr, trailing_atr_mult=TRAILING_ATR_MULT)

                    # ---------- risk budget ----------
                    try:
                        equity_local = float(equity)
                    except Exception:
                        equity_local = float(globals().get('avail', 0.0) + globals().get('banked', 0.0))

                    base_risk_pct = float(globals().get('RISK_PER_TRADE_PCT', 0.005))  # default 0.5%
                    kelly_alpha = float(globals().get('KELLY_ALPHA', 1.0))
                    tier_mult_local = tier_mult if 'tier_mult' in globals() else tier_mult if 'tier_mult' in locals() else {
                        'risk_pct_mult': 1.0}
                    risk_pct_effective = base_risk_pct * float(tier_mult_local.get('risk_pct_mult', 1.0)) * float(
                        kelly_alpha)
                    dollar_risk = max(0.0, equity_local * risk_pct_effective)

                    # ---------- compute stop amount (absolute $) ----------
                    stop_amount = price - initial_stop
                    # ensure a sane minimum stop (1% of price)
                    min_stop_amt = max(0.01 * price, 0.01)
                    stop_amount = max(stop_amount, min_stop_amt)

                    # ---------- planned shares from risk sizing ----------
                    planned_shares = int(math.floor(dollar_risk / stop_amount)) if (
                                stop_amount > 0 and dollar_risk > 0) else 0

                    # ---------- apply caps by per_stock_limit / local_MAX_PER_TRADE / avail ----------
                    # compute per-stock share caps by dollar/value (use fractional shares)
                    max_shares_by_value = round(
                        min(local_MAX_PER_TRADE, avail * 0.5) / price, 4) if price > 0 else 0.0
                    per_stock_shares_cap = max_shares_by_value
                    if per_stock_shares_cap < planned_shares:
                        planned_shares = per_stock_shares_cap

                    # ensure MIN_BUY_AMOUNT is respected
                    local_MIN_BUY = float(
                        local_MIN_BUY_AMOUNT) if 'local_MIN_BUY_AMOUNT' in globals() or 'local_MIN_BUY_AMOUNT' in locals() else float(
                        globals().get('MIN_BUY_AMOUNT', 25))
                    planned_order_value = planned_shares * price
                    
                    # If cap is 0 or too low but we have buying power, default to MIN_BUY_AMOUNT
                    if per_stock_shares_cap <= 0 or planned_order_value < local_MIN_BUY:
                        # Check if we have enough buying power for MIN_BUY_AMOUNT
                        try:
                            acct = api.get_account()
                            buying_power = float(acct.buying_power)
                        except Exception:
                            buying_power = avail
                        
                        if buying_power >= local_MIN_BUY and price > 0:
                            # Buy MIN_BUY_AMOUNT worth of fractional shares
                            min_shares_needed = round(local_MIN_BUY / price, 4)
                            planned_shares = min_shares_needed
                            planned_order_value = planned_shares * price
                            print(f"  [MIN_BUY] using MIN_BUY_AMOUNT ${local_MIN_BUY}: {min_shares_needed:.4f} shares of {sym}")
                        else:
                            print(
                                f"  → Skipping {sym}: insufficient buying power (${buying_power:.2f}) for MIN_BUY_AMOUNT (${local_MIN_BUY}).")
                            top_buy_candidates.loc[
                                top_buy_candidates['Symbol'] == sym, 'Size_Skip_Reason'] = 'Insufficient buying power'
                            continue

                    # final guard: if zero or insufficient cash
                    if planned_shares <= 0 or planned_order_value > avail:
                        print(
                            f"  → Skipping {sym}: planned_shares {planned_shares} <=0 or order ${planned_order_value:.2f} > avail ${avail:.2f}.")
                        top_buy_candidates.loc[
                            top_buy_candidates['Symbol'] == sym, 'Size_Skip_Reason'] = 'ZeroSharesOrInsufficientCash'
                        continue

                    # ---------- Write sizing & stop info into DF ----------
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Initial_Stop'] = round(initial_stop, 4)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Trailing_Level'] = round(
                        trailing_level, 4)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Planned_Shares'] = int(planned_shares)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Planned_OrderValue'] = round(
                        planned_shares * price, 2)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Dollar_Risk'] = round(dollar_risk, 4)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Stop_Amount'] = round(stop_amount, 4)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Chosen_Strategy'] = chosen_strategy
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Chosen_Score'] = round(chosen_score, 4)

                    print(
                        f"   -> Price {price:.2f} | ATR {atr:.4f} | InitStop {initial_stop:.2f} | Trail {trailing_level:.2f} | Shares {planned_shares} | Order ${planned_shares * price:.2f} | Risk ${dollar_risk:.4f}")

                    # ---------- Place order (respect DRY_RUN) ----------
                    DRY_RUN = globals().get('DRY_RUN', False)  # default True until you explicitly set False
                    if DRY_RUN:
                        print(
                            f"   (DRY_RUN) Would place order: BUY {planned_shares} {sym} (~${planned_shares * price:.2f}) with initial stop at ${initial_stop:.2f}")
                        # continue to next candidate without actually placing an order
                        continue

                    # NOTE: Order will be placed after final sizing calculations below
                    # This first pass is just for validation and logging

                    # ---------- Fetch ATR (fall back to DF row) ----------
                    try:
                        atr = float(ind_df.loc[ind_df['Symbol'] == sym, 'ATR_14'].iloc[0])
                    except Exception:
                        atr = float(row.get('ATR_14', 0.0)) if 'ATR_14' in row else 0.0

                    # ---------- Compute ATR-based initial stop & trailing level ----------
                    STOP_ATR_MULT_local = globals().get('STOP_ATR_MULT', 1.5)
                    initial_stop = compute_initial_stop(price, atr,
                                                        stop_atr_mult=STOP_ATR_MULT_local,
                                                        min_stop_pct=MIN_STOP_PCT, max_stop_pct=MAX_STOP_PCT)
                    trailing_level = compute_trailing_level(price, atr, trailing_atr_mult=TRAILING_ATR_MULT)

                    # ---------- Determine available risk budget for this trade ----------
                    # get tier multipliers if set earlier; fallback to neutral multipliers
                    try:
                        tier_mult
                    except NameError:
                        tier_mult = {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0, 'min_buy_amount_mult': 1.0,
                                     'cash_buffer': 0.0}

                    # equity fallback
                    try:
                        equity_local = float(equity)
                    except Exception:
                        equity_local = float(globals().get('avail', 0.0) + globals().get('banked', 0.0))

                    # -------------------------------------------------------------------------------
                    # RESTORED: Allocation Calculation (Kelly + Vol Sizing + MVO Cap)
                    # -------------------------------------------------------------------------------
                    # read mu/sigma from ind_df (daily) — fallbacks to zero if missing
                    try:
                        mu_daily = float(ind_df.loc[ind_df['Symbol'] == sym, 'Mu_21d'].iloc[0])
                    except Exception:
                        mu_daily = 0.0
                    try:
                        sigma_daily = float(ind_df.loc[ind_df['Symbol'] == sym, 'Sigma_21d'].iloc[0])
                    except Exception:
                        sigma_daily = 0.0

                    # convert to weekly units (5 trading days)
                    mu_week = mu_daily * 5.0
                    sigma_week = sigma_daily * (5.0 ** 0.5) if sigma_daily > 0 else 0.0

                    # continuous Kelly (weekly) — conservative fractional Kelly
                    f_star = 0.0
                    if sigma_week > 0:
                        f_star = (mu_week) / (sigma_week ** 2)  # risk-free omitted for conservative estimate
                    kelly_f = max(0.0, KELLY_ALPHA * f_star)

                    # baseline allocation from score
                    alloc_score = float(row.get('Alloc', 0.0))

                    # Kelly dollar cap (only if positive); otherwise use score alloc
                    alloc_kelly = kelly_f * equity if kelly_f > 0 else 0.0
                    alloc = min(alloc_score, alloc_kelly)

                    # volatility-scaling: scale allocation so that expected vol ~ target
                    realized_week_vol = sigma_week if sigma_week > 0 else 0.0001
                    vol_scale = TARGET_WEEKLY_VOL / realized_week_vol
                    vol_scale = max(0.5, min(vol_scale, 2.0))
                    alloc *= vol_scale

                    # ---------- SAFE MVO-CAP ----------
                    MAX_PORTFOLIO_EXPOSURE = globals().get('MAX_PORTFOLIO_EXPOSURE', 0.60)
                    mvo_w = None
                    if 'mvo_subset_map' in locals() and isinstance(mvo_subset_map, dict):
                        mvo_w = mvo_subset_map.get(sym, None)
                    if mvo_w is None:
                        if isinstance(mvo_map, dict):
                             mvo_w = mvo_map.get(sym, 0.0)
                        else:
                             mvo_w = 0.0
                    
                    if mvo_w <= 0:
                        try:
                            mvo_w = 1.0 / max(1, len(top_buy_candidates))
                        except Exception:
                            mvo_w = 0.1

                    mvo_cap = mvo_w * MAX_PORTFOLIO_EXPOSURE * float(globals().get('equity_for_caps', equity))
                    
                    if mvo_cap >= MIN_BUY_AMOUNT:
                        alloc = min(alloc, mvo_cap)

                    # IRON SHELL: Enforce global concentration limit (e.g. 6%)
                    conc_cap = MAX_POS_CONCENTRATION * float(globals().get('equity_for_caps', equity))
                    if conc_cap >= MIN_BUY_AMOUNT:
                         alloc = min(alloc, conc_cap)
                    
                    # -------------------------------------------------------------------------------
                    # SIMPLIFIED STRICT ALLOCATION LOGIC (Fractional Support)
                    # -------------------------------------------------------------------------------
                    
                    # 1. Determine local constraints
                    local_MIN = float(globals().get('MIN_BUY_AMOUNT', 25.0))
                    local_MAX = float(globals().get('MAX_PER_TRADE', 300.0))
                    local_MAX_SHARES = float(globals().get('MAX_SHARES_PER_STOCK', 5))  # STRICT SHARE LIMIT
                    local_MAX_BUDGET = float(globals().get('MAX_BUDGET', 3000.0))  # STRICT BUDGET LIMIT
                    
                    # 2. Start with MVO-adjusted allocation 'alloc'
                    target_dollars = float(alloc)
                    
                    # 3. Enforce Floor (MIN_BUY_AMOUNT)
                    # If model wants less than $25, force it to $25 (or $0 if you prefer to skip, but user asked for usage)
                    if target_dollars < local_MIN:
                        # print(f"  [ALLOC] bumping {sym} ${target_dollars:.2f} to min ${local_MIN:.2f}")
                        target_dollars = local_MIN
                        
                    # 4. Enforce Cap (MAX_PER_TRADE)
                    if target_dollars > local_MAX:
                        # print(f"  [ALLOC] capping {sym} ${target_dollars:.2f} to max ${local_MAX:.2f}")
                        target_dollars = local_MAX
                        
                    # 5. Check Cash Availability (Strict)
                    if target_dollars > avail:
                        # Try to buy what we can afford with fractional shares
                        if avail >= local_MIN:
                            target_dollars = avail
                            print(f"  [ALLOC] adjusting {sym} to available cash ${avail:.2f}")
                        else:
                            print(f"  → Skipping {sym}: target ${target_dollars:.2f} > available cash ${avail:.2f}")
                            continue
                    
                    # 6. STRICT MAX_BUDGET CHECK: Ensure total used + new order doesn't exceed MAX_BUDGET
                    if used + target_dollars > local_MAX_BUDGET:
                        remaining_budget = local_MAX_BUDGET - used
                        if remaining_budget >= local_MIN:
                            target_dollars = remaining_budget
                            print(f"  [BUDGET] capping {sym} to remaining budget ${remaining_budget:.2f}")
                        else:
                            print(f"  🚫 Skipping {sym}: would exceed MAX_BUDGET (${local_MAX_BUDGET}). Used: ${used:.2f}")
                            continue
                        
                    # 7. Calculate fractional shares
                    if price > 0:
                        qty = round(target_dollars / price, 4)
                    else:
                        qty = 0
                    
                    # 8. STRICT MAX_SHARES_PER_STOCK ENFORCEMENT
                    if qty > local_MAX_SHARES:
                        qty = local_MAX_SHARES
                        target_dollars = qty * price
                        print(f"  [SHARES] capping {sym} to MAX_SHARES_PER_STOCK ({local_MAX_SHARES})")
                        
                    if qty <= 0:
                        print(f"  → Skipping {sym}: qty {qty} <= 0")
                        continue
                        
                    planned_shares = qty
                    planned_order_value = qty * price
                    stop_amount = 0 # Recalculated below if needed, or largely irrelevant for pure fractional sizing
                    dollar_risk = 0 # Recalculated below
                    
                    print(f"   [ALLOC FINAL] {sym}: ${planned_order_value:.2f} ({planned_shares:.4f} shares) | Min ${local_MIN} | Max ${local_MAX} | MaxShares {local_MAX_SHARES}")
                    
                    # Recalculate risk metrics for logging
                    dollar_risk = planned_order_value * 0.05 # placeholder risk calc if not using stop
                    
                    # Define qty_by_alloc for downstream checks (legacy compatibility)
                    try:
                        qty_by_alloc = Decimal(str(planned_shares))
                    except:
                        qty_by_alloc = Decimal("0.0")

                    # -------------------------------------------------------------------------------

                    # final qty: enforce MAX_SHARES_PER_STOCK strictly
                    final_qty = min(float(qty_by_alloc), float(local_MAX_SHARES))
                    
                    # Verify order value doesn't exceed budget
                    final_order_value = final_qty * price
                    if used + final_order_value > local_MAX_BUDGET:
                        print(f"  🚫 Final check: Skipping {sym}: order ${final_order_value:.2f} would exceed MAX_BUDGET")
                        continue

                    if final_qty < 0.01 or final_qty <= 0:
                        print(f"❌ Skipping {sym}: final_qty too small ({final_qty}) after sizing checks.")
                        continue
                    
                    # Pre-check: verify Alpaca buying power before order
                    try:
                        acct = api.get_account()
                        buying_power = float(acct.buying_power)
                        order_cost = final_qty * price * 1.01  # 1% buffer for slippage
                        if buying_power < order_cost:
                            # Try fractional if we have enough for MIN_BUY
                            if buying_power >= local_MIN:
                                final_qty = round(buying_power * 0.98 / price, 4)  # Use 98% of buying power
                                final_qty = min(final_qty, local_MAX_SHARES)  # Still respect share limit
                                if final_qty * price < local_MIN:
                                    print(f"  → Skipping {sym}: insufficient buying power (${buying_power:.2f})")
                                    continue
                                print(f"  [BUYING POWER] adjusted {sym} to {final_qty:.4f} shares (${final_qty * price:.2f})")
                            else:
                                print(f"  → Skipping {sym}: insufficient buying power (${buying_power:.2f} < ${order_cost:.2f})")
                                top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Order_Error'] = 'Insufficient buying power'
                                continue
                    except Exception as bp_err:
                        print(f"⚠️ Could not check buying power for {sym}: {bp_err}")
                        # Continue anyway; order will fail if truly insufficient

                    # effective cost including slippage buffer (buys are a little more expensive)
                    effective_cost = (final_qty * price) * (1.0 + SLIPPAGE_BPS)

                    try:
                        actual_cash = float(api.get_account().cash)
                    except Exception as e:
                        print(f"❌ Could not fetch Alpaca cash: {e}")
                        actual_cash = 0.0

                    # check minimum & budget
                    if round(effective_cost, 2) < MIN_BUY_AMOUNT:
                        print(
                            f"⚠️ Skipping {sym}: Effective cost ${effective_cost:.2f} below minimum ${MIN_BUY_AMOUNT:.2f}")
                        continue

                    if effective_cost > avail or effective_cost > actual_cash:
                        print(
                            f"🚫 Skipping {sym}: Not enough budget. Needed: ${effective_cost:.2f}, Avail (bot): ${avail:.2f}, Alpaca: ${actual_cash:.2f}")
                        continue

                    # attempt to restore banked cash if Alpaca account is low (existing logic)
                    try:
                        if actual_cash < 500:
                            if os.path.exists("banked_cash.txt"):
                                with open("banked_cash.txt", "r") as f:
                                    banked = float(f.read().strip())
                            else:
                                banked = 0.0

                            transfer = min(500 - actual_cash, banked)
                            if transfer > 0:
                                actual_cash += transfer
                                banked -= transfer
                                with open("banked_cash.txt", "w") as f:
                                    f.write(str(round(banked, 2)))
                                print(
                                    f"🔁 Restored ${transfer:.2f} from banked cash. New available cash: ${actual_cash:.2f}")
                    except Exception as e:
                        print(f"⚠️ Error accessing banked funds: {e}")

                    # submit buy (whole shares if >=1, else fractional notional)
                    try:
                        from alpaca.trading.requests import MarketOrderRequest
                        from alpaca.trading.enums import OrderSide, TimeInForce
                        
                        if final_qty >= 1:
                            qty_int = int(final_qty)
                            buy_req = MarketOrderRequest(
                                symbol=sym,
                                qty=qty_int,
                                side=OrderSide.BUY,
                                time_in_force=TimeInForce.GTC
                            )
                            api.submit_order(order_data=buy_req)
                            used_cost = qty_int * price
                            reason = f"Top10 Score={row['Total_Score']} (whole)"
                            qty_submitted = float(qty_int)
                        else:
                            # For fractional shares, use qty directly (Alpaca supports fractional)
                            buy_req = MarketOrderRequest(
                                symbol=sym,
                                qty=round(final_qty, 4),
                                side=OrderSide.BUY,
                                time_in_force=TimeInForce.DAY
                            )
                            api.submit_order(order_data=buy_req)
                            used_cost = final_qty * price
                            reason = f"Top10 Score={row['Total_Score']} (fractional)"
                            qty_submitted = float(final_qty)

                        # Update portfolio with trailing & partial-take metadata for SELL logic
                        new = {
                            'Symbol': sym,
                            'Buy_Date': datetime.today().strftime('%Y-%m-%d'),
                            'Buy_Price': price,
                            'Qty': float(qty_submitted),
                            'Trailing_Stop': round(price * (1 - 0.03), 4),  # initial 3% trailing
                            'Take_Target1': round(price * (1 + 0.07), 4),  # 7% first take
                            'Take_Ratio1': 0.5,
                            'Remaining_Qty': float(qty_submitted)
                        }
                        port_df = pd.concat([port_df, pd.DataFrame([new])], ignore_index=True)
                        port_df.to_csv(PORTFOLIO, index=False)

                        # log with mu/sigma/kelly details
                        with open(TRADES_LOG, 'a', encoding='utf-8') as f:
                            f.write(
                                f"BUY,{sym},{datetime.now().strftime('%Y-%m-%d %H:%M')},{price},{qty_submitted},{reason},{''},{mu_daily:.6f},{sigma_daily:.6f},{f_star:.6f},{alloc:.2f},{kelly_f:.6f}\n")

                        print(
                            f"✅ BUY submitted {sym} qty={qty_submitted} cost=${used_cost:.2f} | alloc=${alloc:.2f} | kelly_f={kelly_f:.6f}")

                        # update bookkeeping
                        used += used_cost
                        avail = max(0.0, MAX_BUDGET - used)
                        if avail < 1.0:
                            break

                    except Exception as e:
                        print(f"❌ Buy error {sym}: {e}")
                        continue

                        # === BUY loop above this...

        # ========================================================
        # 🐻 NEW STRATEGY: BEARISH REGIME SCALP (Relative Strength)
        # ========================================================
        
        # 1. Setup: Get simple dictionary of {Symbol: Price} from the data we just processed
        try:
            current_prices = dict(zip(ind_df['Symbol'], ind_df['Price']))
        except Exception as e:
            print(f"⚠️ Bear strategy: Could not build current_prices dict: {e}")
            current_prices = {}
        
        # 2. Check Regime: Only run this if the market is weak
        # Note: We include 'NEUTRAL' to test it, remove 'NEUTRAL' later to make it strict.
        if current_prices and regime in ['BEAR', 'CRASH', 'Correction', 'NEUTRAL']: 
            # CHECK PAUSE TIER
            if globals().get('tier') == 'PAUSE':
                print(f"🛑 Bear Strategy Skipped: Market in PAUSE tier.")
            else:
                print(f"🐻 Bear/Neutral Regime Detected ({regime})! Checking for Relative Strength...")
            
            # 3. Load Price Snapshot from 1 Hour Ago
            prev_snapshot = load_hourly_bear_snapshot()
            
            if prev_snapshot:
                bear_candidates = []
                print(f"   🔍 Comparing current prices against snapshot of {len(prev_snapshot)} stocks...")

                for sym in current_prices:
                    # A. Skip if we already own this stock (don't double down in a bear market)
                    if sym in port_df['Symbol'].values: 
                        continue
                    
                    # B. Get Prices
                    curr_p = float(current_prices.get(sym, 0))
                    prev_p = float(prev_snapshot.get(sym, 0))
                    
                    if curr_p > 0 and prev_p > 0:
                        # C. Calculate Growth
                        pct_change = ((curr_p - prev_p) / prev_p) * 100.0
                        
                        # === THE TRIGGER: Growing > 0.2% while market is red ===
                        if pct_change > 0.2: 
                            
                            # === RISK PROOFING FILTERS ===
                            # Fetch indicators from the main dataframe
                            row = ind_df[ind_df['Symbol'] == sym]
                            if row.empty: 
                                continue
                            row = row.iloc[-1]
                            data_date = row.get('Date', 'N/A')
                            # print(f"   🔍 Info: Using indicators from {data_date} for {sym}")

                            # FILTER: High Quality Score
                            # Assume Total_Score is 0-100; if it's 0-1 adapt to 0.60
                            score_val = float(row.get('Total_Score', 0.0))
                            
                            # Normalize to 0-100 scale if it looks like 0-1 (e.g. <= 2.0)
                            if score_val <= 2.0:
                                final_score = score_val * 100.0
                            else:
                                final_score = score_val
                                
                            if final_score < 60:
                                 print(f"   ⏭️ Skip {sym}: Score {final_score:.1f} too low (<60) [Data: {data_date}]")
                                 continue

                            # FILTER: Low Beta (Defensive)
                            # Default to SKIP if Beta is missing/invalid to be safe
                            try:
                                beta_val = float(row.get('Beta', 999.0)) # default high to fail check
                            except:
                                beta_val = 999.0
                            
                            # If beta column missing entirely or NaN, we skip
                            if pd.isna(beta_val) or beta_val >= 0.85:
                                 print(f"   ⏭️ Skip {sym}: Beta {beta_val} too high (>=0.85) or missing")
                                 continue
                            
                            # Get RSI (fallback to 50 if not available)
                            rsi = 50.0
                            for rsi_col in ['RSI_14', 'RSI', 'rsi_14', 'rsi']:
                                if rsi_col in row.index:
                                    try:
                                        rsi = float(row.get(rsi_col, 50))
                                        break
                                    except:
                                        pass
                            
                            # Get SMA_20 (fallback to current price if not available)
                            sma20 = curr_p
                            for sma_col in ['SMA_20', 'sma_20', 'SMA20', 'MA_20']:
                                if sma_col in row.index:
                                    try:
                                        sma20 = float(row.get(sma_col, curr_p))
                                        if sma20 > 0:
                                            break
                                    except:
                                        pass
                            
                            # RISK 1: RSI Ceiling (Don't buy the top)
                            if rsi > 70: 
                                print(f"   ⏭️ Skip {sym}: Rose {pct_change:.2f}% but RSI is {rsi:.0f} (Overbought)")
                                continue
                                
                            # RISK 2: Trend Check (Don't buy a dead cat bounce)
                            # Price must be above the 20-day moving average to confirm a real trend
                            # Skip this check if SMA_20 is not available (sma20 == curr_p)
                            if sma20 != curr_p and curr_p < sma20:
                                print(f"   ⏭️ Skip {sym}: Rose {pct_change:.2f}% but Price < SMA20 (Downtrend)")
                                continue

                            # RISK 3: Volatility Check (Don't buy a pump/squeeze)
                            # If it rose > 4% in 1 hour, it's too volatile and might crash
                            if pct_change > 4.0:
                                print(f"   ⏭️ Skip {sym}: Rose {pct_change:.2f}% (Too volatile)")
                                continue

                            print(f"   ✅ FOUND BEAR GEM: {sym} (+{pct_change:.2f}%) RSI={rsi:.0f}")
                            bear_candidates.append({'sym': sym, 'pct_change': pct_change, 'price': curr_p})

                # 4. Execution: Buy Top 3 Candidates
                if bear_candidates:
                    from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
                    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass

                    # Sort by pct_change descending (strongest performers first)
                    bear_candidates.sort(key=lambda x: x['pct_change'], reverse=True)
                    
                    for candidate in bear_candidates[:2]:  # Limit to Top 2 
                        sym = candidate['sym']
                        price = candidate['price']
                        pct_change = candidate['pct_change']
                        
                        try:
                            # SIZE: Conservative size ($200 or 10% of cash, whichever is lower)
                            usd_size = min(200, avail * 0.10)
                            if usd_size < 25:
                                print(f"   ⚠️ Skip {sym}: Not enough cash (avail=${avail:.2f})")
                                continue
                                
                            qty = max(1, int(usd_size / price))
                            
                            # BRACKET ORDER: The "Complete" Logic
                            # We set a Take Profit (+1.2%) and Stop Loss (-2.0%) immediately.
                            tp_price = round(price * 1.012, 2)
                            sl_price = round(price * 0.98, 2)

                            req = MarketOrderRequest(
                                symbol=sym,
                                qty=qty,
                                side=OrderSide.BUY,
                                time_in_force=TimeInForce.DAY,
                                order_class=OrderClass.BRACKET,
                                take_profit=TakeProfitRequest(limit_price=tp_price),
                                stop_loss=StopLossRequest(stop_price=sl_price)
                            )
                            api.submit_order(order_data=req)
                            
                            # Logging to trades log
                            try:
                                with open(TRADES_LOG, 'a', encoding='utf-8') as f:
                                    f.write(f"BUY_BEAR,{sym},{datetime.now().strftime('%Y-%m-%d %H:%M')},{price},{qty},RelStrength +{pct_change:.2f}%,TP={tp_price} SL={sl_price}\n")
                            except:
                                pass
                            
                            print(f"   🚀 EXECUTED BEAR BUY {sym}: {qty} shares @ ${price:.2f} | TP: ${tp_price} | SL: ${sl_price}")
                            
                            # Adjust local budget tracking
                            avail -= (qty * price)
                            
                        except Exception as e:
                            print(f"   ❌ Bear order failed for {sym}: {e}")
                else:
                    print("   ℹ️ No bear candidates passed all filters.")
            else:
                print("   ℹ️ No previous snapshot found. Waiting for next hour to build history.")

        # 5. Save Current Prices for NEXT Loop's comparison
        if current_prices:
            save_hourly_bear_snapshot(current_prices)
        print(f"\U0001F6CC Sleeping for {SLEEP_HOURS} hour(s)...")
        time.sleep(SLEEP_HOURS * 3600)

    except KeyboardInterrupt:
        print("\U0001F6D1 Interrupted by user. Exiting loop.")
        break

    except Exception as e:
        print(f"❗ Error in loop: {e}")
        time.sleep(60)



