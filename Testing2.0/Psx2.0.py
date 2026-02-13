##12/Oct/2025 have added the correct code for continous feature file and preservation of indicators

# ===========================
# SECTION 1: Imports & Configs
# ===========================
import sys
import os
import collections
import math
import time
import numpy as np
import pandas as pd

# PyPSX for Pakistan Stock Exchange data
sys.path.insert(0, r'c:\Users\DELL\Desktop\pyPsx bot\pypsx-library-main')
import pypsx

# PyTrader SDK for paper trading and dashboard
sys.path.insert(0, r'c:\Users\DELL\Desktop\pyPsx bot\pytrader-papertrading-sdk-main')
from pytrader import start_dashboard, Trader, Strategy

# ---- Replace duplicate/fragmented datetime imports with this single line near the top ----
from datetime import datetime, date, timedelta
from ta.trend import SMAIndicator
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from tqdm import tqdm
import json
from jinja2 import Template
from dateutil import parser
import decimal
from decimal import Decimal, ROUND_DOWN
from ta.momentum import StochasticOscillator
from ta.trend import MACD
from ta.volatility import BollingerBands
from ta.volume import OnBalanceVolumeIndicator
import cvxpy as cp
from concurrent.futures import ThreadPoolExecutor, as_completed
# Requires scipy.stats; install if missing: pip install scipy
import scipy.stats as ss
from pathlib import Path

# Script directory for resolving all file paths
SCRIPT_DIR = Path(__file__).parent

# ---------------- Weight files & safe startup loading ----------------
# Define canonical weight file names up-front so any later code can reference them
WEIGHTS_FILE = str(SCRIPT_DIR / "learned_weights.json")          # legacy / canonical combined file (kept for compatibility)
WEIGHTS_FILE_ML = str(SCRIPT_DIR / "learned_weights_ml.json")    # ML-specific weights
WEIGHTS_FILE_BUYUP = str(SCRIPT_DIR / "learned_weights_buyup.json")  # Buying-on-up strategy weights
BEAR_SNAPSHOT_FILE = str(SCRIPT_DIR / "bear_snapshot.json")

# Unified default_weights (union of indicators used by both strategies)
default_weights = {
    # trend / sma
    'C_SMA3_gt_SMA20': 0.8,
    'C_SMA20_gt_SMA50': 0.6,

    # returns / momentum
    'C_Ret5d_in_range': 0.5,
    'C_Ret5d_positive': 2.0,
    'C_5d_Positive_Momentum': 2.0,

    # volatility & ATR - INVERTED: reward high ATR for PSX movers
    'C_ATR_not_too_high': 0.7,

    # volume signals (reduced to 100k for PSX)
    'C_Volume_gt_250k': 0.8,
    'C_Positive_Volume_Spike': 0.7,
    'C_3d_Volume_Spike': 0.8,

    # price filters
    'C_Price_in_range': 0.4,
    'C_Intraday_Up': 0.3,

    # RSI variants
    'C_RSI_neutral': 0.3,
    'C_RSI_Bullish': 1.1,

    # momentum indicators (macd / stochastic)
    'MACD_Bullish': 0.9,
    'BB_Breakout': 0.8,
    'StochRSI_Bull': 0.7,

    # volume-on-balance, gap, etc
    'OBV_Positive': 0.6,
    'Gap_Up': 0.4,

    # other (kept for compatibility)
    'C_5d_Positive_Momentum': 0.9,
    'C_3d_Volume_Spike': 0.8
}

# canonical default weights (expand/tune as needed)
default_weights = {
    'C_SMA3_gt_SMA20': 1.0,
    'C_SMA20_gt_SMA50': 0.9,
    'C_Ret5d_in_range': 0.7,
    'C_Ret5d_positive': 0.7,
    'C_5d_Positive_Momentum': 0.8,
    'C_ATR_not_too_high': 0.7,
    'C_Volume_gt_250k': 0.5,
    'C_Positive_Volume_Spike': 0.7,
    'C_3d_Volume_Spike': 0.3,
    'C_Price_in_range': 0.4,
    'C_Intraday_Up': 0.3,
    'C_RSI_neutral': 0.6,
    'C_RSI_Bullish': 0.8,
    'MACD_Bullish': 0.8,
    'BB_Breakout': 0.6,
    'StochRSI_Bull': 0.6,
    'OBV_Positive': 0.5,
    'Gap_Up': 0.3
}

import json
import os
from datetime import datetime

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
    perf_df = pd.read_csv(str(SCRIPT_DIR / "condition_performance.csv"))
    # Only keep conditions that are in our binary/default set (avoid Mu/Sigma etc.)
    condition_keys = set(default_weights.keys())
    perf_bin = perf_df[perf_df['Condition'].isin(condition_keys)].copy()

    # --- Bear Strategy Helpers ---
    def save_hourly_bear_snapshot(price_dict):
        try:
            with open(BEAR_SNAPSHOT_FILE, 'w') as f:
                json.dump(price_dict, f)
            print(f"📸 Saved hourly bear snapshot: {len(price_dict)} items")
        except Exception as e:
            print(f"⚠️ Failed to save bear snapshot: {e}")

    def load_hourly_bear_snapshot():
        if os.path.exists(BEAR_SNAPSHOT_FILE):
             try:
                 with open(BEAR_SNAPSHOT_FILE, 'r') as f:
                     return json.load(f)
             except Exception:
                 return {}
        return {}

    if perf_bin.empty:
        print("⚠️ No binary condition performance rows found; skipping binary boosters.")
    else:
        top_conditions = perf_bin.sort_values(by="Win_Rate_%", ascending=False).head(3)['Condition'].tolist()
        bottom_conditions = perf_bin.sort_values(by="Win_Rate_%", ascending=True).head(2)['Condition'].tolist()

        for cond in top_conditions:
            if cond in weights:
                weights[cond] = round(weights[cond] * 1.20, 4)  # Boost by 20%

        for cond in bottom_conditions:
            if cond in weights:
                weights[cond] = round(max(weights[cond] * 0.90, 0.05), 4)  # Penalize 10%, floor 0.05

        print(f"🔥 Boosted weights for top performers: {top_conditions}")
        for cond in bottom_conditions:
            print(f"📉 Penalized {cond} (low win rate)")

except FileNotFoundError:
    print("⚠️ condition_performance.csv not found — binary reinforcement skipped.")
except Exception as e:
    print(f"⚠️ Reinforcement failed: {e}")

# === Continuous feature performance tracker & conservative weight updater ===


CONT_PERF_FILE = str(SCRIPT_DIR / "continuous_feature_perf.csv")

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
        ind_csv = globals().get('IND_CSV', str(SCRIPT_DIR / 'stock_indicators_volume.csv'))
    if price_csv is None:
        price_csv = globals().get('OHLCV_CSV', str(SCRIPT_DIR / 'stock_prices_volume.csv'))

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
        df_ind = pd.read_csv(ind_csv, parse_dates=['Date'])
    except Exception as e:
        print(f"⚠️ Could not read indicators for continuous perf: {e}")
        pd.DataFrame(columns=['EvalDate','Feature','N','IC_spearman','IC_pearson','TopMean','BotMean','Edge']).to_csv(CONT_PERF_FILE, index=False)
        return

    try:
        df_price = pd.read_csv(price_csv, parse_dates=['Date'])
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
    # Run weight updates DAILY for faster learning on outcomes
    # Use slightly longer lookback on Mondays, shorter on other days
    if datetime.today().weekday() == 0:  # Monday
        compute_continuous_perf_and_update(horizon_days=5, lookback_days=21, lr=0.05, ema_alpha=0.25)
    else:
        # Daily update with shorter lookback but still learning
        compute_continuous_perf_and_update(horizon_days=5, lookback_days=7, lr=0.03, ema_alpha=0.20)
except Exception as e:
    print(f"⚠️ Continuous perf run failed: {e}")



# ===========================
# PYPSX MARKET DATA HELPER
# ===========================
def download_psx_data(symbol, period='60d', interval='1d'):
    """
    Download historical data from PyPSX (mimics yf.download interface)
    
    Uses get_historical() instead of history() to ensure complete OHLCV data
    (including High/Low columns that are missing for some symbols with history())
    
    Args:
        symbol: PSX symbol (e.g., 'OGDC', 'PPL')
        period: Time period (e.g., '60d', '1y')
        interval: Data interval (e.g., '1d') - only '1d' supported for get_historical()
        
    Returns:
        pandas DataFrame with OHLCV data in yfinance-compatible format
    """
    try:
        ticker = pypsx.PSXTicker(symbol)
        
        # Convert period to date range for get_historical()
        if period.endswith('d'):
            days = int(period[:-1])
        elif period.endswith('mo'):
            days = int(period[:-2]) * 30
        elif period.endswith('y'):
            days = int(period[:-1]) * 365
        elif period.endswith('wk'):
            days = int(period[:-2]) * 7
        else:
            days = 60  # default to 60 days
        
        # Calculate date range
        end_date = date.today()
        start_date = end_date - timedelta(days=days)
        
        # Use get_historical() instead of history() - this returns complete OHLCV
        # get_historical() returns DataFrame with TIME index and OPEN, HIGH, LOW, CLOSE, VOLUME columns
        hist = ticker.get_historical(
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            max_workers=5,
            show_progress=False
        )
        
        if not hist.empty:
            # Print columns for debugging
            # print(f"📊 {symbol} - Columns from PyPSX get_historical(): {list(hist.columns)}")
            
            # get_historical() returns uppercase columns: OPEN, HIGH, LOW, CLOSE, VOLUME
            # Rename columns to match yfinance format
            column_mapping = {
                'OPEN': 'Open',
                'HIGH': 'High',
                'LOW': 'Low',
                'CLOSE': 'Close',
                'VOLUME': 'Volume'
            }
            
            # Apply mapping for columns that exist
            rename_dict = {k: v for k, v in column_mapping.items() if k in hist.columns}
            hist = hist.rename(columns=rename_dict)
            
            # The index is already TIME (datetime) from get_historical(), rename it to Date for consistency
            hist.index.name = 'Date'
            
            # Ensure datetime index (should already be, but just in case)
            if not isinstance(hist.index, pd.DatetimeIndex):
                hist.index = pd.to_datetime(hist.index)
            
            # print(f"✅ {symbol} - Fetched {len(hist)} rows with columns: {list(hist.columns)}")
        
        return hist
        
    except Exception as e:
        print(f"⚠️ PyPSX download failed for {symbol}: {e}")
        # import traceback
        # traceback.print_exc()
        return pd.DataFrame()  # Return empty DataFrame on error

# ===========================
# TRADING API ADAPTER (Alpaca → PyTrader)
# ===========================
print(f"\n{'='*60}")
print(f"🔧 TRADING PLATFORM: PyTrader (PSX Paper Trading)")
print(f"{'='*60}\n")

class TradingAPIAdapter:
    """Adapter to switch between Alpaca API and PyTrader"""
    
    def __init__(self, api_token=None, bot_id="Psx2.0"):
        """Initialize PyTrader adapter for PSX paper trading"""
        try:
            import sys
            # Assuming paths are already inserted at top of file
            # sys.path.insert(0, r'c:\Users\DELL\Desktop\pyPsx bot\pytrader-papertrading-sdk-main')
            from pytrader import PyTrader
            from pytrader.data.psx_terminal_service import PSXTerminalService
            
            # Get API token (use provided token or environment variable)
            if not api_token:
                # Default to user's token if not provided
                api_token = os.getenv('PYTRADER_API_TOKEN', 'dev-token')
                if api_token == 'YOUR_TOKEN_HERE':
                    print("⚠️  Warning: PYTRADER_API_TOKEN not set. Set via environment variable:")
                    print("   $env:PYTRADER_API_TOKEN='dev-token'  (PowerShell)")
                    print("   or set PYTRADER_API_TOKEN=dev-token  (CMD)")
            
            # Initialize PyTrader client
            self.client = PyTrader(
                bot_id=bot_id,
                api_token=api_token,
                backend_url="https://pytrader-backend.onrender.com"
            )
            
            # Initialize PSXTerminalService for LIVE price fetching (no 15-min delay)
            self.psx_terminal = PSXTerminalService()
            print(f"✅ PSXTerminalService initialized for live prices")
            
            # Initialize paper trading state with user's budget
            self.positions = {}  # symbol -> position dict
            self.cash = 1000000.0  # User's max budget: 1,000,000 PKR
            self.initial_cash = 1000000.0
            self.price_cache = {}  # symbol -> latest price, fallback cache
            
            print(f"✅ PyTrader adapter initialized")
            print(f"   Bot ID: {bot_id}")
            print(f"   Initial Cash: Rs. {self.cash:,.0f}")
            
        except ImportError as e:
            print(f"❌ Failed to load PyTrader: {e}")
            print("   Install with:")
            print('   pip install "git+https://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@github.com/ahmerhkhan/pytrader-papertrading-sdk.git"')
            raise
        except Exception as e:
            print(f"❌ PyTrader initialization failed: {e}")
            raise
    
    def get_account(self):
        """Mock Alpaca get_account for compatibility"""
        # Return an object with a .cash attribute (as string) matching Alpaca's API
        class Account:
            def __init__(self, cash):
                self.cash = str(cash)
                self.buying_power = str(cash)
                self.equity = str(cash)
                self.status = 'ACTIVE'
        return Account(self.cash)
    
    def get_latest_trade(self, symbol):
        """Get latest trade data for a symbol using LIVE price from PSXTerminalService"""
        price = 0.0
        
        # List of PSX indices that need /ticks/IDX/ endpoint instead of /ticks/REG/
        PSX_INDICES = ['KMI30', 'KSE100', 'KSE30', 'ALLSHR', 'KMIALLSHR']
        is_index = symbol.upper() in PSX_INDICES
        
        try:
            # PRIORITY 1: Try PSXTerminalService for LIVE prices (no 15-min delay)
            if hasattr(self, 'psx_terminal') and self.psx_terminal:
                try:
                    if is_index:
                        # Use get_index_overview for indices (uses /ticks/IDX/ endpoint)
                        index_data = self.psx_terminal.get_index_overview(symbol.upper())
                        if index_data:
                            # Try different possible keys
                            price = float(index_data.get('current') or index_data.get('price') or 
                                         index_data.get('value') or 0)
                    else:
                        # Use get_price for regular stocks (uses /ticks/REG/ endpoint)
                        price_data = self.psx_terminal.get_price(symbol)
                        if price_data and price_data.get('price'):
                            price = float(price_data['price'])
                    
                    if price > 0:
                        # Update cache with live price
                        self.price_cache[symbol] = price
                        # Also update current_prices for dashboard
                        if hasattr(self, 'current_prices'):
                            self.current_prices[symbol] = price
                except Exception as e:
                    # Log but don't fail - fall through to cache
                    pass
            
            # PRIORITY 2: Fall back to cached price if live fetch failed
            if price == 0 and hasattr(self, 'price_cache') and symbol in self.price_cache:
                price = self.price_cache[symbol]
            
            # PRIORITY 3: Last resort - try pypsx (has 15-min delay)
            if price == 0 and not is_index:
                try:
                    ticker = pypsx.PSXTicker(symbol)
                    info = ticker.info
                    price = (info.get('CURRENT') or info.get('LDCP') or 
                            info.get('CLOSE') or info.get('LAST') or 0)
                except Exception:
                    pass
            
            # Create mock trade object matching Alpaca's structure
            class MockTrade:
                def __init__(self, price):
                    self._raw = {'p': float(price) if price else 0.0}
            
            return MockTrade(price)
            
        except Exception as e:
            print(f"⚠️ Price fetch failed for {symbol}: {e}")
            # Return 0 price instead of raising to allow bot to continue
            class MockTrade:
                def __init__(self, price):
                    self._raw = {'p': 0.0}
            return MockTrade(0)
    
    def get_position(self, symbol):
        """Get position for a specific symbol"""
        if symbol not in self.positions:
             raise Exception(f"Position for {symbol} does not exist")
        
        pos = self.positions[symbol]
        
        # Get current price
        try:
            trade = self.get_latest_trade(symbol)
            current_price = trade._raw['p']
        except:
            current_price = pos.get('avg_entry_price', 0)
        
        # Create mock position object
        class MockPosition:
            def __init__(self, data, current_price):
                self.symbol = data['symbol']
                self.qty = data['qty']
                self.qty_available = data['qty']
                self.avg_entry_price = data['avg_entry_price']
                self.current_price = current_price
                self.market_value = current_price * data['qty']
                self.unrealized_pl = (current_price - data['avg_entry_price']) * data['qty']
                self.side = 'long' # Alpaca position object has 'side'
        
        return MockPosition(pos, current_price)
    
    def list_positions(self):
        """List all current positions"""
        positions = []
        for symbol in list(self.positions.keys()):
            try:
                positions.append(self.get_position(symbol))
            except Exception as e:
                print(f"⚠️ Error getting position for {symbol}: {e}")
        return positions
    
    def submit_order(self, symbol, side, type, qty, time_in_force='day'):
        """Submit a trading order (paper trading simulation)"""
        try:
            # Get current price
            trade = self.get_latest_trade(symbol)
            current_price = trade._raw['p']
            
            slippage = 0.0025  # 0.1% slippage
            
            if side.lower() == 'buy':
                execution_price = current_price * (1 + slippage)
                cost = execution_price * qty
                
                if cost > self.cash:
                    raise Exception(f"Insufficient funds: need ${cost:.2f}, have ${self.cash:.2f}")
                
                # Update cash
                self.cash -= cost
                
                # Update position
                if symbol in self.positions:
                    old_pos = self.positions[symbol]
                    old_qty = old_pos['qty']
                    old_avg = old_pos['avg_entry_price']
                    new_qty = old_qty + qty
                    new_avg = ((old_qty * old_avg) + (qty * execution_price)) / new_qty
                    
                    self.positions[symbol] = {
                        'symbol': symbol,
                        'qty': new_qty,
                        'avg_entry_price': new_avg
                    }
                else:
                    self.positions[symbol] = {
                        'symbol': symbol,
                        'qty': qty,
                        'avg_entry_price': execution_price
                    }
                
                # Log to PyTrader backend
                try:
                    self.client.log_trade(
                        symbol=symbol,
                        side=side,
                        quantity=qty,
                        price=execution_price,
                        timestamp=datetime.now().isoformat()
                    )
                except:
                    pass
                
                print(f"✅ [PyTrader] BUY {qty} shares of {symbol} @ ${execution_price:.2f}")
                
            elif side.lower() == 'sell':
                if symbol not in self.positions:
                    raise Exception(f"No position to sell for {symbol}")
                
                pos = self.positions[symbol]
                if qty > pos['qty']:
                    raise Exception(f"Cannot sell {qty} shares, only have {pos['qty']}")
                
                execution_price = current_price * (1 - slippage)
                proceeds = execution_price * qty
                
                # Update cash
                self.cash += proceeds
                
                # Update position
                remaining_qty = pos['qty'] - qty
                if remaining_qty > 0.000001:
                    self.positions[symbol]['qty'] = remaining_qty
                else:
                    del self.positions[symbol]
                
                # Log to PyTrader backend
                try:
                    self.client.log_trade(
                        symbol=symbol,
                        side=side,
                        quantity=qty,
                        price=execution_price,
                        timestamp=datetime.now().isoformat()
                    )
                except:
                    pass
                
                print(f"✅ [PyTrader] SELL {qty} shares of {symbol} @ ${execution_price:.2f}")
            
            # Update portfolio on backend
            try:
                market_value = sum(
                    self.positions[s]['qty'] * self.get_latest_trade(s)._raw['p']
                    for s in self.positions.keys()
                )
                self.client.update_portfolio(
                    equity=self.cash + market_value,
                    cash=self.cash,
                    positions={s: self.positions[s]['qty'] for s in self.positions.keys()}
                )
            except:
                pass
            
            return {'status': 'filled', 'filled_avg_price': execution_price}
                
        except Exception as e:
            print(f"❌ [PyTrader] Order failed: {e}")
            raise
    
    def get_equity(self) -> float:
        """Calculate current equity (cash + positions value)."""
        positions_value = sum(
            pos['qty'] * self.current_prices.get(symbol, pos['avg_entry_price'])
            for symbol, pos in self.positions.items()
        )
        return self.cash + positions_value
    
    def calculate_metrics(self) -> dict:
        """Calculate performance metrics for dashboard display."""
        equity = self.get_equity()
        total_return_pct = ((equity - self.initial_cash) / self.initial_cash) * 100
        
        # Need at least 10 data points for meaningful ratios
        if not hasattr(self, 'equity_snapshots') or len(self.equity_snapshots) < 10:
            return {
                'total_return_pct': total_return_pct,
                'session_return_pct': total_return_pct,
                'sharpe_ratio': 0,
                'sortino_ratio': 0,
                'max_drawdown_pct': 0,
                'num_trades': len(getattr(self, 'trades', [])),
                'num_positions': len(self.positions),
            }
        
        df = pd.DataFrame(self.equity_snapshots)
        df['returns'] = df['equity'].pct_change().dropna()
        
        if len(df['returns']) < 2:
            return {
                'total_return_pct': total_return_pct,
                'session_return_pct': total_return_pct,
                'sharpe_ratio': 0,
                'sortino_ratio': 0,
                'max_drawdown_pct': 0,
                'num_trades': len(getattr(self, 'trades', [])),
                'num_positions': len(self.positions),
            }
        
        returns_std = df['returns'].std()
        sharpe_ratio = (df['returns'].mean() / returns_std) * (252 ** 0.5) if returns_std > 0 else 0
        
        downside_returns = df['returns'][df['returns'] < 0]
        if len(downside_returns) > 0:
            downside_std = downside_returns.std()
            sortino_ratio = (df['returns'].mean() / downside_std) * (252 ** 0.5) if downside_std > 0 else 0
        else:
            sortino_ratio = 0
        
        if len(df) > 1:
            cumulative_max = df['equity'].cummax()
            drawdown = ((df['equity'] - cumulative_max) / cumulative_max) * 100
            max_drawdown_pct = abs(drawdown.min())
            if max_drawdown_pct < 0.01:
                max_drawdown_pct = 0.0
        else:
            max_drawdown_pct = 0.0
        
        return {
            'total_return_pct': total_return_pct,
            'session_return_pct': total_return_pct,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown_pct': max_drawdown_pct,
            'num_trades': len(getattr(self, 'trades', [])),
            'num_positions': len(self.positions),
        }
    
    def save_state(self):
        """Save bot state to session file for restart continuity."""
        from pathlib import Path
        
        state = {
            'bot_id': 'Psx2.0',
            'timestamp': datetime.now().isoformat(),
            'cash': self.cash,
            'positions': self.positions,
            'trades': getattr(self, 'trades', []),
            'equity_history': getattr(self, 'equity_history', []),
            'equity_snapshots': getattr(self, 'equity_snapshots', []),
            'initial_cash': self.initial_cash,
            'current_prices': getattr(self, 'current_prices', {}),
            'session_start_time': getattr(self, 'session_start_time', datetime.now().isoformat()),
        }
        
        try:
            session_file = Path(__file__).parent / "testing_session.json"
            with open(session_file, 'w') as f:
                json.dump(state, f, indent=2)
            print(f"💾 State saved to {session_file}")
        except Exception as e:
            print(f"❌ Failed to save state: {e}")
    
    def load_state(self) -> bool:
        """Load bot state from session file."""
        from pathlib import Path
        
        session_file = Path(__file__).parent / "testing_session.json"
        if not session_file.exists():
            print(f"📝 No existing session found. Starting fresh.")
            return False
        
        try:
            with open(session_file, 'r') as f:
                state = json.load(f)
            
            self.cash = state.get('cash', self.initial_cash)
            self.positions = state.get('positions', {})
            self.trades = state.get('trades', [])
            self.equity_history = state.get('equity_history', [])
            self.equity_snapshots = state.get('equity_snapshots', [])
            self.current_prices = state.get('current_prices', {})
            self.session_start_time = state.get('session_start_time', datetime.now().isoformat())
            
            print(f"📂 Loaded session state from {session_file}")
            print(f"   Cash: Rs.{self.cash:,.0f}, Positions: {len(self.positions)}, Trades: {len(self.trades)}")
            
            # Revalue positions with current prices using pypsx (not PSXTerminalService)
            # PSXTerminalService is reserved for live trading decisions to avoid API rate limits
            if self.positions:
                print(f"   Revaluing {len(self.positions)} position(s) using pypsx...")
                for symbol in self.positions.keys():
                    try:
                        # Use pypsx for startup revaluation (has 15-min delay but no rate limit issues)
                        ticker = pypsx.PSXTicker(symbol)
                        info = ticker.info
                        current_price = (info.get('CURRENT') or info.get('LDCP') or 
                                        info.get('CLOSE') or info.get('LAST') or 0)
                        if current_price > 0:
                            self.current_prices[symbol] = float(current_price)
                            self.price_cache[symbol] = float(current_price)
                            print(f"      {symbol}: Rs.{current_price:.2f}")
                    except Exception as e:
                        print(f"      {symbol}: Could not revalue ({e})")
            
            # Sync portfolio CSV with session quantities for consistency
            try:
                portfolio_file = Path(__file__).parent / "portfolio_live.csv"
                if portfolio_file.exists():
                    port_df = pd.read_csv(portfolio_file)
                    updated = False
                    
                    for symbol, pos_data in self.positions.items():
                        session_qty = pos_data.get('qty', 0)
                        if symbol in port_df['Symbol'].values:
                            csv_qty = float(port_df.loc[port_df['Symbol'] == symbol, 'Qty'].values[0])
                            if abs(csv_qty - session_qty) > 0.001:
                                port_df.loc[port_df['Symbol'] == symbol, 'Qty'] = session_qty
                                port_df.loc[port_df['Symbol'] == symbol, 'Remaining_Qty'] = session_qty
                                updated = True
                                print(f"   🔄 Synced {symbol}: CSV qty {csv_qty:.0f} → {session_qty:.0f}")
                    
                    if updated:
                        port_df.to_csv(portfolio_file, index=False)
                        print(f"   💾 Portfolio CSV synced with session data")
            except Exception as e:
                print(f"   ⚠️ Could not sync portfolio CSV: {e}")
            
            return True
        except Exception as e:
            print(f"❌ Failed to load state: {e}")
            return False
    
    def update_dashboard(self, dashboard_handle):
        """Send current state to dashboard - following reference bot pattern."""
        if dashboard_handle is None:
            return
        
        equity = self.get_equity()
        
        # Build positions list
        positions_list = []
        for symbol, pos in self.positions.items():
            current_price = self.current_prices.get(symbol, pos['avg_entry_price'])
            market_value = pos['qty'] * current_price
            unrealized_pnl = market_value - (pos['avg_entry_price'] * pos['qty'])
            positions_list.append({
                'symbol': symbol,
                'qty': pos['qty'],
                'avg_cost': pos['avg_entry_price'],
                'current_price': current_price,
                'market_value': market_value,
                'unrealized_pnl': unrealized_pnl,
            })
        
        # Initialize tracking lists if not present
        if not hasattr(self, 'equity_history'):
            self.equity_history = []
        if not hasattr(self, 'equity_snapshots'):
            self.equity_snapshots = []
        if not hasattr(self, 'last_sent_trade_index'):
            self.last_sent_trade_index = 0
        
        # Only append equity snapshots when value changes significantly (avoid duplicates)
        should_append = True
        if len(self.equity_snapshots) > 0:
            last_equity = self.equity_snapshots[-1].get('equity', 0)
            if abs(equity - last_equity) < 0.01:
                should_append = False
        
        if should_append:
            self.equity_snapshots.append({
                'timestamp': datetime.now().isoformat(),
                'equity': equity,
            })
            self.equity_history.append({
                'timestamp': datetime.now().isoformat(),
                'equity': equity,
                'cash': self.cash,
            })
        
        # Get incremental trades (only new ones)
        trades_list = getattr(self, 'trades', [])
        new_trades = trades_list[self.last_sent_trade_index:]
        self.last_sent_trade_index = len(trades_list)
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        # Build payload with metrics
        payload = {
            'timestamp': datetime.now().isoformat(),
            'equity': equity,
            'cash': self.cash,
            'positions_value': equity - self.cash,
            'positions': positions_list,
            'trades': new_trades,  # Incremental trades
            'equity_history': self.equity_history,
            'prices': self.current_prices,
            'metrics': metrics,  # Include metrics for dashboard display
            'session': {
                'bot_id': 'Psx2.0',
                'initial_cash': self.initial_cash,
                'start_time': getattr(self, 'session_start_time', datetime.now().isoformat()),
                'status': 'active',
            }
        }
        
        # Send to dashboard
        if hasattr(dashboard_handle, 'publish'):
            dashboard_handle.publish(payload)

# ===========================
# Initialize Trading Adapter
# ===========================
# Dashboard configuration
DASHBOARD_PORT = 8787

# Create PyTrader adapter for paper trading
api = TradingAPIAdapter(bot_id="Psx2.0")

# Load previous session state if exists
api.load_state()

# Reset equity peak if starting fresh (prevents false defensive mode)
# Convert positions to DataFrame format expected by reset function
try:
    if api.positions:
        _rows = []
        for s, p in api.positions.items():
            _rows.append({'Symbol': s, 'Qty': p['qty']})
        _port_df_temp = pd.DataFrame(_rows)
    else:
        _port_df_temp = pd.DataFrame()
    reset_equity_peak_if_fresh(api.cash, _port_df_temp)
except Exception as e:
    print(f"⚠️ Failed to reset equity peak: {e}")

# Initialize trades and equity tracking lists
api.trades = getattr(api, 'trades', [])
api.equity_history = getattr(api, 'equity_history', [])
api.equity_snapshots = getattr(api, 'equity_snapshots', [])
api.current_prices = getattr(api, 'current_prices', {})
api.session_start_time = getattr(api, 'session_start_time', datetime.now().isoformat())

# Initialize dashboard (for local visual monitoring)
print(f"\n{'='*60}")
print(f"🎨 Starting Dashboard")
print(f"{'='*60}")

class DummyStrategy(Strategy):
    """Placeholder strategy for dashboard initialization."""
    def on_start(self): pass
    def on_data(self, data): pass

try:
    # Create Trader for dashboard (required by start_dashboard)
    dashboard_trader = Trader(
        strategy=DummyStrategy(),
        symbols=[],  # Will be populated after loading tickers
        bot_id="Psx2.0",
        initial_cash=1000000
    )
    
    dashboard_handle = start_dashboard(
        dashboard_trader, 
        port=DASHBOARD_PORT, 
        auto_open=True, 
        log_level='warning'
    )
    print(f"✅ Dashboard: http://localhost:{DASHBOARD_PORT}")
except Exception as e:
    print(f"⚠️ Dashboard failed to start: {e}")
    print("   Bot will continue without dashboard visualization")
    dashboard_handle = None

# --- User Config ---
STOCK_CSV = r'C:\Users\DELL\Desktop\pyPsx bot\Testing2.0\KMI30_symbols.csv'
# MAX_BUDGET synced from API adapter cash (1,000,000 PKR)
MAX_BUDGET = api.cash  # Use API cash instead of hardcoded value
MIN_HOLD_DAYS = 0.25  # 4 hours = 1/4 day
MAX_HOLD_DAYS = 7
# Banking settings
hold_buffer_days = 0.25  # 4 hours = 1/4 day before banking allowed
EARLY_EXIT_PCT = 5.0      # Early sell at +5% profit
PROFIT_TARGET = 2.5       # Hybrid target at 2.5% profit
STOP_LOSS = 5.0           # Stop loss at -5%
DIP_MIN = -2.5
SLEEP_MINUTES = 20
MAX_SHARES_PER_STOCK = 1000
DAILY_PROFIT_TARGET_DOLLARS = 5.0
DAILY_PROFIT_TARGET_PCT = 5.0
DAILY_PROFIT_TARGET = 5.0
SLIPPAGE_BPS = 0.0025   # slippage assumption (0.15%)
MAX_CANDIDATES = 10
PERSISTENCE_READINGS = 3  # default: 3 readings => 3 * 30min = 90 minutes persistence
# --- File Paths ---
IND_CSV = str(SCRIPT_DIR / 'stock_indicators_volume.csv')
OHLCV_CSV = str(SCRIPT_DIR / 'stock_prices_volume.csv')
PORTFOLIO = str(SCRIPT_DIR / 'portfolio_2.0.csv')
TRADES_LOG = str(SCRIPT_DIR / 'Trade_Logs_2.0.csv')
BANKING_STATUS_FILE = str(SCRIPT_DIR / "banking_status_2.0.txt")

# === EWMA CORRELATION ENHANCEMENT CONSTANTS ===
EWMA_HALFLIFE_DAYS = 20        # Memory of correlation
CORR_BOOST_PCT = 0.15          # 15% boost factor
CORR_TOP_N_TARGETS = 5         # Top 5 correlated stocks to boost
CORR_BASE_SCORE_MIN = 0.50     # Minimum base score to receive boost (0-1 scale)
CORR_BOOST_CAP = 0.40          # Maximum cumulative boost
DAILY_CORR_FILE = str(SCRIPT_DIR / "daily_correlations.csv")  # Output file name


# Score column names we'll add to the indicators file
TOTAL_SCORE_ML_COL = "Total_Score_ML"
TOTAL_SCORE_BUYUP_COL = "Total_Score_BUYUP"
# Default column name used for ranking / scoring
SCORE_COL = globals().get('SCORE_COL', 'Total_Score')

# Index configuration
PRIMARY_INDEX = "KMI30"

##===============
##CONSTATNTS
##================
# ---------------- Strategy / regime / risk constants (tune these) ----------------
# Market/regime thresholds
GAP_THRESH = 0.001            # 0.1% gap threshold for open vs prev close
CURR_THRESH = 0.001           # 0.1% threshold for current vs previous sample

# Breadth and volatility thresholds
BREADTH_THRESH_BULL = 0.3    # fraction above median to consider breadth "healthy"
MARKET_SIGMA_THRESH = 0.02    # threshold mean sigma considered "high volatility"

# Beta & liquidity base constraints
BASE_BETA_THRESH = 1.2        # base beta threshold (looser in bull)
BASE_MIN_AVG_VOL = 100000     # base 20-day avg volume min (reduced for PSX emerging market)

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
MAX_PER_TRADE = 150000            # default maximum $ per trade (change for $500 account down to 20..30)
MIN_BUY_AMOUNT = 50000           # minimum buy amount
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
CORR_BOOST_COOLDOWN_HOURS = 6   # do not boost same target more often than this
CORR_MATRIX_FILE = "corr_matrix_cache.parquet"
CORR_COUNTER_FILE = "corr_boost_counters.json"
CORR_DECAY_DAYS = 7             # correlation boost decay half-life in days

# === REGIME STATE CONSTANTS ===
REGIME_STATE_FILE = str(SCRIPT_DIR / "regime_state.json")
KMI30_HISTORY_FILE = str(SCRIPT_DIR / "kmi30_history.csv")
INTRADAY_CRASH_THRESHOLD = -0.015  # 1.5% drop = FORCE BEAR (PSX more volatile than US)
PERSISTENCE_READINGS = 3          # Readings required before regime flip

# === CORRELATION BOOST THRESHOLDS (from alpaca.py) ===
POS_CORR_THRESH = 0.40              # Min positive correlation for win spillover
NEG_CORR_THRESH = -0.30             # Max negative correlation for loss hedging  
BASE_BOOST = 0.10                   # 10% base boost
MAX_TOTAL_BOOST = 0.40              # 40% max cumulative boost
MIN_SCORE_FOR_LOG = 50.0            # Minimum score to log boost events
CORR_LOG_FILE = "daily_correlations.csv"
CORR_FILE = "correlation_matrix.csv"
PROFIT_THRESH = 0.03                # 3% unrealized profit = winner
LOSS_THRESH = -0.02                 # -2% unrealized loss = loser
CORR_TOP_N = 3                      # Top N correlated stocks to boost

# === SCORE THRESHOLDS BY REGIME (exact values from alpaca.py) ===
REGIME_THRESHOLDS = {
    'STRONG_BULL': {'floor': 55.0, 'quantile': 0.60, 'score_col': 'Total_Score_BUYUP'},
    'WEAK_BULL': {'floor': 60.0, 'quantile': 0.75, 'score_col': 'Total_Score_BUYUP'},
    'BULL': {'floor': 58.0, 'quantile': 0.70, 'score_col': 'Total_Score_BUYUP'},
    'NEUTRAL': {'floor': 70.0, 'quantile': 0.85, 'score_col': 'Total_Score_ML'},
    'BEAR': {'floor': 69.0, 'quantile': 0.85, 'score_col': 'Total_Score_ML'},
}

# Tier-specific overrides
TIER_THRESHOLDS = {
    'DEFENSIVE': {'floor': 75.0, 'score_col': 'Total_Score_ML'},
    'PAUSE': {'block_buys': True},
}
# ---------------------------------------------------------------------------------


# ===========================
# SECTION 1.5: REGIME STATE & CORRELATION BOOST HELPERS
# ===========================

# -------------------- Regime State Persistence --------------------
def load_regime_state():
    """Load regime state from JSON file."""
    if os.path.exists(REGIME_STATE_FILE):
        try:
            with open(REGIME_STATE_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ load_regime_state: failed parse {REGIME_STATE_FILE}: {e}")
            return {}
    return {}


def save_regime_state(state):
    """Save regime state to JSON file with atomic write."""
    try:
        tmp = REGIME_STATE_FILE + ".tmp"
        with open(tmp, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        os.replace(tmp, REGIME_STATE_FILE)
    except Exception as e:
        print(f"⚠️ save_regime_state: could not save regime state: {e}")


def _append_index_price(state, index_key, price, timestamp=None):
    """
    Append (price, timestamp) to state[index_key]['prices'] and keep last 10 entries.
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    state.setdefault(index_key, {})
    state[index_key].setdefault('prices', [])
    state[index_key].setdefault('regime_history', [])
    state[index_key]['prices'].append([price, timestamp])
    state[index_key]['prices'] = state[index_key]['prices'][-10:]
    return state


# -------------------- KMI30 Index Manual Calculator --------------------
def calculate_kmi30_index_value(price_source='historical', target_date=None, price_column='Close'):
    """
    Calculate KMI30 index value from constituent stock prices and weights.
    
    pypsx does NOT provide historical index prices, only current constituents with weights.
    This function manually calculates index value using:
    - Index weights from pypsx.index_constituents("KMI30")
    - Stock prices from OHLCV CSV or live data
    
    Args:
        price_source: 'historical' (OHLCV CSV), 'live' (PSXTerminalService), or 'constituents' (current)
        target_date: Date for historical calculation (None = latest available)
        price_column: 'Close', 'Open', or 'High'/'Low' for historical
    
    Returns:
        dict: {'value': float, 'source': str, 'stocks_used': int, 'date': str}
    """
    try:
        # Step 1: Get KMI30 constituents with weights
        constituents = pypsx.index_constituents("KMI30")
        if constituents is None or constituents.empty:
            print(f"⚠️ Could not fetch KMI30 constituents - Using FALLBACK (All OHLCV Stocks)")
            # Fallback: create dummy constituents from OHLCV file or top 30
            if os.path.exists(OHLCV_CSV):
                try:
                    df_fallback = pd.read_csv(OHLCV_CSV, usecols=['Symbol'])
                    unique_syms = df_fallback['Symbol'].unique()[:30] # Limit to top 30 found
                    constituents = pd.DataFrame({'Symbol': unique_syms, 'IDX_WTG': [100.0/len(unique_syms)]*len(unique_syms)})
                except Exception as e:
                     print(f"⚠️ Fallback failed: {e}")
                     return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
            else:
                 return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}

        # Ensure we have Symbol and IDX_WTG columns
        if 'Symbol' not in constituents.columns:
            constituents = constituents.reset_index()
        
        if 'IDX_WTG' not in constituents.columns:
            # Try alternative column names
            for alt in ['Weight', 'WEIGHT', 'Weightage', 'IDX_WEIGHT']:
                if alt in constituents.columns:
                    constituents['IDX_WTG'] = constituents[alt]
                    break
        
        if 'IDX_WTG' not in constituents.columns:
            # Fallback to equal weights if missing
            print(f"⚠️ IDX_WTG column not found - Assuming Equal Weights")
            constituents['IDX_WTG'] = 100.0 / len(constituents)
        
        symbols = constituents['Symbol'].tolist() if 'Symbol' in constituents.columns else constituents.index.tolist()
        weights = constituents['IDX_WTG'].astype(float).tolist()
        
        # Create symbol->weight mapping
        weight_map = dict(zip(symbols, weights))
        
        # Step 2: Get stock prices based on source
        if price_source == 'constituents':
            # Use CURRENT prices from constituents data
            if 'CURRENT' in constituents.columns or 'Current' in constituents.columns:
                price_col = 'CURRENT' if 'CURRENT' in constituents.columns else 'Current'
                prices = constituents.set_index('Symbol')[price_col].to_dict() if 'Symbol' in constituents.columns else constituents[price_col].to_dict()
                date_str = datetime.now().strftime('%Y-%m-%d')
            else:
                print(f"⚠️ CURRENT price not in constituents")
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
        
        elif price_source == 'historical':
            # Get prices from OHLCV CSV
            if not os.path.exists(OHLCV_CSV):
                print(f"⚠️ OHLCV file not found: {OHLCV_CSV}")
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
            
            df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
            df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
            
            if target_date:
                target_dt = pd.to_datetime(target_date).normalize()
                df = df[df['Date'] == target_dt]
            else:
                # Get latest date
                target_dt = df['Date'].max()
                df = df[df['Date'] == target_dt]
            
            if df.empty:
                print(f"⚠️ No data for date {target_date or 'latest'}")
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
            
            # Build symbol -> price map
            prices = {}
            for _, row in df.iterrows():
                sym = str(row.get('Symbol', '')).upper()
                if sym and price_column in df.columns:
                    prices[sym] = float(row[price_column])
            
            date_str = target_dt.strftime('%Y-%m-%d')
        
        elif price_source == 'live':
            # Get live prices from PSXTerminalService
            prices = {}
            date_str = datetime.now().strftime('%Y-%m-%d')
            
            if 'api' in globals() and hasattr(globals()['api'], 'psx_terminal'):
                psx_terminal = globals()['api'].psx_terminal
                for sym in symbols:
                    try:
                        price_data = psx_terminal.get_price(sym)
                        if price_data and price_data.get('price'):
                            prices[sym] = float(price_data['price'])
                    except Exception:
                        pass
            else:
                # Fallback to pypsx ticker info
                for sym in symbols[:10]:  # Limit to avoid too many calls
                    try:
                        ticker = pypsx.PSXTicker(sym)
                        info = ticker.info
                        price = info.get('CURRENT') or info.get('LDCP') or info.get('CLOSE')
                        if price:
                            prices[sym] = float(price)
                    except Exception:
                        pass
        else:
            return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
        
        # Step 3: Calculate weighted index value
        total_weighted_value = 0.0
        total_weight_used = 0.0
        stocks_used = 0
        
        for sym in symbols:
            weight = weight_map.get(sym, 0)
            price = prices.get(sym.upper()) or prices.get(sym)
            
            if price and price > 0 and weight > 0:
                total_weighted_value += price * weight
                total_weight_used += weight
                stocks_used += 1
        
        if stocks_used == 0 or total_weight_used < 50:
            print(f"⚠️ Insufficient data: {stocks_used} stocks, {total_weight_used:.1f}% weight")
            return {'value': None, 'source': 'error', 'stocks_used': stocks_used, 'date': date_str}
        
        # Normalize by weight used (in case some stocks are missing)
        normalized_value = total_weighted_value / total_weight_used * 100
        
        print(f"📊 KMI30 Calculated: {normalized_value:.2f} ({price_source}, {stocks_used} stocks, {total_weight_used:.1f}% coverage)")
        
        return {
            'value': normalized_value,
            'source': price_source,
            'stocks_used': stocks_used,
            'weight_coverage': total_weight_used,
            'date': date_str
        }
        
    except Exception as e:
        print(f"⚠️ calculate_kmi30_index_value failed: {e}")
        import traceback
        traceback.print_exc()
        return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}


def ensure_kmi30_history():
    """
    Ensure kmi30_history.csv exists and has recent data.
    If missing or old, initialize it by fetching last 20 days.
    """
    try:
        # Check if file exists and has data within last 3 days
        needs_init = True
        if os.path.exists(KMI30_HISTORY_FILE):
             try:
                df = pd.read_csv(KMI30_HISTORY_FILE, parse_dates=['Date'])
                if not df.empty:
                    last_date = df['Date'].max()
                    # If last date is recent (<= 5 days ago), we just append today later
                    if (datetime.now() - last_date).days <= 5:
                        needs_init = False
             except Exception:
                pass
        
        if needs_init:
             print("⚠️ KMI30 history file missing/stale. Initializing...")
             # Fetch last 20 days
             end_date = datetime.now().date()
             start_date = end_date - timedelta(days=25)
             
             # Try fetching using pypsx
             try:
                 ticker = pypsx.Ticker("KMI30")
                 hist = ticker.get_historical(start_date=start_date.strftime("%Y-%m-%d"), end_date=end_date.strftime("%Y-%m-%d"), show_progress=False)
                 
                 if hist is not None and not hist.empty:
                     # Flatten if needed
                     if 'TIME' in hist.columns:
                         hist['Date'] = pd.to_datetime(hist['TIME'])
                     elif isinstance(hist.index, pd.DatetimeIndex):
                         hist['Date'] = hist.index
                     
                     # Standardize columns
                     cols_map = {c: c for c in hist.columns} # Default identity
                     # If columns are upper case
                     if 'CLOSE' in hist.columns: cols_map['CLOSE'] = 'Close'
                     if 'OPEN' in hist.columns: cols_map['OPEN'] = 'Open'
                     if 'HIGH' in hist.columns: cols_map['HIGH'] = 'High'
                     if 'LOW' in hist.columns: cols_map['LOW'] = 'Low'
                     
                     hist = hist.rename(columns=cols_map)
                     
                     # Keep standard OHLC
                     needed = ['Date', 'Open', 'High', 'Low', 'Close']
                     available = [c for c in needed if c in hist.columns]
                     
                     final_df = hist[available].sort_values('Date')
                     final_df.to_csv(KMI30_HISTORY_FILE, index=False)
                     print(f"✅ Initialized {KMI30_HISTORY_FILE} with {len(final_df)} rows")
                 else:
                     print("⚠️ Failed to fetch initial KMI30 history.")
             except Exception as fetch_err:
                 print(f"⚠️ KMI30 fetch error: {fetch_err}")

    except Exception as e:
         print(f"⚠️ ensure_kmi30_history failed: {e}")


def get_kmi30_prev_open():
    """
    Get KMI30 previous close, today's open, and current price.
    
    Data sources (priority order - pypsx FIRST, then PSX Terminal fallback):
    1. prev_close: From kmi30_history.csv (yesterday's close)
    2. today_open: From pypsx.Ticker("KMI30").info FIRST, then PSX Terminal fallback
                   If neither available, use 'synthetic_open' from regime_state (first known current price)
    3. current: From pypsx.Ticker("KMI30").info FIRST, then PSX Terminal fallback
    
    When today_open is unavailable:
    - First loop: Save current price as 'synthetic_open' in regime_state
    - Subsequent loops: Use synthetic_open as today_open for intraday calculations
    
    Returns: {'prev_close': float|None, 'today_open': float|None, 'current': float|None}
    """
    ensure_kmi30_history()
    
    prev_close = None
    today_open = None
    current = None
    
    try:
        # 1. Get prev_close from history CSV (yesterday's close)
        if os.path.exists(KMI30_HISTORY_FILE):
            df = pd.read_csv(KMI30_HISTORY_FILE, parse_dates=['Date'])
            df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
            df = df.sort_values('Date')
            
            today_date = datetime.now().strftime('%Y-%m-%d')
            today_ts = pd.Timestamp(today_date).normalize()
            
            # Find yesterday (closest date before today)
            past_df = df[df['Date'] < today_ts]
            if not past_df.empty:
                last_row = past_df.iloc[-1]
                prev_close = float(last_row['Close'])
                print(f"[KMI30] Prev Close ({last_row['Date'].strftime('%Y-%m-%d')}): {prev_close:,.2f}")
            
            # Check if today's row exists in history (for today_open)
            today_df = df[df['Date'] == today_ts]
            if not today_df.empty and 'Open' in today_df.columns:
                open_val = today_df.iloc[0].get('Open')
                if pd.notna(open_val) and float(open_val) > 0:
                    today_open = float(open_val)
                    print(f"[KMI30] Today's Open (history CSV): {today_open:,.2f}")

        # 2. Try pypsx FIRST for open and current (user preference)
        try:
            ticker_info = pypsx.Ticker("KMI30").info
            if ticker_info:
                # Get current price from pypsx
                current_val = ticker_info.get('CURRENT') or ticker_info.get('Current') or ticker_info.get('LDCP')
                if current_val and float(current_val) > 0:
                    current = float(current_val)
                    print(f"[KMI30] Current Price (pypsx): {current:,.2f}")
                
                # Get today's open from pypsx if not already set
                if today_open is None:
                    open_val = ticker_info.get('OPEN') or ticker_info.get('Open') or ticker_info.get('open')
                    if open_val and float(open_val) > 0:
                        today_open = float(open_val)
                        print(f"[KMI30] Today's Open (pypsx): {today_open:,.2f}")
        except Exception as e:
            print(f"⚠️ pypsx KMI30 info error: {e}")
        
        # 3. Fallback to PSXTerminalService if pypsx failed
        if current is None or current <= 0:
            if 'api' in globals() and hasattr(globals()['api'], 'psx_terminal'):
                try:
                    # Use get_index_overview for indices (uses /ticks/IDX/ endpoint)
                    index_data = globals()['api'].psx_terminal.get_index_overview("KMI30")
                    if index_data:
                        # Get current/live price
                        live_price = float(index_data.get('current') or index_data.get('price') or 
                                          index_data.get('value') or 0)
                        if live_price > 0:
                            current = live_price
                            print(f"[KMI30] Current Price (PSX Terminal fallback): {current:,.2f}")
                        
                        # Get today's open from terminal (if still not set)
                        if today_open is None:
                            open_val = index_data.get('open') or index_data.get('OPEN') or index_data.get('Open')
                            if open_val and float(open_val) > 0:
                                today_open = float(open_val)
                                print(f"[KMI30] Today's Open (PSX Terminal fallback): {today_open:,.2f}")
                except Exception as e:
                    print(f"⚠️ PSXTerminal KMI30 error: {e}")
        
        # 4. SYNTHETIC OPEN FALLBACK: If today_open still unavailable, 
        #    use first known current price saved in regime_state
        if today_open is None and current is not None and current > 0:
            today_str = datetime.now().strftime('%Y-%m-%d')
            state = load_regime_state()
            s = state.get('KMI30', {})
            
            # Check if we have a synthetic_open for today
            if s.get('synthetic_open_date') == today_str and s.get('synthetic_open'):
                today_open = float(s['synthetic_open'])
                print(f"[KMI30] Today's Open (synthetic - first known price): {today_open:,.2f}")
            else:
                # First time: save current price as synthetic_open for today
                s['synthetic_open'] = float(current)
                s['synthetic_open_date'] = today_str
                state['KMI30'] = s
                save_regime_state(state)
                today_open = float(current)
                print(f"[KMI30] Today's Open (NEW synthetic - saved): {today_open:,.2f}")

        return {
            'prev_close': prev_close,
            'today_open': today_open,
            'current': current,
            'yesterday_date': None,
            'today_date': datetime.now().strftime('%Y-%m-%d')
        }

    except Exception as e:
        print(f"⚠️ get_kmi30_prev_open error: {e}")
        return {'prev_close': None, 'today_open': None, 'current': None}


def ensure_index_seeded(state, index_key="KMI30", force=False):
    """
    Seed prev_close and today_open into state[index_key]['prices'] if not seeded for today.
    """
    today_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    s = state.setdefault(index_key, {})
    seeded_today = s.get('seeded_date') == today_str
    
    if seeded_today and not force:
        return state
    
    kmi30_data = get_kmi30_prev_open()
    prev_close = kmi30_data.get('prev_close')
    today_open = kmi30_data.get('today_open')
    
    now_iso = datetime.now(timezone.utc).isoformat()
    
    if prev_close is not None:
        s.setdefault('prices', [])
        s['prices'].append([float(prev_close), now_iso + "_seed_prev"])
        s['prev_close'] = float(prev_close)
    
    if today_open is not None:
        s.setdefault('prices', [])
        s['prices'].append([float(today_open), now_iso + "_seed_open"])
        s['today_open'] = float(today_open)
    
    s['seeded_date'] = today_str
    s['prices'] = s.get('prices', [])[-10:]
    state[index_key] = s
    
    print(f"[SEED] index={index_key} prev_close={prev_close} today_open={today_open} seeded_date={today_str}")
    save_regime_state(state)
    return state


# -------------------- Regime Detection --------------------
def get_market_regime(ind_df=None, index_key="KMI30"):
    """
    Intraday-Responsive Regime Detection using KMI30 index.
    
    Uses manually calculated index values (since pypsx doesn't have index historical data).
    Computes gap analysis and intraday movement for regime determination.
    
    Returns:
        regime: 'STRONG_BULL', 'WEAK_BULL', 'NEUTRAL', or 'BEAR'
        diagnostics: dict with scoring details
        state: updated regime state
    """
    state = load_regime_state()
    
    # Ensure index is seeded for today
    state = ensure_index_seeded(state, index_key)
    
    # 1. Get calculated index values
    try:
        kmi30_data = get_kmi30_prev_open()
        prev_close = kmi30_data.get('prev_close')
        today_open = kmi30_data.get('today_open')  # May be None
        current = kmi30_data.get('current')
        
        # Only prev_close and current are required - today_open is optional
        # We use day_change (current vs prev_close) as the primary signal
        if prev_close is None:
            print(f"⚠️ Could not get KMI30 prev_close")
            return "NEUTRAL", {'reason': 'no_prev_close'}, state
        
        if current is None:
            print(f"⚠️ Could not get KMI30 current price")
            return "NEUTRAL", {'reason': 'no_current_price'}, state
        
        # Use current price for regime calculation
        current_price = current
        
    except Exception as e:
        print(f"⚠️ Regime Index Calculation Failed: {e}")
        return "NEUTRAL", {'reason': f'calc_error: {e}'}, state
    
    # Update price in state
    if current_price:
        state = _append_index_price(state, index_key, current_price)
    
    # 2. Calculate Gap and Intraday Movement
    # User formula: gap = (today_open - prev_close) / prev_close
    # User formula: intraday = (current - today_open) / today_open
    # Day change = (current - prev_close) / prev_close (overall)
    # FALLBACK: If today_open unavailable, day_change is used for all scoring
    gap_pct = 0.0
    intraday_pct = 0.0
    day_change_pct = 0.0
    has_open = today_open is not None and today_open > 0
    
    if prev_close and prev_close > 0 and current_price:
        # Day change is always calculated (most reliable signal)
        day_change_pct = (current_price - prev_close) / prev_close
        
        if has_open:
            # Normal case: we have all 3 readings
            gap_pct = (today_open - prev_close) / prev_close
            intraday_pct = (current_price - today_open) / today_open
        else:
            # FALLBACK: no today_open - use day_change for gap AND intraday
            # This treats the market as having "opened at prev_close"
            gap_pct = 0.0  # Assume flat open
            intraday_pct = day_change_pct  # Current move = day change
    
    # 3. Score the Regime
    # When today_open is unavailable, day_change carries all the scoring weight
    score = 0
    
    if has_open:
        # FULL SCORING: We have gap and intraday data
        
        # Gap Analysis (30 pts max)
        if gap_pct > 0.01:     # >1% gap up
            score += 20
        elif gap_pct > 0.005:  # >0.5% gap up
            score += 10
        elif gap_pct < -0.01:  # >1% gap down
            score -= 20
        elif gap_pct < -0.005: # >0.5% gap down
            score -= 10
        
        # Intraday Analysis (30 pts max) 
        if intraday_pct > 0.01:     # >1% intraday up
            score += 20
        elif intraday_pct > 0.005:  # >0.5% intraday up
            score += 10
        elif intraday_pct > 0.001:  # >0.1% mild positive
            score += 5
        elif intraday_pct < -0.01:  # >1% intraday down
            score -= 20
        elif intraday_pct < -0.005: # >0.5% intraday down
            score -= 10
        elif intraday_pct < -0.001: # mild negative
            score -= 5
        
        # Day Change correlation bonus (20 pts max)
        if day_change_pct > 0.01:
            score += 10
        elif day_change_pct > 0.003:
            score += 5
        elif day_change_pct < -0.01:
            score -= 10
        elif day_change_pct < -0.003:
            score -= 5
    else:
        # FALLBACK SCORING: Only day_change available
        # Use day_change for ALL scoring (treats market as if it opened at prev_close)
        print(f"📊 Using day_change ({day_change_pct:+.2%}) for scoring (no today_open)")
        
        # More sensitive thresholds since we only have one signal
        if day_change_pct > 0.015:     # >1.5% up today
            score += 50  # Strong bull signal
        elif day_change_pct > 0.007:   # >0.7% up today
            score += 35
        elif day_change_pct > 0.003:   # >0.3% up today
            score += 20
        elif day_change_pct > 0.001:   # >0.1% up (mild positive)
            score += 10
        elif day_change_pct < -0.015:  # >1.5% down today
            score -= 50
        elif day_change_pct < -0.007:  # >0.7% down today
            score -= 35
        elif day_change_pct < -0.003:  # >0.3% down today
            score -= 20
        elif day_change_pct < -0.001:  # mild negative
            score -= 10
    
    # 4. CRASH PROTECTION (always applies)
    if day_change_pct < INTRADAY_CRASH_THRESHOLD:
        print(f"📉 Crash Detected (Day Change: {day_change_pct:.2%}) → FORCING BEAR")
        save_regime_state(state)
        return "BEAR", {
            'score': 0,
            'drop': round(day_change_pct, 4),
            'reason': 'crash_detected',
            'index_price': round(current_price, 2) if current_price else 0
        }, state
    
    # 5. Final Mapping
    if score >= 40:
        regime = "STRONG_BULL"
    elif score >= 20:
        regime = "BULL"
    elif score >= 0:
        regime = "NEUTRAL"  # Neutral = non-negative
    else:
        regime = "BEAR"
    
    # Diagnostics
    diagnostics = {
        'score': score,
        'index_price': round(current_price, 2) if current_price else 0,
        'prev_close': round(prev_close, 2) if prev_close else 0,
        'today_open': round(today_open, 2) if today_open else 0,
        'gap_pct': round(gap_pct * 100, 2),
        'intraday_pct': round(intraday_pct * 100, 2),
        'day_change_pct': round(day_change_pct * 100, 2),
        'has_open': has_open
    }
    
    open_str = f"{today_open:,.0f}" if today_open else "N/A"
    print(f"🛡️ Regime: {regime} (Score: {score}) | KMI30: {current_price:,.0f} | Open: {open_str} | Day: {day_change_pct:+.2%} | Gap: {gap_pct:+.2%} | Intraday: {intraday_pct:+.2%}")
    
    save_regime_state(state)
    return regime, diagnostics, state


def apply_regime_smoothing(state, index_key, new_regime, persistence=None):
    """
    Update state[index_key]['regime_history'] with the new_regime reading and compute
    a smoothed regime. Returns (smoothed_regime, state).
    
    Prevents whipsawing by requiring 'persistence' consecutive identical readings.
    """
    if persistence is None:
        persistence = PERSISTENCE_READINGS
    
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        s = state.setdefault(index_key, {})
        hist = s.setdefault('regime_history', [])
        
        # Append new reading
        hist.append({'regime': str(new_regime), 'ts': now_iso})
        # Keep only last persistence entries
        hist = hist[-max(1, int(persistence)):]
        s['regime_history'] = hist
        
        # Decide smoothed regime
        smoothed = s.get('smoothed_regime', None)
        
        if len(hist) >= persistence and all(h.get('regime') == new_regime for h in hist):
            # Stable run detected — flip to new_regime
            smoothed = str(new_regime)
        else:
            # No consensus yet - keep previous or pick most common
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
        
        save_regime_state(state)
        return smoothed, state
    
    except Exception as e:
        print(f"⚠️ apply_regime_smoothing failed: {e}")
        return str(new_regime), state


# -------------------- Drawdown Tier Helper --------------------
def apply_drawdown_tiers(equity, peak,
                         draw_caution=DRAW_CAUTION, draw_defensive=DRAW_DEFENSIVE, draw_pause=DRAW_PAUSE):
    """
    Returns: (tier_str, multipliers_dict)
    multipliers_dict includes:
      'risk_pct_mult', 'max_per_trade_mult', 'min_buy_amount_mult', 'cash_buffer'
    """
    draw = (peak - equity) / peak if peak and peak > 0 else 0.0
    if draw >= draw_pause:
        return 'PAUSE', {'risk_pct_mult': 0.0, 'max_per_trade_mult': 0.0, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0.95}
    elif draw >= draw_defensive:
        return 'DEFENSIVE', {'risk_pct_mult': 0.2, 'max_per_trade_mult': 0.2, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0.80}
    elif draw >= draw_caution:
        return 'CAUTION', {'risk_pct_mult': 0.5, 'max_per_trade_mult': 0.5, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0.5}
    else:
        return 'NORMAL', {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0.0}


# -------------------- Equity Peak Tracking --------------------
PEAK_FILE = str(SCRIPT_DIR / 'equity_peak.txt')

def read_equity_peak():
    """Read equity peak from file."""
    try:
        if os.path.exists(PEAK_FILE):
            with open(PEAK_FILE, 'r') as f:
                return float(f.read().strip())
    except Exception:
        pass
    return None


def update_equity_peak(current_equity):
    """Update equity peak if current equity exceeds it."""
    peak = read_equity_peak()
    if peak is None or current_equity > peak:
        try:
            with open(PEAK_FILE, 'w') as f:
                f.write(str(current_equity))
            return current_equity
        except Exception:
            pass
    return peak if peak else current_equity


def reset_equity_peak_if_fresh(current_cash, port_df=None):
    """
    Reset equity peak when portfolio is empty and current cash
    is significantly lower than recorded peak.
    """
    peak = read_equity_peak()
    if peak is None:
        update_equity_peak(current_cash)
        return current_cash
    
    # Check if portfolio is empty
    is_empty = (port_df is None or port_df.empty or 
                port_df['Qty'].sum() < 0.01 if 'Qty' in port_df.columns else True)
    
    if is_empty:
        # Calculate what drawdown would be
        draw = (peak - current_cash) / peak if peak > 0 else 0
        
        # If drawdown would be >15% with empty portfolio, reset peak
        if draw > 0.15:
            print(f"🔄 Resetting equity peak from {peak:.0f} to {current_cash:.0f} (fresh start)")
            update_equity_peak(current_cash)
            return current_cash
    
    return peak


# -------------------- Correlation Boost System --------------------
def compute_corr_matrix(symbols, lookback_days=None):
    """
    Compute Pearson correlation matrix of daily returns.
    Returns DataFrame with symbols as index and columns.
    """
    if lookback_days is None:
        lookback_days = CORR_LOOKBACK_DAYS
    
    if not symbols or len(symbols) < 2:
        return pd.DataFrame()
    
    try:
        # Build price pivot from OHLCV file
        if not os.path.exists(OHLCV_CSV):
            return pd.DataFrame()
        
        df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
        df = df[df['Symbol'].isin(symbols)].copy()
        
        if df.empty:
            return pd.DataFrame()
        
        # Get recent data
        last_date = df['Date'].max()
        start_date = last_date - pd.Timedelta(days=int(lookback_days * 1.5 + 10))
        df = df[df['Date'] >= start_date]
        
        # Pivot to Date x Symbol
        pivot = df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
        
        # Forward fill gaps, calculate returns
        pivot = pivot.ffill().dropna(how='all')
        ret = pivot.pct_change().dropna(how='all')
        
        if ret.shape[0] < CORR_MIN_SAMPLES:
            print(f"⚠️ compute_corr_matrix: insufficient data {ret.shape[0]} < {CORR_MIN_SAMPLES}")
            return pd.DataFrame()
        
        # Compute correlation
        valid_syms = [s for s in symbols if s in ret.columns]
        if len(valid_syms) < 2:
            return pd.DataFrame()
        
        corr = ret[valid_syms].corr(method='pearson', min_periods=CORR_MIN_SAMPLES)
        corr = corr.reindex(index=symbols, columns=symbols)
        return corr
    
    except Exception as e:
        print(f"⚠️ compute_corr_matrix error: {e}")
        return pd.DataFrame()


def apply_correlation_boosts_with_logging(candidates, port_df, regime, ind_df=None):
    """
    Apply correlation-based boosts to buy candidates with CSV logging.
    
    Logic:
    - WIN_SPILLOVER: Portfolio stock profitable (>0%) AND candidate correlation > 0.40 → Boost
    - LOSS_HEDGE: Portfolio stock losing (<0%) AND candidate correlation <= -0.30 → Boost
    
    Returns modified candidates DataFrame.
    """
    if candidates is None or candidates.empty:
        return candidates
    
    if port_df is None or port_df.empty:
        print("   ℹ️ No portfolio positions for correlation boosting")
        return candidates
    
    try:
        # Build symbol lists
        candidate_syms = list(candidates['Symbol'].astype(str).unique())
        port_syms = list(port_df['Symbol'].astype(str).unique()) if not port_df.empty else []
        
        if not port_syms:
            return candidates
        
        # Compute correlation matrix
        all_syms = list(set(candidate_syms + port_syms))
        corr_matrix = compute_corr_matrix(all_syms)
        
        if corr_matrix.empty:
            print("   ⚠️ Could not compute correlation matrix")
            return candidates
        
        # Save correlation matrix
        try:
            corr_matrix.to_csv(CORR_FILE)
            print(f"   📸 Correlation matrix saved → {CORR_FILE}")
        except Exception:
            pass
        
        # Initialize boost columns
        candidates = candidates.copy()
        if 'Boost_Factor' not in candidates.columns:
            candidates['Boost_Factor'] = 0.0
        if 'Boost_Reason' not in candidates.columns:
            candidates['Boost_Reason'] = ''
        
        # Determine score column
        score_col = 'Total_Score_ML' if 'Total_Score_ML' in candidates.columns else 'Total_Score'
        
        boost_count = 0
        log_rows = []
        
        # Initialize log file header if needed
        if not os.path.exists(CORR_LOG_FILE):
            with open(CORR_LOG_FILE, 'w') as f:
                f.write("Timestamp,Candidate,BaseScore,BoostAmt,FinalScore,AnchorStock,AnchorPnL,Correlation,Regime\n")
        
        print(f"\n🔗 Correlation Boosting (Thresholds: +{POS_CORR_THRESH} / {NEG_CORR_THRESH})...")
        
        # Process each portfolio position
        for _, row in port_df.iterrows():
            held_sym = str(row.get('Symbol', ''))
            if not held_sym or held_sym not in corr_matrix.index:
                continue
            
            # Get P&L percentage
            try:
                buy_price = float(row.get('Buy_Price', 0))
                current_price = float(row.get('Current_Price', row.get('Price', buy_price)))
                if buy_price > 0:
                    pnl_pct = (current_price - buy_price) / buy_price
                else:
                    pnl_pct = 0.0
            except Exception:
                pnl_pct = 0.0
            
            # Get correlations with this holding
            stock_corrs = corr_matrix.loc[held_sym]
            
            # Check each candidate
            for cand_sym in candidate_syms:
                if cand_sym not in stock_corrs.index or cand_sym == held_sym:
                    continue
                
                correlation = float(stock_corrs[cand_sym])
                should_boost = False
                boost_type = ""
                
                # LOGIC 1: WIN_SPILLOVER
                if pnl_pct > 0 and correlation > POS_CORR_THRESH:
                    should_boost = True
                    boost_type = "WIN_SPILLOVER"
                
                # LOGIC 2: LOSS_HEDGE
                elif pnl_pct < 0 and correlation <= NEG_CORR_THRESH:
                    should_boost = True
                    boost_type = "LOSS_HEDGE"
                
                if should_boost:
                    # Calculate boost amount
                    if correlation > 0:
                        boost_amt = BASE_BOOST * (correlation / POS_CORR_THRESH)
                    else:
                        boost_amt = BASE_BOOST * (abs(correlation) / abs(NEG_CORR_THRESH))
                    
                    # Cap individual boost at 25%
                    boost_amt = min(boost_amt, 0.25)
                    
                    # Apply boost
                    idx = candidates[candidates['Symbol'] == cand_sym].index
                    if len(idx) == 0:
                        continue
                    
                    candidates.loc[idx, 'Boost_Factor'] += boost_amt
                    candidates.loc[idx, 'Boost_Reason'] += f" {boost_type}({held_sym}:{correlation:.2f})"
                    boost_count += 1
                    
                    # Print boost event
                    base_score = float(candidates.loc[idx, score_col].iloc[0])
                    print(f"   ⚡ {boost_type}: {cand_sym} +{boost_amt:.1%} (Corr {correlation:.2f} with {held_sym} {pnl_pct:+.1%})")
                    
                    # Log if score meets minimum
                    if base_score > MIN_SCORE_FOR_LOG:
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
            if score_col in candidates.columns:
                candidates[score_col] = candidates[score_col] * (1.0 + candidates['Boost_Factor'])
        
        # Summary
        if boost_count > 0:
            print(f"   📈 Applied {boost_count} correlation boosts across candidates")
        else:
            print(f"   ℹ️ No correlation boosts applied this cycle")
        
        # Write log entries
        if log_rows:
            with open(CORR_LOG_FILE, 'a') as f:
                f.writelines(log_rows)
            print(f"   📝 Logged {len(log_rows)} correlation boost events → {CORR_LOG_FILE}")
        
        return candidates
    
    except Exception as e:
        print(f"⚠️ Correlation Boosting Failed: {e}")
        import traceback
        traceback.print_exc()
        return candidates


def get_active_weights_for_regime(regime):
    """
    Return the appropriate weights dictionary based on market regime.
    BULL regimes use weights_buyup, BEAR/NEUTRAL use weights_ml.
    """
    if regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL'):
        print(f"📊 Using BUYUP weights for {regime} regime")
        return weights_buyup, TOTAL_SCORE_BUYUP_COL
    else:
        print(f"📊 Using ML weights for {regime} regime")
        return weights_ml, TOTAL_SCORE_ML_COL


## ===========================
# SECTION 2: HISTORICAL SETUP WITH SCORING
# ===========================
# Constants
RETRIES = 3
RETRY_DELAY = 2  # seconds
REQUEST_DELAY = 0.5  # seconds
MIN_DATA_POINTS = 25

# === Load symbols ===
print(f"📥 Fetching {PRIMARY_INDEX} symbols from PyPSX...")
try:
    # Fetch KMI30 constituents dynamically
    kmi30_df = pypsx.index_constituents(PRIMARY_INDEX)
    if not kmi30_df.empty and 'Symbol' in kmi30_df.columns:
        tickers = kmi30_df['Symbol'].dropna().unique().tolist()
        print(f"✅ Loaded {len(tickers)} symbols from {PRIMARY_INDEX}")
        # Create a dummy df_stocks for compatibility
        df_stocks = pd.DataFrame({'Symbol': tickers})
    else:
        raise ValueError("Empty index constituents")
except Exception as e:
    print(f"⚠️ Failed to fetch {PRIMARY_INDEX} symbols: {e}")
    print("   Fallback to CSV...")
    df_stocks = pd.read_csv(STOCK_CSV)
    tickers = df_stocks['Symbol'].dropna().unique().tolist()
ind_rows, price_rows, failed_symbols = [], [], []

print("📥 Downloading 2y data from PyPSX...")

for sym in tqdm(tickers):
    success = False

    for attempt in range(RETRIES):
        try:
            data = download_psx_data(
                symbol=sym,
                period='2y',
                interval='1d'
            )

            if data.empty or len(data) < MIN_DATA_POINTS:
                raise ValueError("Data too short or empty")

            data.dropna(inplace=True)

            # Check for required columns
            required_columns = ['Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                raise ValueError(f"Missing essential columns: {missing_columns}")

            # Get Close and Volume (always required)
            close = data['Close'].astype(float)
            volume = data['Volume'].astype(float)
            
            # Handle missing High/Low columns (use Close as fallback)
            if 'High' in data.columns:
                high = data['High'].astype(float)
            else:
                high = close.copy()
            
            if 'Low' in data.columns:
                low = data['Low'].astype(float)
            else:
                low = close.copy()
                
            # Ensure 'Open' exists for Gap detection later
            if 'Open' not in data.columns:
                data['Open'] = close.copy()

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

            # Stochastic RSI (using close since your RSI is already 14)
            stoch = StochasticOscillator(close=close, high=high, low=low, window=14)
            stoch_rsi = stoch.stoch()

            # OBV
            obv = OnBalanceVolumeIndicator(close=close, volume=volume)
            obv_val = obv.on_balance_volume()

            # Gap Up Detection (last open vs previous close)
            gap_up = int((data['Open'].iloc[-1] - data['Close'].iloc[-2]) / data['Close'].iloc[-2] > 0.02)

            last = data.iloc[-1]
            last_rsi = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50
            # --- 21-day daily return moments (mu, sigma)
            returns_daily = close.pct_change().dropna()
            # fallback to 0 if not enough data
            mu_21d = float(returns_daily.tail(21).mean()) if not returns_daily.empty else 0.0
            sigma_21d = float(returns_daily.tail(21).std()) if not returns_daily.empty else 0.0
            # === Scoring Conditions ===
            # === Scoring Conditions (merged ML + Buying-on-Up indicators) ===
            try:
                last_close = float(last['Close'])
                last_open = float(last.get('Open', last_close))
                # vol_avg_5d exists above as vol_avg_5d (variable name vol_avg_5d earlier)
                vol_ratio_5d = float(volume.iloc[-1] / vol_avg_5d.iloc[-1]) if (
                            vol_avg_5d.iloc[-1] and vol_avg_5d.iloc[-1] > 0) else 1.0

                conditions = {
                    # trend
                    'C_SMA3_gt_SMA20': int(last_close > sma20.iloc[-1]),
                    'C_SMA20_gt_SMA50': int(sma20.iloc[-1] > sma50.iloc[-1]),

                    # returns / momentum variants (both styles)
                    'C_Ret5d_in_range': int(-2.5 < ret5d.iloc[-1] < 0),  # ML-style
                    'C_Ret5d_positive': int(ret5d.iloc[-1] > 0),  # BuyUp-style
                    'C_5d_Positive_Momentum': int(ret5d.iloc[-1] > 2.0),  # tuned threshold (keep your >2%)

                    # ATR / volatility - INVERTED: reward high ATR for day trading/short-term swings in PSX
                    'C_ATR_not_too_high': int((atr14.iloc[-1] / last_close) >= 0.02),  # >2% ATR is good for movers

                    # volume signals (100k threshold for PSX liquidity)
                    'C_Volume_gt_250k': int(avg_vol.iloc[-1] > 100000),
                    'C_Positive_Volume_Spike': int(vol_ratio_5d > 1.4),  # >40% above 5d avg
                    'C_3d_Volume_Spike': int(vol_spike),

                    # price filters - minimum Rs.5, no upper limit
                    'C_Price_in_range': int(last_close >= 5),
                    'C_Intraday_Up': int(last_close > last_open),

                    # RSI flavors
                    'C_RSI_neutral': int(45 < last_rsi < 55),
                    'C_RSI_Bullish': int(last_rsi > 60),

                    # MACD / BB / Stoch
                    'MACD_Bullish': int(macd_diff.iloc[-1] > 0 and macd_diff.iloc[-2] <= 0),
                    'BB_Breakout': int(close.iloc[-1] > bb_upper.iloc[-1]),
                    'StochRSI_Bull': int(stoch_rsi.iloc[-1] > 0.8),

                    # OBV / gap
                    'OBV_Positive': int(obv_val.iloc[-1] > obv_val.iloc[-5]) if len(obv_val) >= 5 else int(
                        obv_val.iloc[-1] > 0),
                    'Gap_Up': gap_up,

                    # compatibility
                    'C_3d_Volume_Spike': int(vol_spike)
                }
            except Exception as e:
                print(f"⚠️ conditions evaluation error for {sym}: {e}")
                conditions = {k: 0 for k in list(default_weights.keys())}

            # === Add to indicator rows ===
            ind_rows.append({
                'Symbol': sym,
                'Date': data.index[-1].strftime('%Y-%m-%d'),
                'Price': round(float(last['Close']), 2),
                'SMA_3': round(float(sma3.iloc[-1]), 2),
                'SMA_20': round(float(sma20.iloc[-1]), 2),
                'SMA_50': round(float(sma50.iloc[-1]), 2),
                'ATR_14': round(float(atr14.iloc[-1]), 2),
                'Ret_5d': round(float(ret5d.iloc[-1]), 2),
                'Avg_Vol': int(avg_vol.iloc[-1]),
                'RSI_14': round(float(last_rsi), 2),
                'MACD_Diff': round(float(macd_diff.iloc[-1]), 4),
                'StochRSI': round(float(stoch_rsi.iloc[-1]), 2),
                'OBV': round(float(obv_val.iloc[-1]), 2),
                'BB_Upper': round(float(bb_upper.iloc[-1]), 2),
                'BB_Lower': round(float(bb_lower.iloc[-1]), 2),
                'Gap_Up': gap_up,
                'MACD_Bullish': conditions['MACD_Bullish'],
                'BB_Breakout': conditions['BB_Breakout'],
                'StochRSI_Bull': conditions['StochRSI_Bull'],
                'OBV_Positive': conditions['OBV_Positive'],
                'Ret_3d': round(float(ret3d.iloc[-1]), 2),
                'Vol_Spike_Ratio': round(float(volume.iloc[-1] / vol_avg_5d.iloc[-1]), 2),
                'Mu_21d': round(mu_21d, 6),
                'Sigma_21d': round(sigma_21d, 6),

                **conditions,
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


    def _binary_score_row(row, bw_map):
        s = 0.0
        for cond_k, w in bw_map.items():
            try:
                s += float(row.get(cond_k, 0)) * float(w)
            except Exception:
                s += 0.0
        return s


    # compute binary parts
    today_df['binary_ml'] = today_df.apply(lambda r: _binary_score_row(r, binary_weights_ml), axis=1)
    today_df['binary_buyup'] = today_df.apply(lambda r: _binary_score_row(r, binary_weights_buyup), axis=1)

    # normalization denominators
    denom_ml = sum(binary_weights_ml.values()) + w_mu_ml + w_sigma_ml
    denom_buy = sum(binary_weights_buyup.values()) + w_mu_buy + w_sigma_buy
    denom_ml = denom_ml if denom_ml > 0 else 1.0
    denom_buy = denom_buy if denom_buy > 0 else 1.0

    # final normalized Total_Score columns (rounded)
    today_df[TOTAL_SCORE_ML_COL] = today_df.apply(
        lambda r: round(
            (r['binary_ml'] + w_mu_ml * float(r['mu_score']) + w_sigma_ml * float(r['sigma_score'])) / denom_ml, 4),
        axis=1
    )
    today_df[TOTAL_SCORE_BUYUP_COL] = today_df.apply(
        lambda r: round(
            (r['binary_buyup'] + w_mu_buy * float(r['mu_score']) + w_sigma_buy * float(r['sigma_score'])) / denom_buy,
            4),
        axis=1
    )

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

    if 'Total_Score' not in combined_ind.columns:
        combined_ind['Total_Score'] = combined_ind.get('Total_Score', 0.0)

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
    dynamic_thresh = max(0.65, top_picks['Total_Score'].quantile(0.85))  # top 15% or at least 0.65
    top_picks = top_picks[top_picks['Total_Score'] >= dynamic_thresh]
else:
    top_picks = pd.DataFrame()  # keep consistent type if empty



if not top_picks.empty:
    print("\n⭐ Stocks with Total_Score >= 0.70:")
    print(top_picks[['Symbol', 'Price', 'Total_Score']].sort_values(by='Total_Score', ascending=False).to_string(index=False))
else:
    print("\n⚠️ No stocks found with a score >= 0.70.")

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


def compute_corr_matrix(symbols, lookback_days=CORR_LOOKBACK_DAYS, min_periods=10):
    """Compute Pearson correlation matrix of daily returns for symbols using OHLCV_CSV."""
    try:
        pivot = _safe_read_ohlcv(symbols, lookback_days)
        if pivot.empty:
            return pd.DataFrame()
        ret = pivot.pct_change().dropna(how='all')
        if ret.shape[0] < min_periods:
            return pd.DataFrame()
        ret = ret.tail(lookback_days)
        corr = ret.corr(method='pearson')
        # ensure all symbols exist
        for s in symbols:
            if s not in corr.columns:
                corr[s] = np.nan
            if s not in corr.index:
                corr.loc[s] = np.nan
        corr = corr.reindex(index=symbols, columns=symbols)
        return corr
    except Exception as e:
        print(f"⚠️ compute_corr_matrix error: {e}")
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
        now_ts = datetime.utcnow().timestamp()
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
        now_ts = datetime.utcnow().timestamp()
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
CORR_CACHE_TTL_MIN = 20  # TTL in minutes aligned with your loop cadence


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
            # nothing to do
            return top_buy_candidates

        # load counters if not provided
        if counters is None:
            counters = _load_corr_counters() or {}

        # find winners & losers from port_df
        winners = []
        losers = []
        try:
            for _, r in (port_df or pd.DataFrame()).iterrows():
                sym = str(r.get('Symbol', ''))
                try:
                    unreal_pct = float(r.get('Unrealized_Pct', 0.0))
                except Exception:
                    unreal_pct = 0.0
                if unreal_pct >= PROFIT_THRESH:
                    winners.append(sym)
                elif unreal_pct <= LOSS_THRESH:
                    losers.append(sym)
        except Exception:
            winners = []
            losers = []

        # Prepare boost column
        if 'Corr_Boost' not in top_buy_candidates.columns:
            top_buy_candidates['Corr_Boost'] = 0.0

        # For winners: boost their top-N positively correlated candidate syms
        for w in winners:
            if w not in corr_df.index:
                continue
            row = corr_df.loc[w].drop(labels=[w], errors='ignore').dropna()
            if row.empty:
                continue
            # absolute order: top positive by magnitude defined by positive value
            top_pos = row[row > 0].sort_values(ascending=False).head(CORR_TOP_N)
            for other_sym, corr_val in top_pos.items():
                if other_sym not in candidate_syms:
                    continue
                # incremental boost scaled by corr and regime multiplier and capped
                boost = min(CORR_BOOST_MAX_MULT, CORR_INCREMENT * abs(corr_val) * regime_mult)
                # increase counters and persist later
                increase_corr_counter(counters, other_sym, boost)
                # apply boost multiplicatively on Total_Score
                idxs = top_buy_candidates[top_buy_candidates['Symbol'] == other_sym].index
                if not idxs.empty:
                    for i in idxs:
                        top_buy_candidates.at[i, 'Corr_Boost'] += boost
                        top_buy_candidates.at[i, 'Total_Score'] = float(top_buy_candidates.at[i, 'Total_Score']) * (1.0 + boost)

        # For losers: boost candidates that are negatively correlated to the loser (i.e., sort ascending)
        for L in losers:
            if L not in corr_df.index:
                continue
            row = corr_df.loc[L].drop(labels=[L], errors='ignore').dropna()
            if row.empty:
                continue
            top_neg = row.sort_values(ascending=True).head(CORR_TOP_N)  # most negative first
            for other_sym, corr_val in top_neg.items():
                if other_sym not in candidate_syms:
                    continue
                boost = min(CORR_BOOST_MAX_MULT, CORR_INCREMENT * abs(corr_val) * regime_mult)
                increase_corr_counter(counters, other_sym, boost)
                idxs = top_buy_candidates[top_buy_candidates['Symbol'] == other_sym].index
                if not idxs.empty:
                    for i in idxs:
                        top_buy_candidates.at[i, 'Corr_Boost'] += boost
                        top_buy_candidates.at[i, 'Total_Score'] = float(top_buy_candidates.at[i, 'Total_Score']) * (1.0 + boost)

        # Persist counters after modifications
        try:
            _save_corr_counters(counters)
        except Exception as e:
            print(f"⚠️ Could not save corr counters: {e}")

        # Keep Total_Score normalized-ish: clip to <= 1.0 to avoid runaway values
        if 'Total_Score' in top_buy_candidates.columns:
            top_buy_candidates['Total_Score'] = top_buy_candidates['Total_Score'].clip(upper=1.0)

        return top_buy_candidates

    except Exception as e:
        print(f"⚠️ apply_correlation_boosts error: {e}")
        return top_buy_candidates
# =========================================================
# === NEW HELPER: EWMC Correlation & Safe Execution ===
# =========================================================
def compute_ewmc_matrix(price_csv=None, halflife=None):
    """
    Compute Exponentially Weighted Moving Correlation (EWMC) matrix.
    """
    try:
        if price_csv is None:
            price_csv = globals().get('OHLCV_CSV', str(SCRIPT_DIR / 'stock_prices_volume.csv'))
        if halflife is None:
            halflife = globals().get('EWMA_HALFLIFE_DAYS', 20)
            
        if not os.path.exists(price_csv):
            print(f"⚠️ EWMC: Price file {price_csv} not found")
            return pd.DataFrame()
            
        df = pd.read_csv(price_csv, parse_dates=['Date'])
        pivot = df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
        
        # Calculate daily returns first
        returns = pivot.pct_change().dropna()
        
        if returns.shape[0] < 20:
            return pd.DataFrame()
        
        # Compute EWMC using halflife
        ewm_corr = returns.ewm(halflife=halflife, min_periods=20).corr()
        
        # The result is a MultiIndex (Date, Symbol) x Symbol. Get LAST slice.
        latest_date = ewm_corr.index.get_level_values(0).max()
        latest_matrix = ewm_corr.loc[latest_date]
        
        # Clean up NaN/Inf values
        latest_matrix = latest_matrix.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        return latest_matrix
        
    except Exception as e:
        print(f"⚠️ EWMC Calc Failed: {e}")
        return pd.DataFrame()


def apply_ewmc_boosts(candidates, port_df, price_csv=None, boost_pct=None):
    """
    Apply EWMC boosts using Momentum-Hedge Hybrid strategy.
    Saves daily correlation matrix to DAILY_CORR_FILE.
    """
    try:
        if price_csv is None:
            price_csv = globals().get('OHLCV_CSV', str(SCRIPT_DIR / 'stock_prices_volume.csv'))
        
        # Use global constants with fallbacks
        if boost_pct is None:
            boost_pct = globals().get('CORR_BOOST_PCT', 0.15)
        top_n = globals().get('CORR_TOP_N_TARGETS', 5)
        # Use 0.50 as default if not defined
        base_score_min = globals().get('CORR_BASE_SCORE_MIN', 0.50)
        boost_cap = globals().get('CORR_BOOST_CAP', 0.40)
        daily_corr_file = globals().get('DAILY_CORR_FILE', str(SCRIPT_DIR / 'daily_correlations.csv'))
        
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
            if not sym: continue
            
            try:
                bp = float(pos.get('Buy_Price', 0))
                if bp <= 0: continue
                # Get current price
                curr = None
                try:
                    if 'Current_Price' in pos:
                         curr = float(pos['Current_Price'])
                    elif 'api' in globals():
                        trade = api.get_latest_trade(sym)
                        curr = float(trade.price) if hasattr(trade, 'price') else float(trade._raw['p'])
                    else:
                        curr = bp
                except Exception:
                    curr = bp
                
                if curr is None or curr <= 0: continue
                pnl_pct = (curr - bp) / bp
            except Exception:
                continue
                
            if sym not in corr_matrix.index:
                continue
                
            # Get correlations for this holding (drop self-correlation)
            stock_corrs = corr_matrix[sym].drop(index=sym, errors='ignore')
            
            if pnl_pct > 0:
                # WINNER: Boost top N MOST positively correlated (Momentum/Sympathy)
                top_targets = stock_corrs.sort_values(ascending=False).head(top_n)
                reason_tag = f"Corr({sym} +{pnl_pct:.1%})"
                print(f"   📈 {sym} WINNER (+{pnl_pct:.1%}) - checking top {top_n} correlated...")
                
                for target, corr_val in top_targets.items():
                    if corr_val < 0.4: continue
                    if target in port_df['Symbol'].values: continue
                    
                    target_rows = candidates[candidates['Symbol'] == target]
                    if target_rows.empty: continue
                    
                    s_col = TOTAL_SCORE_ML_COL if TOTAL_SCORE_ML_COL in target_rows.columns else 'Total_Score'
                    base_score = float(target_rows[s_col].iloc[0])
                    
                    if base_score < base_score_min: continue
                        
                    print(f"   ⚡ Boost {target} (Corr {corr_val:.2f}) → {reason_tag}")
                    if target not in boost_map: boost_map[target] = (0.0, [])
                    old_boost, reasons = boost_map[target]
                    boost_map[target] = (old_boost + boost_pct, reasons + [reason_tag])
                    
            elif pnl_pct < 0:
                # LOSER: Boost top N MOST negatively correlated (Hedge)
                top_targets = stock_corrs.sort_values(ascending=True).head(top_n)
                reason_tag = f"Hedge({sym} {pnl_pct:.1%})"
                print(f"   📉 {sym} LOSER ({pnl_pct:.1%}) - checking top {top_n} anti-correlated... [min corr: {top_targets.min():.2f}]")
                
                for target, corr_val in top_targets.items():
                    if corr_val > -0.3: continue
                    if target in port_df['Symbol'].values: continue
                    
                    target_rows = candidates[candidates['Symbol'] == target]
                    if target_rows.empty: continue

                    s_col = TOTAL_SCORE_ML_COL if TOTAL_SCORE_ML_COL in target_rows.columns else 'Total_Score'
                    base_score = float(target_rows[s_col].iloc[0])
                    
                    if base_score < base_score_min: continue
                        
                    print(f"   🛡️ Hedge {target} (Corr {corr_val:.2f}) → {reason_tag}")
                    if target not in boost_map: boost_map[target] = (0.0, [])
                    old_boost, reasons = boost_map[target]
                    boost_map[target] = (old_boost + boost_pct, reasons + [reason_tag])
        
        # Apply boosts with cap
        boosted_count = 0
        for sym, (boost_amt, reasons) in boost_map.items():
            if sym in candidates['Symbol'].values:
                capped_boost = min(boost_amt, boost_cap)
                idx = candidates[candidates['Symbol'] == sym].index
                
                # IMPORTANT: Boost BOTH score columns so correlation works in all regimes
                # BULL uses BUYUP scores, BEAR/NEUTRAL use ML scores
                boosted_any = False
                
                # Boost ML score if available
                if TOTAL_SCORE_ML_COL in candidates.columns:
                    old_ml = float(candidates.loc[idx, TOTAL_SCORE_ML_COL].iloc[0])
                    new_ml = old_ml * (1.0 + capped_boost)
                    candidates.loc[idx, TOTAL_SCORE_ML_COL] = new_ml
                    boosted_any = True
                
                # Boost BUYUP score if available (for BULL markets)
                if TOTAL_SCORE_BUYUP_COL in candidates.columns:
                    old_buyup = float(candidates.loc[idx, TOTAL_SCORE_BUYUP_COL].iloc[0])
                    new_buyup = old_buyup * (1.0 + capped_boost)
                    candidates.loc[idx, TOTAL_SCORE_BUYUP_COL] = new_buyup
                    boosted_any = True
                
                # Fallback to Total_Score if neither available
                if not boosted_any and 'Total_Score' in candidates.columns:
                    old_score = float(candidates.loc[idx, 'Total_Score'].iloc[0])
                    new_score = old_score * (1.0 + capped_boost)
                    candidates.loc[idx, 'Total_Score'] = new_score
                
                candidates.loc[idx, 'Corr_Boost'] = capped_boost
                candidates.loc[idx, 'Corr_Reason'] = ' | '.join(reasons)
                boosted_count += 1
                
        if boosted_count > 0:
            print(f"   📊 {boosted_count} candidates received correlation boosts")
        else:
            print("   ℹ️ No correlation boosts applied this cycle")
            
        return candidates

    except Exception as e:
        print(f"⚠️ apply_ewmc_boosts error: {e}")
        return candidates


# ===========================
# SECTION 3: Portfolio Setup
# ===========================
if os.path.exists(PORTFOLIO):
    port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date'])
else:
    port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])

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

    sell_trades = trades[trades['Action'] == 'SELL']

    # Initialize deltas for all currently-known weight keys (avoids KeyError)
    deltas = {k: 0.0 for k in weights.keys()}

    for _, row in sell_trades.iterrows():
        sym = row.get('Symbol')
        time_str = row.get('Time')

        # tolerate different column names for PnL/spread in trade log
        try:
            pnl = float(row.get('Spread', row.get('PnL', 0.0)))
        except Exception:
            pnl = 0.0

        # safely parse trade date (fall back if missing)
        trade_date = None
        try:
            if pd.notna(time_str):
                trade_date = pd.to_datetime(time_str).strftime('%Y-%m-%d')
        except Exception:
            trade_date = None

        if not sym or not trade_date:
            # skip rows with missing symbol or date
            continue

        # Look up indicator row for that symbol & date
        match = indicators[(indicators['Symbol'] == sym) & (indicators['Date'] == trade_date)]
        if match.empty:
            continue

        match = match.iloc[0]

        # Only update the binary condition keys (those defined in default_weights)
        # Continuous features (Mu_21d / Sigma_21d) are handled by the continuous perf updater.
        for cond in default_weights.keys():
            try:
                # accept either numeric 0/1 or boolean True/False in the indicators file
                val = match.get(cond, 0)
                if int(val) == 1:
                    # small additive credit/debit depending on PnL sign
                    deltas[cond] += (0.05 if pnl > 0 else -0.05)
            except Exception:
                # any problem reading the single condition -> skip it
                continue

    # Diagnostic: report non-zero deltas (optional)
    nonzero = {k: v for k, v in deltas.items() if abs(v) > 1e-9}
    if nonzero:
        print(f"[LEARN] Updated deltas from trade history: {nonzero}")

except FileNotFoundError:
    print(f"[LEARN] trades or indicators file missing, skipping trade-based learning.")
except Exception as e:
    print(f"[LEARN] unexpected learning error: {e}")
# -------------------------------------------------------------------------------


    # Update weights
    # === Volatile indicators (learn faster)
    volatile_indicators = ['MACD_Bullish', 'BB_Breakout', 'StochRSI_Bull', 'Gap_Up']

    for k in weights:
        change = deltas[k]
        # Faster learning for volatile indicators
        if k in volatile_indicators:
            change *= 1.5  # 50% faster adjustment

        new_weight = weights[k] + change
        weights[k] = round(min(2.0, max(0.05, new_weight)), 3)


    # Save
    with open(WEIGHTS_FILE, 'w') as f:
        json.dump(weights, f, indent=2)
    print("🧠 Weights updated based on trade performance.")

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
        if hasattr(api, "list_positions"):
            try:
                positions = api.list_positions()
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
                    'Buy_Date': datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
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
                        'Buy_Date': datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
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
    """Return best-effort current price for sym (float) using api then yfinance fallback."""
    price = None
    try:
        price = float(api.get_latest_trade(sym)._raw['p'])
        return price
    except Exception:
        pass
    try:
        tdf = yf.download(tickers=sym, period='2d', interval='1m', progress=False, threads=False)
        if tdf is not None and not tdf.empty:
            return float(tdf['Close'].ffill().iloc[-1])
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
    try:
        # ensure strings for prices if using certain APIs
        order = api.submit_order(symbol=sym, qty=qty, side='sell', type='limit',
                                 time_in_force='day', limit_price=str(round(limit_price, 4)))
        return order
    except Exception as e:
        raise


def submit_market_sell(sym, qty):
    """Submit a market sell order for immediate execution. Returns order object or raises."""
    try:
        order = api.submit_order(symbol=sym, qty=qty, side='sell', type='market', time_in_force='day')
        return order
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
    TRAIL_ATR_MULT = float(globals().get('TRAILING_ATR_MULT', 0.75))   # trailing = price - TRAIL_ATR_MULT * ATR
    INIT_STOP_ATR_MULT = float(globals().get('STOP_ATR_MULT', 1.5))    # for reference if needed
    PARTIAL_TP_DEFAULT_PCT = float(globals().get('PARTIAL_TP_PCT', 0.06))  # 6% default if not set per position
    PARTIAL_TP_RATIO_DEFAULT = float(globals().get('PARTIAL_TP_RATIO', 0.25))  # 25% of position
    MAX_DAYS_HELD = int(globals().get('MAX_DAYS_HELD', 7))  # Force sell after 7 days max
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
            days_held = (pd.Timestamp(datetime.utcnow().date()) - pd.to_datetime(buy_date).normalize()).days if buy_date is not None else 0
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
                        order = submit_market_sell(sym, qty=remaining_qty)
                        append_trade_log({'Symbol': sym, 'Action': 'STOP_SELL', 'Qty': remaining_qty, 'Price': cur_price,
                                          'Value': round(remaining_qty * cur_price, 2), 'Reason': reason,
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
                        order = submit_market_sell(sym, qty=remaining_qty)
                        append_trade_log({'Symbol': sym, 'Action': 'DAYS_HELD_SELL', 'Qty': remaining_qty, 'Price': cur_price,
                                          'Value': round(remaining_qty * cur_price, 2), 'Reason': reason,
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

    perf_df = pd.DataFrame(condition_stats)
    perf_df = perf_df.sort_values(by="Win_Rate_%", ascending=False)
    perf_df.to_csv(str(SCRIPT_DIR / "condition_performance.csv"), index=False)
    print("📊 Saved condition performance leaderboard → condition_performance.csv")

except Exception as e:
    print(f"❌ Leaderboard error: {e}")

def approve_sell(sym, buy_date, reason="Banking", hold_buffer_days=0.25):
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


def mine_weekly_patterns(indicator_file=IND_CSV, output_file=str(SCRIPT_DIR / "weekly_success_patterns.csv")):
    try:
        df = pd.read_csv(indicator_file, parse_dates=['Date'])
        condition_cols = list(default_weights.keys())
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

            monday_conditions = []
            for col in condition_cols:
                if col in monday_row:
                     val = monday_row[col]
                     monday_conditions.append(int(val) if pd.notna(val) else 0)
                else:
                     monday_conditions.append(0)
            
            top_performers.append({
                'Symbol': symbol,
                'Return': weekly_return,
                'Monday_Conditions': tuple(monday_conditions)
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
            indicator_counts = {col: 0 for col in condition_cols}
            for stock in top_15:
                for i, col in enumerate(condition_cols):
                    if stock['Monday_Conditions'][i] == 1:
                        indicator_counts[col] += 1

            for col, count in indicator_counts.items():
                if count >= 5:  # appeared in >33% of top performers
                    boost_factor = 1 + (count / 15) * 0.3
                    weights[col] = min(2.0, weights[col] * boost_factor)
                    weights[col] = round(weights[col], 4)
                    print(f"🚀 Boosted {col} by {((boost_factor - 1) * 100):.1f}% (appeared {count}/15 times)")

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

    try:
        positions = api.list_positions()
    except Exception as e:
        print(f"⚠️ Could not fetch Alpaca positions: {e}")
        positions = []

    top_symbols = set(top_buy_candidates['Symbol'].tolist()) if (
        top_buy_candidates is not None and not top_buy_candidates.empty) else set()

    for pos in positions:
        sym = pos.symbol
        try:
            available_qty = float(pos.qty)
            live_price = float(pos.current_price)
            avg_entry = float(getattr(pos, 'avg_entry_price', 0.0) or 0.0)
        except Exception:
            print(f"⚠️ Skipping {sym}: could not read position values")
            continue

        if sym in top_symbols:
            print(f"⏭ Skipping {sym} (in top buy candidates)")
            continue

        if avg_entry == 0.0 and sym in port_df['Symbol'].values:
            try:
                avg_entry = float(port_df.loc[port_df['Symbol'] == sym, 'Buy_Price'].iloc[0])
            except:
                avg_entry = 0.0

        total_pnl = round((live_price - avg_entry) * available_qty, 2) if avg_entry != 0 else 0.0
        gain_pct = ((live_price - avg_entry) / avg_entry * 100) if avg_entry else 0.0

        if total_pnl <= 0:
            print(f"⏭ Skipping {sym}: not profitable (PnL {total_pnl:.2f})")
            continue

        buy_date = None
        if sym in port_df['Symbol'].values:
            buy_date = port_df.loc[port_df['Symbol'] == sym, 'Buy_Date'].iloc[0]
        if not approve_sell(sym, buy_date, reason="Banking"):
            continue

        try:
            # ✅ Safe clamping and rounding
            safe_qty = Decimal(str(available_qty)).quantize(Decimal('0.000001'), rounding=ROUND_DOWN)
            if safe_qty <= 0:
                print(f"⚠️ Skipping {sym} — no sellable qty for banking")
                continue

            api.submit_order(
                symbol=sym,
                side='sell',
                type='market',
                qty=float(safe_qty),
                time_in_force='day'
            )
            print(f"✅ Sold {safe_qty} shares of {sym} for banking (Gain: {gain_pct:.2f}%)")

            banked_cash = round(banked_cash + total_pnl, 2)
            with open(banked_file, "w") as f:
                f.write(str(banked_cash))

            now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open(TRADES_LOG, 'a') as f:
                f.write(f"SELL,{sym},{now_str},{live_price},{safe_qty},Banking,{total_pnl}\n")

            if sym in port_df['Symbol'].values:
                port_df = port_df[port_df['Symbol'] != sym]
                port_df.to_csv(PORTFOLIO, index=False)
                print(f"🗑 Removed {sym} from portfolio.csv")

            # Record trade and save state
            api.trades.append({
                'timestamp': datetime.now().isoformat(),
                'symbol': sym,
                'side': 'SELL',
                'quantity': float(safe_qty),
                'price': live_price,
                'pnl_realized': total_pnl
            })
            api.save_state()
            api.update_dashboard(dashboard_handle)

            try:
                recalc_used_avail()
            except Exception:
                pass

        except Exception as e:
            print(f"❌ Could not bank {sym}: {e}")

    print(f"💰 Banking run complete. Total banked cash: ${banked_cash:.2f}")


##Dashboard##
# === Create Weekly Top Strategies CSV
top_df = perf_df.sort_values(by="Win_Rate_%", ascending=False).head(3)
top_df.to_csv(str(SCRIPT_DIR / "top_strategies_weekly.csv"), index=False)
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

with open(str(SCRIPT_DIR / "dashboard.html"), "w", encoding='utf-8') as f:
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
    """
    Check if a symbol is tradable.
    For PSX paper trading via PyTrader, all symbols are tradable.
    Fractional shares are NOT supported - only whole shares.
    Returns True to allow trading, the bot handles whole share logic elsewhere.
    """
    try:
        # For PyTrader/PSX paper trading, symbols are always tradable
        # Fractional shares are not available on PSX, but we return True
        # because the bot will handle whole share sizing
        return True
    except Exception:
        return True  # Default to tradable for paper trading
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
        # Create empty portfolio file
        port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty', 'Trailing_Stop', 'Take_Target1', 'Take_Ratio1', 'Remaining_Qty'])
        port_df.to_csv(PORTFOLIO, index=False)
        print(f"📝 Created empty portfolio file: {PORTFOLIO}")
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
        log_path = str(SCRIPT_DIR / "weekly_pnl_log.csv")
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
import os
import json
from datetime import datetime, timezone
import yfinance as yf

REGIME_STATE_FILE = str(SCRIPT_DIR / "regime_state.json")

# Use pypsx for Pakistan Stock Exchange KMI30 index instead of yfinance
# KMI30 is the KSE-Meezan Islamic 30 Index
INDEX_CONFIG = {
    'KMI30': {'name': 'KMI30', 'ticker': 'KMI30'},  # PSX index via pypsx
}
PRIMARY_INDEX = 'KMI30'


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


def get_index_prev_open_via_yf(ticker='KMI30', lookback_days=7):
    """
    Fetch previous close and today's open for an index.
    Uses pypsx for PSX indices (KMI30, etc.) instead of yfinance.
    Returns: {'prev_close': float|None, 'today_open': float|None, 'daily': DataFrame|None}
    """
    try:
        # Use pypsx for PSX indices
        if ticker in ['KMI30', 'KSE100', 'KSE30', 'ALLSHR']:
            try:
                # Get index data from pypsx
                from datetime import date, timedelta
                end_date = date.today()
                start_date = end_date - timedelta(days=lookback_days + 5)
                
                # Try to get index constituents current value
                index_df = pypsx.index_constituents(ticker)
                if index_df is not None and not index_df.empty and 'Current' in index_df.columns:
                    # Use mean of constituent current prices as proxy for index
                    mean_price = index_df['Current'].mean()
                    prev_close = mean_price * 0.999  # Approximate prev close
                    today_open = mean_price * 0.9995  # Approximate today open
                    return {
                        'prev_close': float(prev_close) if prev_close else None,
                        'today_open': float(today_open) if today_open else None,
                        'daily': None
                    }
                else:
                    # Fallback: use first stock in KMI30 as proxy
                    kmi30_symbols = ['OGDC', 'PPL', 'HUBC', 'ENGRO', 'HBL']
                    for sym in kmi30_symbols:
                        try:
                            ticker_obj = pypsx.PSXTicker(sym)
                            hist = ticker_obj.get_historical(
                                start_date=start_date.strftime('%Y-%m-%d'),
                                end_date=end_date.strftime('%Y-%m-%d'),
                                show_progress=False
                            )
                            if hist is not None and not hist.empty and 'CLOSE' in hist.columns:
                                hist = hist.sort_index()
                                prev_close = float(hist['CLOSE'].iloc[-2]) if len(hist) >= 2 else None
                                today_open = float(hist['CLOSE'].iloc[-1]) if len(hist) >= 1 else None
                                return {
                                    'prev_close': prev_close,
                                    'today_open': today_open,
                                    'daily': hist
                                }
                        except Exception:
                            continue
            except Exception as e:
                print(f"⚠️ get_index_prev_open_via_yf: pypsx fetch failed for {ticker}: {e}")
            return {'prev_close': None, 'today_open': None, 'daily': None}
        
        # Fallback to yfinance for non-PSX indices
        daily = yf.download(tickers=ticker, period=f"{lookback_days}d", interval='1d',
                            progress=False, threads=False, auto_adjust=False)
        if daily is None or daily.empty:
            print(f"[YF] daily empty for {ticker}")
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
                if intraday is not None and not intraday.empty:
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


def get_market_regime(ind_df, index_key=PRIMARY_INDEX,
                      gap_thresh=GAP_THRESH, curr_thresh=CURR_THRESH,
                      breadth_col=TOTAL_SCORE_ML_COL, breadth_thresh_bull=BREADTH_THRESH_BULL, sigma_thresh=MARKET_SIGMA_THRESH):
    """
    Regime detection - delegates to the KMI30-based simple version.
    
    NOTE: The complex continuous scoring version was removed because it miscalculated
    gap percentages. The simple version (defined earlier in this file) uses:
    - prev_close from kmi30_history.csv
    - today_open from kmi30_history.csv (or live data)
    - current price from PSX Terminal
    
    And properly calculates day-change as (current - prev_close) / prev_close.
    
    Returns: (regime, diagnostics, state)
    """
    # The REAL get_market_regime function is defined earlier using KMI30 history + live price.
    # This stub keeps the old signature for backward compatibility but delegates to the simple version.
    state = load_regime_state()
    state = ensure_index_seeded(state, index_key)
    
    try:
        kmi30_data = get_kmi30_prev_open()
        prev_close = kmi30_data.get('prev_close')
        today_open = kmi30_data.get('today_open')
        current = kmi30_data.get('current')
        
        if prev_close is None:
            return "NEUTRAL", {'reason': 'no_prev_close'}, state
        
        # Use current if available, otherwise fall back to today_open
        current_price = current if current else today_open
        
        if current_price is None:
            return "NEUTRAL", {'reason': 'no_current_price'}, state
        
        # Calculate the important metric: Day Change vs Previous Close
        day_change_pct = (current_price - prev_close) / prev_close if prev_close > 0 else 0
        
        # Calculate gap (today_open vs prev_close) if we have today_open
        gap_pct = 0.0
        if today_open and prev_close > 0:
            gap_pct = (today_open - prev_close) / prev_close
        
        # Calculate intraday (current vs today_open) if we have both
        intraday_pct = 0.0
        if today_open and today_open > 0 and current_price:
            intraday_pct = (current_price - today_open) / today_open
        
        # Update state with current price
        _append_index_price(state, index_key, current_price)
        
        # SIMPLE REGIME SCORING based on day_change_pct
        # This is the KEY fix - directly use day_change_pct (1.1% should be BULL)
        score = 0
        
        # Day Change Score (Primary Factor - 50 pts max)
        if day_change_pct > 0.01:      # >1% up
            score += 50
        elif day_change_pct > 0.004:    # >0.4% up (was 0.5%)
            score += 35
        elif day_change_pct > 0.0015:    # >0.15% up (was 0.2%)
            score += 20
        elif day_change_pct > 0:        # Any positive
            score += 10
        elif day_change_pct < -0.01:    # >1% down
            score -= 30
        elif day_change_pct < -0.005:   # >0.5% down
            score -= 20
        elif day_change_pct < 0:        # Any negative
            score -= 10
        
        # Gap Score (Secondary Factor - 20 pts max)
        if gap_pct > 0.005:
            score += 10
        if gap_pct > 0.01:
            score += 10
        elif gap_pct < -0.005:
            score -= 10
        elif gap_pct < -0.01:
            score -= 10
        
        # Intraday Score (10 pts max)
        if intraday_pct > 0.003:
            score += 10
        elif intraday_pct < -0.003:
            score -= 10
        
        # INTRADAY CRASH PROTECTION
        if intraday_pct < INTRADAY_CRASH_THRESHOLD:
            print(f"📉 Intraday Crash Detected ({intraday_pct:.2%}) → FORCING BEAR")
            save_regime_state(state)
            return "BEAR", {'score': 0, 'reason': 'crash_detected', 'day_change_pct': round(day_change_pct*100, 2)}, state
        
        # Map score to regime
        if score >= 40:
            regime = "BULL"
        elif score >= 20:
            regime = "WEAK_BULL"
        elif score >= 0:
            regime = "NEUTRAL"
        else:
            regime = "BEAR"
        
        diagnostics = {
            'score': score,
            'day_change_pct': round(day_change_pct * 100, 2),
            'gap_pct': round(gap_pct * 100, 2),
            'intraday_pct': round(intraday_pct * 100, 2),
            'index_price': round(current_price, 2) if current_price else 0,
            'prev_close': round(prev_close, 2) if prev_close else 0,
            'today_open': round(today_open, 2) if today_open else 0
        }
        
        print(f"🛡️ Regime: {regime} (Score: {score}) | KMI30: {current_price:,.0f} | Day: {day_change_pct:+.2%} | Gap: {gap_pct:+.2%} | Intraday: {intraday_pct:+.2%}")
        save_regime_state(state)
        return regime, diagnostics, state
        
    except Exception as e:
        print(f"⚠️ Regime calculation error: {e}")
        return "NEUTRAL", {'reason': f'error: {e}'}, state
    """
    Regime detection (continuous scoring version).
    - Uses continuous scaled sub-scores for gap, momentum, and breadth (each in [0,1]).
    - Uses compute_breadth(ind_df, pivot=...) for breadth (falls back to price adv/dec).
    - If prev_close/today_open missing, attempts to fill from pivot (OHLCV) as a fallback.
    - Includes breadth-override: very strong breadth + any directional support => BULL.
    """
    # --- helper: scale positive moves into [0,1] with a cap ---
    def scale_positive(x, cap):
        try:
            x = float(x)
        except Exception:
            return 0.0
        if x <= 0:
            return 0.0
        return min(1.0, x / cap)

    # --- helper: scale breadth (median-based) -> [0,1], center at 0.5 -> 0, 1.0 -> 1.0
    def scale_breadth(b):
        try:
            b = float(b)
        except Exception:
            return 0.0
        # map 0.5 -> 0.0, 1.0 -> 1.0, <0.5 -> 0.0 (we only reward positive breadth)
        return max(0.0, min(1.0, (b - 0.5) / 0.5))

    # --- helper: check if indicator column(s) have sufficient non-null coverage
    def indicator_sufficient(ind_df_local, prefer_cols_local, threshold_frac=0.25):
        if ind_df_local is None or ind_df_local.empty:
            return False
        if not prefer_cols_local:
            return False
        for c in prefer_cols_local:
            if c and c in ind_df_local.columns:
                nonnull_frac = ind_df_local[c].notnull().mean()
                if nonnull_frac >= threshold_frac:
                    return True
        return False

    # load persistent small state
    state = load_regime_state()

    now_ts = datetime.now(timezone.utc).isoformat()
    idx_conf = INDEX_CONFIG.get(index_key, {'ticker': index_key})
    ticker = idx_conf.get('ticker', index_key)

    # Check if this is a PSX index (needs constituent-based calculation)
    PSX_INDICES = ['KMI30', 'KSE100', 'KSE30', 'ALLSHR', 'KMIALLSHR']
    is_psx_index = index_key.upper() in PSX_INDICES or ticker.upper() in PSX_INDICES

    # Try to obtain prev_close, today_open, and current price
    prev_close = None
    today_open = None
    curr_price = None
    price_df = None
    
    if is_psx_index:
        # Use constituent-based calculation for PSX indices
        try:
            kmi30_data = get_kmi30_prev_open()
            prev_close = kmi30_data.get('prev_close')
            today_open = kmi30_data.get('today_open')
            curr_price = kmi30_data.get('current')
            print(f"[REGIME] Using constituent-based KMI30: prev_close={prev_close}, today_open={today_open}, curr={curr_price}")
        except Exception as e:
            print(f"⚠️ get_kmi30_prev_open failed: {e}")
    else:
        # For non-PSX indices, use OHLCV CSV or yfinance
        try:
            if os.path.exists(OHLCV_CSV):
                price_df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
                df_idx = price_df[price_df['Symbol'] == ticker].sort_values('Date')
                if len(df_idx) >= 2:
                    prev_close = float(df_idx['Close'].iloc[-2])
                    today_open = float(df_idx['Open'].iloc[-1])
        except Exception:
            prev_close = None
            today_open = None
            price_df = None

        # current price (try Alpaca first, fallback to yfinance)
        try:
            curr_price = float(api.get_latest_trade(ticker)._raw['p'])
        except Exception:
            try:
                cur_df = yf.download(tickers=ticker, period='2d', interval='1m', progress=False, threads=False)
                if not cur_df.empty:
                    curr_price = float(cur_df['Close'].ffill().iat[-1])
            except Exception:
                curr_price = None

    # If we have neither current nor prev_close, fallback to simple neutral regime
    if curr_price is None:
        return 'NEUTRAL', {'reason': 'no_index_price'}, state


    # Append to state with special handling for start-of-day samples
    s = state.setdefault(index_key, {})
    s.setdefault('prices', [])

    seeded_today = s.get('seeded_date') == datetime.now().strftime('%Y-%m-%d')
    if not seeded_today:
        if prev_close is not None:
            s['prices'].append((float(prev_close), now_ts + "_seed_prev"))
        if today_open is not None:
            s['prices'].append((float(today_open), now_ts + "_seed_open"))
        s['seeded_date'] = datetime.now().strftime('%Y-%m-%d')

    s['prices'].append((float(curr_price), now_ts))
    s['prices'] = s['prices'][-10:]
    state[index_key] = s
    save_regime_state(state)

    samples = [p for p, ts in s['prices']]

    # Debug: show seeding & samples
    print("[REGIME DEBUG] prev_close:", prev_close, " today_open:", today_open, " curr_price:", curr_price)
    print("[REGIME DEBUG] samples_count:", len(samples), " samples:", samples)

    # Compute gap using first two seeded samples if available
    gap = 0.0
    if len(samples) >= 2:
        first = samples[0]
        second = samples[1]
        try:
            gap = (second - first) / first if first and first != 0 else 0.0
        except Exception:
            gap = 0.0

    # curr_vs_prev (last vs previous sample)
    curr_vs_prev = 0.0
    if len(samples) >= 2:
        prev = samples[-2]
        curr = samples[-1]
        try:
            curr_vs_prev = (curr - prev) / prev if prev and prev != 0 else 0.0
        except Exception:
            curr_vs_prev = 0.0

    # compute curr_vs_open and curr_vs_prev_close (hybrid momentum)
    curr_vs_open = 0.0
    curr_vs_prev_close = 0.0
    try:
        if today_open is not None:
            curr_vs_open = (curr_price - float(today_open)) / float(today_open) if today_open and today_open != 0 else 0.0
    except Exception:
        curr_vs_open = 0.0
    try:
        if prev_close is not None:
            curr_vs_prev_close = (curr_price - float(prev_close)) / float(prev_close) if prev_close and prev_close != 0 else 0.0
    except Exception:
        curr_vs_prev_close = 0.0

    # Debug: show momentum components
    print(f"[REGIME DEBUG] gap_raw: {gap:.6f}, curr_vs_prev: {curr_vs_prev:.6f}, curr_vs_open: {curr_vs_open:.6f}, curr_vs_prev_close: {curr_vs_prev_close:.6f}")

    # Build a price pivot for fallback breadth if needed (ensure it includes ALL symbols from ind_df)
    pivot = None
    try:
        if price_df is None and os.path.exists(OHLCV_CSV):
            price_df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
        if price_df is not None and ind_df is not None and 'Symbol' in ind_df.columns:
            syms = sorted([s.strip() for s in ind_df['Symbol'].astype(str).unique().tolist()])
            price_sub = price_df[price_df['Symbol'].isin(syms)].copy()
            if not price_sub.empty:
                pivot = price_sub.pivot_table(index='Date', columns='Symbol', values='Close', aggfunc='last').sort_index()
                pivot = pivot.reindex(columns=syms)
                pivot = pivot.ffill().bfill()
                last_row = pivot.iloc[-1]
                missing_today = last_row[last_row.isna()].index.tolist()
                print(f"[PIVOT DEBUG] pivot shape: {pivot.shape}, missing symbols today: {missing_today} (count {len(missing_today)})")
    except Exception as e:
        pivot = None
        print("[PIVOT DEBUG] pivot build error:", str(e))

    # --- Fallback seeding: if prev_close or today_open still missing, try to seed from pivot (best-effort) ---
    # IMPORTANT: DO NOT seed from pivot for index keys like KMI30 - pivot contains stock prices (~300),
    # NOT index values (~258,000). Seeding from pivot would corrupt the samples.
    PSX_INDICES = ['KMI30', 'KSE100', 'KSE30', 'ALLSHR', 'KMIALLSHR']
    is_index_key = index_key.upper() in PSX_INDICES or ticker.upper() in PSX_INDICES
    
    if not is_index_key:  # Only seed from pivot for regular stocks, NOT indices
        try:
            if (prev_close is None or today_open is None) and pivot is not None and ticker in pivot.columns:
                try:
                    if len(pivot.index) >= 2:
                        # pivot contains closes per symbol — use last two closes as prev_close/today_open fallback
                        prev_close_pivot = float(pivot[ticker].iloc[-2])
                        today_open_pivot = float(pivot[ticker].iloc[-1])
                        # only overwrite if missing
                        if prev_close is None:
                            prev_close = prev_close_pivot
                            print(f"[REGIME FALLBACK] seeded prev_close from pivot: {prev_close:.2f}")
                        if today_open is None:
                            today_open = today_open_pivot
                            print(f"[REGIME FALLBACK] seeded today_open from pivot(last close): {today_open:.2f}")
                except Exception as e:
                    print("[REGIME FALLBACK] pivot seeding inner error:", e)
        except Exception:
            pass
    else:
        # For indices, do NOT seed from pivot - it would corrupt samples with stock prices
        if prev_close is None or today_open is None:
            print(f"[REGIME INFO] Skipping pivot seeding for index {index_key} - will use live price only")

    # Breadth: choose whether to prefer indicator-based breadth or price pivot based on indicator coverage
    try:
        prefer_cols = [breadth_col] if breadth_col is not None else None
        # if indicator column(s) are sparse (many NaNs), prefer price pivot breadth
        if not indicator_sufficient(ind_df, prefer_cols, threshold_frac=0.25) and pivot is not None:
            bread, bread_method, bread_details = compute_breadth(ind_df, pivot=pivot, prefer_cols=None)
        else:
            bread, bread_method, bread_details = compute_breadth(ind_df, pivot=pivot, prefer_cols=prefer_cols)
    except Exception as e:
        bread = 0.0
        bread_method = 'error'
        bread_details = {'error': str(e)}

    try:
        print(f"[REGIME BREAD] method={bread_method} -> bread={bread:.3%} | details={bread_details}")
    except Exception:
        print(f"[REGIME BREAD] method={bread_method} -> bread={bread} | details={bread_details}")

    # Market sigma (same as before)
    try:
        market_sigma = float(ind_df['Sigma_21d'].mean()) if (ind_df is not None and 'Sigma_21d' in ind_df.columns) else 0.0
    except Exception:
        market_sigma = 0.0

    # ----------------------
    # Continuous scoring block
    # ----------------------
    # Configurable caps: adjust these for sensitivity. Recommended starting points for DJIA:
    GAP_CAP = 0.003       # 1% gap maps to 1.0 (you can lower to 0.005 if you want more sensitivity)
    CURR_CAP = 0.007      # 1% intraday move maps to 1.0
    # Breadth scaled so 0.5 -> 0, 1.0 -> 1.0 via scale_breadth()

    # compute continuous sub-scores in [0,1]
    gap_score_cont = scale_positive(gap, GAP_CAP)               # gap magnitude mapped to [0,1]
    # use the maximum of the three momentum signals (you can average instead if you prefer)
    curr_scores = [
        scale_positive(curr_vs_prev, CURR_CAP),
        scale_positive(curr_vs_open, CURR_CAP),
        scale_positive(curr_vs_prev_close, CURR_CAP)
    ]
    curr_score_cont = max(curr_scores)
    bread_score_cont = scale_breadth(bread)   # maps median-based fraction -> [0,1]

    # Debug continuous values
    print(f"[REGIME CONT] gap_cont={gap_score_cont:.3f}, curr_cont={curr_score_cont:.3f}, bread_cont={bread_score_cont:.3f}")

    # Combine continuous scores using your original weights (keeps relative importance)
    w_gap = 0.35
    w_curr = 0.45
    w_bread = 0.25
    score_cont = w_gap * gap_score_cont + w_curr * curr_score_cont + w_bread * bread_score_cont

    # volatility downweight
    if market_sigma >= sigma_thresh:
        score_cont *= 0.85

    # Breadth override: if breadth very strong and any directional support (small positive) -> BULL
    BREADTH_OVERRIDE_THRESH = 0.60
    if bread >= BREADTH_OVERRIDE_THRESH and (gap > 0 or curr_vs_prev > 0 or curr_vs_open > 0 or curr_vs_prev_close > 0):
        regime = 'BULL'
    else:
        # map continuous score to regime using thresholds (these are on 0..1 scale)
        if score_cont >= 0.55:
            regime = 'BULL'
        elif score_cont < 0.35:
            regime = 'BEAR'
        else:
            regime = 'NEUTRAL'

    # Final diagnostics include continuous sub-scores
    diagnostics = {
        'gap': round(gap, 6),
        'gap_cont': round(gap_score_cont, 4),
        'curr_vs_prev': round(curr_vs_prev, 6),
        'curr_vs_open': round(curr_vs_open, 6),
        'curr_vs_prev_close': round(curr_vs_prev_close, 6),
        'curr_cont': round(curr_score_cont, 4),
        'breadth': round(bread, 4),
        'bread_cont': round(bread_score_cont, 4),
        'score': round(score_cont, 4),
        'market_sigma': round(market_sigma, 6),
        'samples_count': len(samples),
        'bread_method': bread_method
    }
    print(f"[REGIME FINAL] score={score_cont:.4f} -> regime={regime}")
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
PEAK_FILE = str(SCRIPT_DIR / "equity_peak.txt")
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

def check_drawdown_mode(current_equity):
    peak = read_equity_peak() or current_equity
    draw = (peak - current_equity) / peak if peak > 0 else 0.0
    return draw >= DRAW_THRESHOLD
# ----------------- MVO daily-run helper (paste BEFORE the hourly loop) -----------------
import subprocess, os, pandas as pd, traceback
from pathlib import Path

_SCRIPT_DIR = Path(__file__).parent
MVO_SCRIPT = str(_SCRIPT_DIR / "mvo_allocator.py")
MVO_OUTPUT = str(_SCRIPT_DIR / "mvo_weights.csv")
MVO_LAST_RUN = str(_SCRIPT_DIR / "mvo_last_run.txt")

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
            # Run MVO script with correct working directory
            subprocess.run([sys.executable, MVO_SCRIPT], check=True, cwd=str(_SCRIPT_DIR))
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
# load + seed index values from pypsx if needed
state = load_regime_state()

# ===== AUTO-UPDATE kmi30_history.csv =====
def update_kmi30_history_csv():
    """Append new KMI30 data to history CSV if stale."""
    csv_path = SCRIPT_DIR / "kmi30_history.csv"
    try:
        # Load existing CSV
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=['Date'])
            last_date = df['Date'].max()
        else:
            df = pd.DataFrame(columns=['Date', 'Open', 'High', 'Low', 'Close'])
            last_date = None
        
        # Check if stale (more than 1 day old)
        today = date.today()
        if last_date and (today - last_date.date()).days <= 1:
            return  # Already up to date
        
        # Fetch recent KMI30 data via pypsx
        start_date = last_date.date() + timedelta(days=1) if last_date else today - timedelta(days=30)
        
        if start_date <= today:
            ticker = pypsx.PSXTicker('KMI30')
            new_data = ticker.get_historical(
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=today.strftime("%Y-%m-%d"),
                show_progress=False
            )
            
            if not new_data.empty:
                # Standardize columns
                new_data = new_data.rename(columns={'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close'})
                new_data['Date'] = pd.to_datetime(new_data.index).date
                
                # Append only new dates
                if last_date is not None:
                    new_data = new_data[pd.to_datetime(new_data['Date']) > last_date]
                
                if not new_data.empty:
                    df = pd.concat([df, new_data[['Date', 'Open', 'High', 'Low', 'Close']]], ignore_index=True)
                    df.to_csv(csv_path, index=False)
                    print(f"✅ Updated kmi30_history.csv with {len(new_data)} new row(s)")
    except Exception as e:
        print(f"⚠️ Could not update kmi30_history.csv: {e}")

# Run KMI30 history update before seeding
update_kmi30_history_csv()

state = ensure_index_seeded(state, "KMI30")
save_regime_state(state)

# Print current regime state
try:
    kmi30_state = state.get('KMI30', {})
    print(f"📊 KMI30 Index State: prev_close={kmi30_state.get('prev_close', 'N/A')} | "
          f"today_open={kmi30_state.get('today_open', 'N/A')} | "
          f"smoothed_regime={kmi30_state.get('smoothed_regime', 'N/A')}")
except Exception as e:
    print(f"⚠️ Could not print regime state: {e}")


# === OPTIONAL: Weekly ML Update on Monday Morning ===
try:
    if datetime.now().weekday() == 0:  # Monday
        import ml_weight_optimizer_Psx2_0 as ml_opt
        print("🧠 Monday Morning Detected: Running ML Weight Optimization...")
        
        # Load current weights to pass in
        current_ml = {}
        if os.path.exists(WEIGHTS_FILE_ML):
            with open(WEIGHTS_FILE_ML, 'r') as f: current_ml = json.load(f)
        
        current_buyup = {}
        if os.path.exists(WEIGHTS_FILE_BUYUP):
            with open(WEIGHTS_FILE_BUYUP, 'r') as f: current_buyup = json.load(f)

        # Optimizers update the JSON files in place
        ml_opt.optimize_strategy_weights(current_ml, current_buyup)
        
        # Reload into memory
        if os.path.exists(WEIGHTS_FILE_ML):
            with open(WEIGHTS_FILE_ML, 'r') as f: weights_ml = json.load(f)
        if os.path.exists(WEIGHTS_FILE_BUYUP):
            with open(WEIGHTS_FILE_BUYUP, 'r') as f: weights_buyup = json.load(f)
            
except Exception as e:
    print(f"⚠️ ML Optimization Failed: {e}")

## section 4.2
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
            
            # ==================== LIVE PRICE REFRESH ====================
            # Fetch LIVE prices from PSXTerminalService for:
            # 1. Held positions (for accurate sell decisions)
            # 2. KMI30 symbols (for buy candidates)
            if hasattr(api, 'psx_terminal') and api.psx_terminal:
                # Get held position symbols
                position_symbols = list(api.positions.keys()) if api.positions else []
                
                # Get KMI30 symbols from CSV
                kmi30_symbols = []
                try:
                    kmi30_csv_path = r'C:\Users\DELL\Desktop\pyPsx bot\Testing2.0\KMI30_symbols.csv'
                    if os.path.exists(kmi30_csv_path):
                        kmi30_df = pd.read_csv(kmi30_csv_path)
                        if 'Symbol' in kmi30_df.columns:
                            kmi30_symbols = kmi30_df['Symbol'].dropna().unique().tolist()
                except Exception as e:
                    print(f"   ⚠️ Could not load KMI30 symbols: {e}")
                
                # Combine and deduplicate
                symbols_to_fetch = list(set(position_symbols + kmi30_symbols))
                print(f"   📡 Fetching LIVE prices for {len(symbols_to_fetch)} symbols (positions: {len(position_symbols)}, KMI30: {len(kmi30_symbols)})...")
                
                live_price_count = 0
                failed_symbols = []
                
                for sym in symbols_to_fetch:
                    try:
                        price_data = api.psx_terminal.get_price(sym)
                        if price_data and price_data.get('price'):
                            live_price = float(price_data['price'])
                            api.price_cache[sym] = live_price
                            if hasattr(api, 'current_prices'):
                                api.current_prices[sym] = live_price
                            live_price_count += 1
                    except Exception as e:
                        failed_symbols.append(sym)
                
                print(f"   ✅ Updated {live_price_count}/{len(symbols_to_fetch)} symbols with LIVE prices")
                if failed_symbols:
                    print(f"   ⚠️ Failed to fetch {len(failed_symbols)} symbols: {failed_symbols[:5]}{'...' if len(failed_symbols) > 5 else ''}")
            else:
                print(f"   ⚠️ PSXTerminalService not available - prices may be stale!")
        else:
            print(f"⚠️ Indicator file {IND_CSV} not found! Using empty DataFrame")
            ind_df = pd.DataFrame(columns=['Symbol', 'Price', 'Total_Score'])


        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date']) if os.path.exists(PORTFOLIO) else pd.DataFrame(
            columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty']
        )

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
                    smoothed_regime, state = apply_regime_smoothing(state, PRIMARY_INDEX, immediate_regime,
                                                                    persistence=PERSISTENCE_READINGS)
                except TypeError:
                    smoothed_regime, state = apply_regime_smoothing(state, PRIMARY_INDEX, immediate_regime)
                regime = smoothed_regime if smoothed_regime else immediate_regime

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
                        price = float(api.get_latest_trade(sym)._raw['p'])
                        gain_pct = (price - bp) / bp * 100

                        if gain_pct < 0.1: # Breakeven or losing
                            print(f"💣 Trimming weak position: {sym} ({gain_pct:.2f}%)")
                            # Get accurate available qty from API first
                            try:
                                position = api.get_position(sym)
                                available_qty = float(position.qty_available)
                            except:
                                available_qty = qty  # fallback if position not fetched

                            # Ensure qty doesn't exceed available by mistake
                            safe_qty = min(qty, available_qty)
                            safe_qty = Decimal(str(safe_qty)).quantize(Decimal('0.000000001'), rounding=ROUND_DOWN)

                            try:
                                api.submit_order(
                                    symbol=sym,
                                    side='sell',
                                    type='market',
                                    qty=float(safe_qty),
                                    time_in_force='day'
                                )

                                # Safely read buy price
                                try:
                                    bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                                except Exception:
                                    bp = 0.0

                                SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.0025)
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
            # ---------------- Regime check & drawdown-aware gating ----------------
            # --- NEW: Using simplified KMI30-based regime detection with EMA/RSI ---
            try:
                # Use new simplified regime detection (KMI30 index based)
                immediate_regime, regime_info, regime_state = get_market_regime(ind_df)

                # apply smoothing/persistence
                smoothed_regime, regime_state = apply_regime_smoothing(
                    regime_state, "KMI30", immediate_regime, persistence=PERSISTENCE_READINGS
                )

                # final regime (prefer the smoothed value)
                regime = smoothed_regime if smoothed_regime else immediate_regime

                # persist and expose for the rest of the loop
                save_regime_state(regime_state)
                globals()['REGIME_INFO'] = regime_info
                globals()['REGIME_STATE'] = regime_state
                globals()['REGIME'] = regime

                # === SELECT WEIGHTS BASED ON REGIME ===
                active_weights, active_score_col = get_active_weights_for_regime(regime)
                
                # Use regime thresholds from our REGIME_THRESHOLDS dict
                regime_config = REGIME_THRESHOLDS.get(regime, REGIME_THRESHOLDS.get('NEUTRAL'))
                regime_floor = regime_config.get('floor', 65.0)
                regime_quantile = regime_config.get('quantile', 0.85)
                regime_score_col = regime_config.get('score_col', active_score_col)

                # Print regime info
                print(f"🔔 Market Regime → {regime} | Score={regime_info.get('score', 0)} | "
                      f"Floor={regime_floor} | Quantile={regime_quantile:.0%} | Weights={'BUYUP' if 'BUYUP' in active_score_col else 'ML'}")

            except Exception as e:
                print(f"⚠️ Regime check failed: {e}")
                regime = 'NEUTRAL'
                regime_info = {}
                regime_state = {}
                active_weights = weights_ml
                active_score_col = TOTAL_SCORE_ML_COL
                regime_floor = 70.0
                regime_quantile = 0.85
                regime_score_col = TOTAL_SCORE_ML_COL
                # ensure globals cleared to avoid stale reuse
                globals().pop('REGIME_INFO', None)
                globals().pop('REGIME_STATE', None)
                globals().pop('REGIME', None)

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
            # Using exact thresholds from alpaca.py
            is_bearish = regime == 'BEAR'
            is_bullish = regime in ('BULL', 'STRONG_BULL', 'WEAK_BULL')
            
            # NEW LOGIC: BULL regime can OVERRIDE the PAUSE tier
            # Rationale: If market is bullish (>1% day-change), good stocks can help recover from drawdown
            if tier == 'PAUSE' and is_bullish:
                print(f"🔔 BULL regime overrides PAUSE tier: Market is bullish ({regime}) - allowing strict filtered buying.")
                # Treat as DEFENSIVE instead of PAUSE when market is bullish
                tier = 'DEFENSIVE'
                tier_mult = {'risk_pct_mult': 0.50, 'max_per_trade_mult': 0.50,
                             'min_buy_amount_mult': 1.5, 'cash_buffer': 0.15}
            
            if is_bearish or tier in ('DEFENSIVE', 'PAUSE'):
                print(
                    f"⚠️ Defensive gating active: Regime={regime} | Tier={tier} -> tightening thresholds and disabling strategy boost.")
                strategy_boost = False

                # PAUSE = complete block (only if BEAR or NEUTRAL), DEFENSIVE = very strict, BEAR = stricter than neutral but not full block
                if tier == 'PAUSE':
                    # completely block buys in PAUSE tier (only reached if NOT bullish)
                    candidates = candidates.iloc[0:0]
                    print("🛑 PAUSE tier: All buying blocked due to >20% drawdown (market is not bullish)")
                else:
                    # Set floor according to situation
                    # When BULL overrides PAUSE -> DEFENSIVE, use the BULL floor (0.58) not the strict DEFENSIVE floor (0.75)
                    if tier == 'DEFENSIVE' and is_bullish:
                        floor = 0.58  # BULL floor - be more permissive since market is bullish
                        print(f"   📊 DEFENSIVE (BULL override): Using floor={floor}")
                    elif tier == 'DEFENSIVE':
                        floor = 0.75  # Normal DEFENSIVE tier (not from BULL override)
                        print(f"   📊 DEFENSIVE tier active: Using floor={floor}")
                    elif is_bearish:
                        # BEAR REGIME: Use ML weights with 0.69 floor
                        # User observation: stocks with Total_Score_ML >= 0.69 are profitable even in bear markets
                        floor = 0.69
                        print(f"🐻 Bear Market Active: Using ML scores with floor={floor}. High-quality stocks can still be bought.")
                    else:
                        # fallback safety
                        floor = 0.70

                    # In BEAR regime, ALWAYS filter on ML score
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
                # Not defensive/paused — use regime-specific thresholds from REGIME_THRESHOLDS
                # Handle STRONG_BULL, WEAK_BULL, NEUTRAL (all use their specific floors)
                if regime == 'STRONG_BULL' and tier == 'NORMAL':
                    quantile_level = 0.60 if strategy_boost else 0.70  # Most aggressive
                    floor = 0.55  # From alpaca.py (55.0 -> 0.55)
                elif regime == 'WEAK_BULL' and tier == 'NORMAL':
                    quantile_level = 0.75 if strategy_boost else 0.80
                    floor = 0.60  # From alpaca.py (60.0 -> 0.60)
                elif regime in ('BULL',) and tier == 'NORMAL':
                    # Legacy BULL: lower quantile to allow more buy candidates
                    quantile_level = 0.60 if strategy_boost else 0.70
                    floor = 0.58  # From alpaca.py (58.0 -> 0.58)
                elif regime == 'NEUTRAL' and tier == 'NORMAL':
                    quantile_level = 0.75 if strategy_boost else 0.85
                    floor = 0.70  # From alpaca.py (70.0 -> 0.70)
                else:
                    quantile_level = regime_quantile if 'regime_quantile' in dir() else 0.85
                    floor = regime_floor if 'regime_floor' in dir() else 0.65

            # ---------------- end gating ----------------
            # If still non-empty, choose score column and compute dynamic threshold and filter
            if not candidates.empty:
                # --- Use score column based on regime (determined earlier) ---
                try:
                    # Check for any bullish regime (STRONG_BULL, WEAK_BULL, or legacy BULL)
                    is_bullish = regime in ('STRONG_BULL', 'WEAK_BULL', 'BULL')
                    # FIXED: Use BUYUP weights for BULL regime even when in DEFENSIVE tier
                    # (DEFENSIVE tier from PAUSE override should still use bullish weights)
                    if is_bullish and TOTAL_SCORE_BUYUP_COL in candidates.columns:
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

                # If tier is DEFENSIVE or PAUSE we already filtered above, but safety:
                if tier == 'PAUSE':
                    candidates = candidates.iloc[0:0]

                # Compute dynamic threshold using quantile but never below the absolute floor
                quantile_level = locals().get('quantile_level', 0.85)
                dynamic_quantile_value = candidates[score_col].quantile(quantile_level) if len(candidates) > 0 else 0.0
                dynamic_thresh = max(floor, float(dynamic_quantile_value))

                # Informative prints
                print(
                    f"🔎 Dynamic threshold (quantile {quantile_level:.0%}) on {score_col}: {dynamic_thresh:.1f} (floor {floor})")

                # Debug logging for rejected high-score candidates
                if not candidates.empty and score_col in candidates.columns:
                    rejected = candidates[candidates[score_col] < dynamic_thresh]
                    for _, r_row in rejected.iterrows():
                        s_val = r_row[score_col]
                        if s_val > 0.6: # Interest threshold
                             print(f"[DEBUG] {r_row['Symbol']} Rejected: Score {s_val:.2f} < Dynamic Threshold {dynamic_thresh:.2f} (Floor {floor})")

                # Filter by dynamic threshold on chosen score column
                candidates = candidates[candidates[score_col] >= dynamic_thresh].copy()
                
                # === APPLY CORRELATION BOOSTS ===
                if not candidates.empty and not port_df.empty:
                    candidates = apply_correlation_boosts_with_logging(candidates, port_df, regime, ind_df)

            else:
                # candidates already empty due to defensive gating
                print("🔎 No candidates after defensive gating (candidates empty).")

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

            # --- EWMC CORRELATION BOOSTING (Momentum-Hedge) ---
            try:
                candidates = apply_ewmc_boosts(candidates, port_df, price_csv=OHLCV_CSV)
            except Exception as e:
                print(f"⚠️ EWMC Boost error: {e}")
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
                        tdf = download_psx_data(symbol=s, period='1y', interval='1d')
                        t_idx = INDEX_CONFIG.get(PRIMARY_INDEX, {}).get('ticker', PRIMARY_INDEX)
                        # download_psx_data handles period conversion
                        idxdf = download_psx_data(symbol=t_idx, period='1y', interval='1d')
                        
                        if tdf.empty or idxdf.empty:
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
            try:
                price = float(api.get_latest_trade(sym)._raw['p'])
                # Update current_prices for dashboard display
                api.current_prices[sym] = price
            except Exception as e:
                print(f"⚠️ Could not fetch price for {sym}: {e}")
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
                    api.submit_order(symbol=sym, side='sell', type='market', qty=float(sell_qty), time_in_force='day')

                    try:
                        bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                    except Exception:
                        bp = 0.0

                    SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.0025)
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

                except Exception as e:
                    print(f"❌ Partial TP failed for {sym}: {e}")

                # after partial TP move on
                continue

            # --- 2) Trailing stop: sell remaining if price <= trailing_stop
            try:
                if remaining > 0 and price <= trailing_stop:
                    sell_qty = remaining
                    api.submit_order(symbol=sym, side='sell', type='market', qty=float(sell_qty), time_in_force='day')

                    try:
                        bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                    except Exception:
                        bp = 0.0

                    SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.0025)
                    per_share = (price * (1 - SLIPPAGE_BPS)) - bp
                    total_pnl = per_share * float(sell_qty)

                    log_trade("SELL", sym, price, sell_qty, "TrailingStop", total_pnl)
                    print(
                        f"💥 Trailing stop fired for {sym}, sold remaining {sell_qty} @ {price:.2f} | PnL=${total_pnl:.2f}")

                    port_df = port_df[port_df['Symbol'] != sym]
                    port_df.to_csv(PORTFOLIO, index=False)
                    continue
            except Exception as e:
                print(f"❌ Trailing stop sell failed for {sym}: {e}")

            # --- 3) Fallback / original hybrid logic (early exit, hybrid target, SMA break, stop loss)
            decision, reason, spread = 'HOLD', '', 0.0
            try:
                if dh < dynamic_days:
                    if gain_pct >= EARLY_EXIT_PCT:
                        decision, reason, spread = 'SELL', "Early +5%", round(price - bp, 2)
                    elif gain_pct <= -EARLY_EXIT_PCT:
                        decision, reason, spread = 'SELL', "Early -5%", round(price - bp, 2)
                else:
                    hybrid_target = max(0.35, bp * 0.025)
                    if price >= (bp + hybrid_target):
                        decision, reason, spread = 'SELL', f"Hybrid Target Hit (+{round(hybrid_target, 2)})", round(
                            price - bp, 2)
                    elif gain_pct <= -STOP_LOSS:
                        decision, reason, spread = 'SELL', "Stop -4%", round(price - bp, 2)
                    elif row.get('C_SMA3_gt_SMA20', 1) == 0:
                        decision, reason, spread = 'SELL', "SMA3<20", round(price - bp, 2)

                if decision == 'SELL':
                    try:
                        alpaca_position = api.get_position(sym)
                        alpaca_qty = float(alpaca_position.qty)
                        safe_qty = min(remaining, alpaca_qty)
                        qty = float(Decimal(str(safe_qty)).quantize(Decimal('0.000000001'), rounding=ROUND_DOWN))

                        api.submit_order(symbol=sym, side='sell', type='market', qty=qty, time_in_force='day')

                        try:
                            bp = float(entry.get('Buy_Price', entry.get('BP', 0.0)))
                        except Exception:
                            bp = 0.0

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.0025)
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
        
        # Update dashboard with latest prices after sell loop
        api.save_state()
        api.update_dashboard(dashboard_handle)

        ## === MICRO POSITION TRIMMER + BANKING ===
        try:
            positions = api.list_positions()
            # Sync latest portfolio (create if missing)
            if os.path.exists(PORTFOLIO):
                port_df = pd.read_csv(PORTFOLIO)
            else:
                port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty', 'Trailing_Stop', 'Take_Target1', 'Take_Ratio1', 'Remaining_Qty'])
                port_df.to_csv(PORTFOLIO, index=False)
                print(f"📝 Created empty portfolio file: {PORTFOLIO}")

            for pos in positions:
                qty = float(pos.qty)
                value = float(pos.market_value)
                sym = pos.symbol

                if value <= 0.01 or qty <= 0.005:
                    qty = float(Decimal(str(min(pos.qty, pos.qty_available)))
                                .quantize(Decimal('0.000000001'), rounding=ROUND_DOWN))

                    try:
                        print(f"💣 Trimming micro position: {sym} (${value:.4f})")
                        api.submit_order(
                            symbol=sym,
                            side='sell',
                            type='market',
                            qty=qty,
                            time_in_force='day'
                        )

                        # Safely get buy price
                        try:
                            bp = float(port_df[port_df['Symbol'] == sym]['Buy_Price'].values[0]) if sym in port_df[
                                'Symbol'].values else 0.0
                        except Exception:
                            bp = 0.0

                        price = float(pos.current_price)

                        SLIPPAGE_BPS = globals().get('SLIPPAGE_BPS', 0.0025)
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
                positions = api.list_positions()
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
                        try:
                            live_price = float(api.get_latest_trade(sym)._raw['p'])
                        except:
                            live_price = 0.0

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
                        live_price = float(positions_map[sym].current_price) if sym in positions_map else (
                            float(api.get_latest_trade(sym)._raw['p']) if positions_map or True else 0.0)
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
                    try:
                        api.submit_order(symbol=sym, side='sell', type='market', qty=float(qty), time_in_force='day')
                    except Exception as e:
                        print(f"❌ Failed to submit bank sell for {sym}: {e}")
                        continue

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
                    
                    # Record trade and save state
                    api.trades.append({
                        'timestamp': now_str,
                        'symbol': sym,
                        'side': 'SELL',
                        'quantity': qty,
                        'price': live_price,
                        'pnl_realized': realized
                    })
                    api.save_state()
                    api.update_dashboard(dashboard_handle)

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
                            all_positions = {p.symbol: p for p in api.list_positions()}

                            if sym not in all_positions:
                                print(f"⚠️ {sym} not found in current positions, skipping banking.")
                                continue

                            price = float(api.get_latest_trade(sym)._raw['p'])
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

                            # Sell the position
                            api.submit_order(
                                symbol=sym,
                                side='sell',
                                type='market',
                                qty=qty,
                                time_in_force='day'
                            )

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
                                float(p.market_value) for p in api.list_positions()
                            ))
                            with open("banking_status.txt", "w") as f:
                                f.write(f"{now.strftime('%Y-%m-%d')},True,{bot_equity:.2f}")

                        except Exception as e:
                            print(f"⚠️ Could not bank {sym}: {e}")

                except Exception as e:
                    print(f"❗ Weekly realized banking failed: {e}")

                ## === SECTION 4.6: BUY LOOP ===
        if not top_buy_candidates.empty:
            dynamic_cap = min(MAX_PER_TRADE, avail * 0.15)
            per_stock_limit = min(MAX_PER_TRADE, avail * 0.20)
            MIN_BUY_AMOUNT = 25

            # Risk / sizing / Kelly / vol-scaling params (tune in backtest)
            BASE_KELLY_ALPHA = 0.25  # normal fractional Kelly multiplier
            DEFENSIVE_KELLY_ALPHA = 0.10  # reduced when drawdown guard fires
            RISK_PER_TRADE_PCT = 0.005  # risk per trade as fraction of equity (0.5%)
            STOP_ATR_MULT = STOP_ATR_MULT   # stop = STOP_ATR_MULT * ATR_14 / price
            TARGET_WEEKLY_VOL = 0.06  # target weekly vol (6% example)
            SLIPPAGE_BPS = 0.0025  # 0.1% slippage assumption for cost checks
            DRAW_THRESHOLD = 0.12  # 12% drawdown to enter defensive mode
            PEAK_FILE = str(SCRIPT_DIR / "equity_peak.txt")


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
                            try:
                                p = float(api.get_latest_trade(s)._raw['p'])
                            except:
                                p = 0.0
                        current_market_value += q * p
            except Exception as e:
                print(f"⚠️ Could not compute current_market_value: {e}")

            equity = banked + current_market_value + avail

            # drawdown guard: update peak and set defensive flag
            # --- INSERT: robust tiered drawdown handling (replaces old block) ---
            try:
                # get equity and peak in a safe, consistent way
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
                    # Set MIN_BUY_AMOUNT to default (do not block with 1M, let MAX_PER_TRADE=0 handle blocking)
                    MIN_BUY_AMOUNT = int(globals().get('DEFAULT_MIN_BUY_AMOUNT', 50000))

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

                    # fetch current price (PyTrader preferred, fallback to indicators DataFrame)
                    try:
                        price = None
                        try:
                            price = float(api.get_latest_trade(sym)._raw['p'])
                        except Exception:
                            pass
                        
                        # Fallback: try various price columns from ind_df
                        if price is None or price <= 0:
                            price_cols = ['Price', 'CLOSE', 'Close', 'Current', 'Last_Price', 'LTP']
                            for col in price_cols:
                                if col in ind_df.columns:
                                    try:
                                        val = ind_df.loc[ind_df['Symbol'] == sym, col].iloc[0]
                                        if val and float(val) > 0:
                                            price = float(val)
                                            break
                                    except Exception:
                                        continue
                        
                        # Final fallback: try row's own Price if present
                        if (price is None or price <= 0) and 'Price' in row.index:
                            try:
                                price = float(row['Price'])
                            except Exception:
                                pass
                        
                        # Validate price
                        if price is None or price <= 0:
                            print(f"⚠️ Skipping {sym}: invalid price ({price})")
                            continue
                            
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
                    # compute per-stock share caps by dollar/value
                    max_shares_by_value = int(
                        math.floor(min(local_MAX_PER_TRADE, avail * 0.5) / price)) if price > 0 else 0
                    per_stock_shares_cap = max_shares_by_value
                    if per_stock_shares_cap < planned_shares:
                        planned_shares = per_stock_shares_cap

                    # ensure MIN_BUY_AMOUNT is respected
                    local_MIN_BUY = int(
                        local_MIN_BUY_AMOUNT) if 'local_MIN_BUY_AMOUNT' in globals() or 'local_MIN_BUY_AMOUNT' in locals() else int(
                        globals().get('MIN_BUY_AMOUNT', 25))
                    planned_order_value = planned_shares * price
                    # Only enforce MIN_BUY_AMOUNT if we are allowed to trade (MAX_PER_TRADE > 0)
                    if planned_order_value < local_MIN_BUY and local_MAX_PER_TRADE > 0:
                        # Calculate minimum shares needed to meet MIN_BUY_AMOUNT
                        min_shares_needed = int(math.ceil(local_MIN_BUY / price)) if price > 0 else 0
                        min_order_value = min_shares_needed * price
                        
                        # FIXED: Allocate minimum shares if we have enough cash, regardless of per_stock_shares_cap
                        # This ensures stocks meeting criteria get bought with at least MIN_BUY_AMOUNT
                        if min_shares_needed > 0 and min_order_value <= avail:
                            planned_shares = min_shares_needed
                            planned_order_value = min_order_value
                            print(f"  ℹ️ {sym}: Allocating minimum {min_shares_needed} shares (${min_order_value:.2f}) to meet MIN_BUY_AMOUNT")
                        else:
                            # Only skip if we truly can't afford the minimum
                            print(
                                f"  → Skipping {sym}: cannot afford MIN_BUY_AMOUNT (${local_MIN_BUY}) - need ${min_order_value:.2f}, have ${avail:.2f}")
                            # write skip reason to DF for traceability
                            top_buy_candidates.loc[
                                top_buy_candidates['Symbol'] == sym, 'Size_Skip_Reason'] = 'Cannot afford MIN_BUY'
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

                    # If not DRY_RUN, place market/limit order - keep execution details minimal here
                    try:
                        # Example: place fractional market order via Alpaca; adjust to your execution utility if different
                        # You may prefer limit orders or limit-within-X% to avoid slippage.
                        qty_to_buy = planned_shares
                        if qty_to_buy > 0:
                            print(f"   Placing BUY order for {sym} qty {qty_to_buy}")
                            # adapt to your existing order function: api.submit_order(...) or your wrapper
                            order = api.submit_order(symbol=sym, qty=qty_to_buy, side='buy', type='market',
                                                     time_in_force='day')
                            # log order id into DF
                            top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Order_ID'] = getattr(order,
                                                                                                              'id',
                                                                                                              str(order))
                            # update avail (conservative): subtract planned order value
                            try:
                                avail -= planned_shares * price
                            except Exception:
                                pass
                    except Exception as e:
                        print(f"⚠️ Failed to place order for {sym}: {e}")
                        top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Order_Error'] = str(e)
                        continue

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

                    base_risk_pct = globals().get('RISK_PER_TRADE_PCT', 0.005)  # default 0.5% if not set
                    risk_pct_effective = base_risk_pct * tier_mult.get('risk_pct_mult', 1.0)
                    dollar_risk = max(0.0, equity_local * risk_pct_effective)

                    # ---------- Compute stop_amount and planned shares given risk ----------
                    stop_amount = price - initial_stop
                    if stop_amount <= 0:
                        # fallback to a 1% stop if initial stop invalid
                        stop_amount = max(price * 0.01, 0.01)

                    planned_shares = int(
                        math.floor(dollar_risk / stop_amount)) if stop_amount > 0 and dollar_risk > 0 else 0

                    # ---------- Enforce order value caps (MIN & MAX) ----------
                    local_MAX_PER_TRADE = int(
                        globals().get('MAX_PER_TRADE', DEFAULT_MAX_PER_TRADE) * tier_mult.get('max_per_trade_mult',
                                                                                              1.0))
                    local_MIN_BUY_AMOUNT = max(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT),
                                               int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT) *
                                                   tier_mult.get('min_buy_amount_mult', 1.0)))

                    # cap by per-stock limit and available cash
                    value_cap = min(local_MAX_PER_TRADE, avail * 0.5)  # dollar cap intended for this stock
                    max_shares_by_value = int(math.floor(value_cap / price)) if price > 0 else 0

                    # If the cap is zero because value_cap < price but the bot actually has cash to buy 1 share,
                    # allow a conservative 1-share override so affordable names are not always skipped.
                    # NOTE: this overrides the dollar cap for one share only (tradeoff: may exceed local_MAX_PER_TRADE).
                    if max_shares_by_value == 0 and price > 0 and avail >= price:
                        # debug / visibility
                        print(
                            f"  [CAP OVERRIDE] {sym}: value_cap=${value_cap:.2f} < price=${price:.2f} but avail=${avail:.2f} -> allow 1 share override")
                        max_shares_by_value = 1

                    # apply cap to planned_shares (preserve earlier behavior)
                    if max_shares_by_value < planned_shares:
                        planned_shares = max_shares_by_value

                    # ensure planned order meets MIN_BUY_AMOUNT by increasing shares if possible
                    planned_order_value = planned_shares * price
                    if planned_order_value < local_MIN_BUY_AMOUNT:
                        # Calculate minimum shares needed to meet MIN_BUY_AMOUNT
                        min_shares_needed = int(math.ceil(local_MIN_BUY_AMOUNT / price)) if price > 0 else 0
                        min_order_value = min_shares_needed * price
                        
                        # FIXED: Allocate minimum shares if cash allows, regardless of caps
                        if min_shares_needed > 0 and min_order_value <= avail:
                            planned_shares = min_shares_needed
                            planned_order_value = min_order_value
                            print(f"  ℹ️ {sym}: Allocating {min_shares_needed} shares (${min_order_value:.2f}) for MIN_BUY_AMOUNT")
                        else:
                            # Only skip if we truly can't afford the minimum
                            print(
                                f"  → Skipping {sym}: cannot afford MIN_BUY_AMOUNT - need ${min_order_value:.2f}, have ${avail:.2f}")
                            continue

                    if planned_shares <= 0:
                        print(
                            f"  → Skipping {sym}: planned_shares {planned_shares} <= 0 (dollar_risk ${dollar_risk:.4f}, stop {stop_amount:.4f}).")
                        continue

                    # ---------- Save sizing & stop info back into the DF for logging / order placement ----------
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Initial_Stop'] = initial_stop
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Trailing_Level'] = trailing_level
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Planned_Shares'] = planned_shares
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Planned_OrderValue'] = round(
                        planned_shares * price, 2)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Dollar_Risk'] = round(dollar_risk, 4)
                    top_buy_candidates.loc[top_buy_candidates['Symbol'] == sym, 'Stop_Amount'] = round(stop_amount, 4)

                    print(
                        f"   -> Price {price:.2f} | ATR {atr:.4f} | InitStop {initial_stop:.2f} | Trail {trailing_level:.2f} | Shares {planned_shares} | Order ${planned_shares * price:.2f} | Risk ${dollar_risk:.4f}")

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
                    alloc_score = float(row['Alloc'])

                    # Kelly dollar cap (only if positive); otherwise use score alloc
                    alloc_kelly = kelly_f * equity if kelly_f > 0 else alloc_score
                    alloc = min(alloc_score, alloc_kelly)

                    # volatility-scaling: scale allocation so that expected vol ~ target
                    realized_week_vol = sigma_week if sigma_week > 0 else 0.0001
                    vol_scale = TARGET_WEEKLY_VOL / realized_week_vol
                    vol_scale = max(0.5, min(vol_scale, 2.0))
                    alloc *= vol_scale

                    # ---------- SAFE MVO-CAP (use renormalized subset weights / skip tiny caps) ----------
                    MAX_PORTFOLIO_EXPOSURE = globals().get('MAX_PORTFOLIO_EXPOSURE', 0.60)

                    # Prefer renormalized subset map if available; fall back sensibly
                    mvo_w = None
                    if 'mvo_subset_map' in locals() and isinstance(mvo_subset_map, dict):
                        mvo_w = mvo_subset_map.get(sym, None)

                    if mvo_w is None:
                        # try global map (mvo_map) if present
                        if isinstance(mvo_map, dict):
                            mvo_w = mvo_map.get(sym, 0.0)
                        else:
                            mvo_w = 0.0

                    # Ensure we have a positive fallback (uniform) if all else failed
                    if mvo_w <= 0:
                        # uniform fallback across current candidates avoids micro-caps
                        try:
                            mvo_w = 1.0 / max(1, len(top_buy_candidates))
                        except Exception:
                            mvo_w = 1.0 / max(1, len(cand_symbols) if 'cand_symbols' in locals() else 1)

                    # Use equity_for_caps (computed earlier) for dollar cap calculations
                    mvo_cap = mvo_w * MAX_PORTFOLIO_EXPOSURE * float(
                        globals().get('equity_for_caps', equity_for_caps if 'equity_for_caps' in locals() else equity))

                    alloc_before_mvo = alloc

                    # If the computed MVO cap would be smaller than MIN_BUY_AMOUNT, skip enforcing the cap
                    if mvo_cap >= MIN_BUY_AMOUNT:
                        alloc = min(alloc, mvo_cap)
                        print(
                            f"[MVO-CAP] {sym} | mvo_w={mvo_w:.6f} | mvo_cap=${mvo_cap:.2f} | alloc_before=${alloc_before_mvo:.2f} -> final_alloc=${alloc:.2f}")
                    else:
                        # Skip cap to avoid micro-caps that kill trades
                        print(
                            f"[MVO-CAP-SKIP] {sym} | mvo_w={mvo_w:.6f} | mvo_cap=${mvo_cap:.2f} < MIN_BUY_AMOUNT ${MIN_BUY_AMOUNT:.2f}; using alloc=${alloc_before_mvo:.2f}")
                        alloc = alloc_before_mvo
                    # -------------------------------------------------------------------------------
                    # -------------------------------------------------------------------------------
                    # --- INSERT: MVO debug, per-stock shares cap and optional fractional-fallback ---
                    try:
                        # final_alloc is the same as alloc at this point
                        final_alloc = float(alloc)
                    except Exception:
                        final_alloc = 0.0

                    # Debug print to reveal why a candidate might be skipped
                    try:
                        print(f"[MVO DEBUG] {sym} price={price:.2f} mvo_w={mvo_w:.6f} mvo_cap=${mvo_cap:.2f} alloc_before=${alloc_before_mvo:.2f} final_alloc=${final_alloc:.2f} MAX_SHARES_PER_STOCK={MAX_SHARES_PER_STOCK}")
                    except Exception:
                        print(f"[MVO DEBUG] {sym} debug print failed")

                    # compute per-stock shares cap from final_alloc (integer shares)
                    per_stock_shares_cap = int(math.floor(final_alloc / price)) if price > 0 else 0

                    # FRACTIONAL FALLBACK: allow fractional buy if integer cap == 0 but broker supports notional/fractional
                    ALLOW_FRACTIONAL = bool(globals().get('ALLOW_FRACTIONAL', False))
                    if per_stock_shares_cap == 0 and ALLOW_FRACTIONAL and final_alloc >= MIN_BUY_AMOUNT and price > 0:
                        frac_shares = float(final_alloc / price)
                        # round fractional shares to reasonable precision
                        planned_shares = round(frac_shares, 4)
                        planned_order_value = planned_shares * price
                        print(f"[FRACTIONAL] {sym}: using fractional planned_shares={planned_shares} (value ${planned_order_value:.2f}) due to final_alloc ${final_alloc:.2f}")
                    else:
                        # Fall back to integer planned_shares derived from final_alloc (existing behavior)
                        if 'planned_shares' not in locals() or planned_shares is None:
                            planned_shares = int(math.floor(final_alloc / price)) if price > 0 else 0

                        # If there is an explicit per-stock dollar cap you want to enforce (local_MAX_PER_TRADE),
                        # you can compute it here; otherwise this step preserves existing integer cap semantics.
                        # Attempt a 1-share override when value cap disallows shares but avail can buy 1 share.
                        try:
                            value_cap = float(globals().get('MAX_PER_TRADE', DEFAULT_MAX_PER_TRADE))
                        except Exception:
                            value_cap = float(DEFAULT_MAX_PER_TRADE)
                        max_shares_by_value = int(math.floor(value_cap / price)) if price > 0 else 0
                        if max_shares_by_value == 0 and price > 0 and avail >= price:
                            # conservative 1-share override so affordable names are not skipped silently
                            print(f"  [CAP OVERRIDE] {sym}: value_cap=${value_cap:.2f} < price=${price:.2f} but avail=${avail:.2f} -> allow 1 share override")
                            max_shares_by_value = 1
                        if max_shares_by_value < planned_shares:
                            planned_shares = max_shares_by_value

                        planned_order_value = planned_shares * price

                    # compute qty allowed by allocation
                    qty_by_alloc = Decimal(str(float(alloc) / price)).quantize(Decimal('0.000001'), rounding=ROUND_DOWN)

                    # ATR-based stop percentage (fallback to 5% if ATR missing)
                    try:
                        atr = float(ind_df.loc[ind_df['Symbol'] == sym, 'ATR_14'].iloc[0])
                        stop_pct = max(0.01, (STOP_ATR_MULT * atr) / price)
                    except Exception:
                        stop_pct = 0.05

                    # risk-based shares to keep risk per trade bounded
                    risk_dollar = RISK_PER_TRADE_PCT * equity
                    shares_by_risk = (risk_dollar / (stop_pct * price)) if stop_pct > 0 else float(qty_by_alloc)

                    # final qty: min of allocation, risk sizing, and max share cap
                    # ROUND to nearest integer (PSX doesn't allow fractional shares)
                    try:
                        final_qty = round(float(
                            min(qty_by_alloc, Decimal(str(shares_by_risk)), Decimal(str(MAX_SHARES_PER_STOCK)))))
                    except Exception:
                        final_qty = round(float(min(qty_by_alloc, Decimal(str(MAX_SHARES_PER_STOCK)))))

                    # If final_qty < 1, default to MIN_BUY_AMOUNT worth of shares
                    if final_qty < 1:
                        min_shares_needed = max(1, round(MIN_BUY_AMOUNT / price)) if price > 0 else 1
                        min_order_cost = min_shares_needed * price
                        
                        if min_order_cost <= avail:
                            final_qty = min_shares_needed
                            print(f"  ℹ️ {sym}: Defaulting to MIN_BUY_AMOUNT ({min_shares_needed} shares @ Rs.{min_order_cost:.2f})")
                        else:
                            print(f"❌ Skipping {sym}: Cannot afford MIN_BUY_AMOUNT (need Rs.{min_order_cost:.2f}, have Rs.{avail:.2f})")
                            continue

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

                    # submit buy (whole shares only - PSX doesn't allow fractional)
                    try:
                        qty_int = int(final_qty)
                        if qty_int < 1:
                            print(f"❌ Skipping {sym}: qty_int is {qty_int}, need at least 1 share.")
                            continue
                            
                        api.submit_order(
                            symbol=sym,
                            side='buy',
                            type='market',
                            qty=qty_int,
                            time_in_force='gtc'
                        )
                        used_cost = qty_int * price
                        reason = f"Top10 Score={row['Total_Score']}"
                        qty_submitted = float(qty_int)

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

                        # Record trade for state persistence
                        api.trades.append({
                            'timestamp': datetime.now().isoformat(),
                            'symbol': sym,
                            'side': 'BUY',
                            'quantity': qty_submitted,
                            'price': price,
                            'pnl_realized': 0
                        })
                        
                        # Update current price in API
                        api.current_prices[sym] = price
                        
                        # Save state and update dashboard after each trade
                        api.save_state()
                        api.update_dashboard(dashboard_handle)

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
        try:
            # 1. Update Snapshot
            current_prices = {}
            if 'ind_df' in locals() and not ind_df.empty: 
                for _, row in ind_df.iterrows():
                    current_prices[row['Symbol']] = row['Price']
            
            # Use regime from earlier
            current_regime = globals().get('REGIME', 'NEUTRAL')
            
            if current_prices and current_regime in ['BEAR', 'CRASH', 'Correction', 'NEUTRAL']:
                 prev_snapshot = load_hourly_bear_snapshot()
                 if prev_snapshot:
                     bear_candidates = []
                     for sym, curr_p in current_prices.items():
                         if sym not in prev_snapshot: continue
                         old_p = float(prev_snapshot[sym])
                         if old_p <= 0: continue
                         
                         pct_change = ((curr_p - old_p) / old_p) * 100
                         
                         # Basic Bear Filters
                         if pct_change < 0.2: continue # must show strength
                         if pct_change > 4.0: continue # not too volatile
                         
                         # Check filters
                         row = ind_df[ind_df['Symbol'] == sym]
                         if row.empty: continue
                         row = row.iloc[0]
                         
                         score_val = float(row.get('Total_Score_ML', row.get('Total_Score', 0)))
                         if score_val <= 2.0: score_val *= 100
                         if score_val < 60: continue
                         
                         rsi = float(row.get('RSI', 50))
                         if rsi > 70: continue
                         
                         sma20 = float(row.get('SMA20', 0))
                         if sma20 != 0 and curr_p < sma20: continue
                         
                         bear_candidates.append({
                             'sym': sym,
                             'price': curr_p,
                             'pct_change': pct_change,
                             'score': score_val
                         })
                     
                     # Execute Top 2
                     bear_candidates.sort(key=lambda x: x['pct_change'], reverse=True)
                     
                     for cand in bear_candidates[:2]:
                         sym = cand['sym']
                         price = cand['price']
                         
                         # Check budget/holdings
                         if sym in list(api.positions.keys()): continue
                         
                         # Size: conservative (5000 PKR approx or min buy)
                         qty = max(1, int(5000 / price)) if price > 0 else 0
                         if qty == 0: continue
                         
                         print(f"🐻 Bear Scalp Signal: {sym} (+{cand['pct_change']:.2f}%)")
                         
                         api.submit_order(symbol=sym, side='buy', type='market', qty=qty, time_in_force='day')
                         
                         # Add to portfolio with tight exits
                         new_entry = {
                            'Symbol': sym,
                            'Buy_Date': datetime.today().strftime('%Y-%m-%d'),
                            'Buy_Price': price,
                            'Qty': qty,
                            'Trailing_Stop': round(price * 0.98, 2),  
                            'Take_Target1': round(price * 1.012, 2), 
                            'Take_Ratio1': 1.0, 
                            'Remaining_Qty': qty
                         }
                         port_df = pd.concat([port_df, pd.DataFrame([new_entry])], ignore_index=True)
                         port_df.to_csv(PORTFOLIO, index=False)
                         
            # Save snapshot for next hour
            save_hourly_bear_snapshot(current_prices)
            
        except Exception as e:
            print(f"⚠️ Bear Strategy Error: {e}")

        # Save state and update dashboard before sleeping
        api.save_state()
        api.update_dashboard(dashboard_handle)
        
        print(f"🛌 Sleeping for {SLEEP_MINUTES} minute(s)...")
        time.sleep(SLEEP_MINUTES * 60) # 5 * 60 = 300 seconds

    except KeyboardInterrupt:
        print("\U0001F6D1 Interrupted by user. Saving state before exit...")
        api.save_state()
        print("💾 State saved. Exiting loop.")
        break

    except Exception as e:
        print(f"❗ Error in loop: {e}")
        time.sleep(60)



