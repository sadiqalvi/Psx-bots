##12/Oct/2025 have added the correct code for continous feature file and preservation of indicators

# ===========================
# SECTION 1: Imports & Configs
# ===========================
import sys
import os
import math
import time
import numpy as np
import pandas as pd

# PyPSX for Pakistan Stock Exchange data
sys.path.insert(0, r'c:\Users\DELL\Desktop\pyPsx bot\pypsx-library-main')
import pypsx

# PyTrader SDK for paper trading and dashboard
sys.path.insert(0, r'c:\Users\DELL\Desktop\pyPsx bot\pytrader-papertrading-sdk-main')
from pytrader import PyTrader, start_dashboard, Trader, Strategy

# yfinance kept for non-PSX index data as fallback
import yfinance as yf

from datetime import datetime, date, timedelta, timezone
from ta.volume import MFIIndicator, OnBalanceVolumeIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.trend import MACD, SMAIndicator
from ta.momentum import RSIIndicator, StochRSIIndicator
import cvxpy as cp
from tqdm import tqdm
from jinja2 import Template
from concurrent.futures import ThreadPoolExecutor, as_completed
import scipy.stats as ss
import json
from decimal import Decimal, ROUND_DOWN
from dateutil import parser
from pathlib import Path

# === CENTRAL SCRIPT DIRECTORY (for all file paths) ===
# All file paths should be relative to this directory to avoid files being created
# in the wrong location when running from a different working directory
SCRIPT_DIR = Path(__file__).parent

# ---------------- Weight files & safe startup loading ----------------
# Define canonical weight file names up-front so any later code can reference them
WEIGHTS_FILE = "learned_weights.json"          # legacy / canonical combined file (kept for compatibility)
WEIGHTS_FILE_ML = "learned_weights_ml.json"    # ML-specific weights
WEIGHTS_FILE_BUYUP = "learned_weights_buyup.json"  # Buying-on-up strategy weights

# Unified default_weights (union of indicators used by both strategies)
default_weights = {
    'Mu_Norm': 0.15,
    'MACD_Norm': 0.10,
    'Gap_Up': 0.05,
    'RSI_Norm': 0.15,
    'StochRSI_Norm': 0.10,
    'MFI_Norm': 0.10,
    'ATR_Score': 0.10,
    'BB_PctB_Norm': 0.10,
    'Liquidity_Score': 0.10,
    'OBV_Score': 0.05
}

# ------------------- Weight files & safe startup loading (single authoritative block) -------------------
# Use absolute paths relative to script directory
from pathlib import Path as _WgtPath
_WGT_DIR = _WgtPath(__file__).parent

WEIGHTS_FILE = str(_WGT_DIR / "learned_weights.json")            # legacy combined file (optional)
WEIGHTS_FILE_ML = str(_WGT_DIR / "learned_weights_ml.json")      # ML-specific learned weights
WEIGHTS_FILE_BUYUP = str(_WGT_DIR / "learned_weights_buyup.json")  # BuyUp strategy learned weights
BEAR_SNAPSHOT_FILE = str(_WGT_DIR / "bear_snapshot.json")

# canonical default weights (use non-zero values for scoring)
# These weights balance momentum, risk, and volume signals
default_weights = {
    'Mu_Norm': 0.15,         # Expected return (momentum)
    'MACD_Norm': 0.10,       # MACD signal
    'Gap_Up': 0.05,          # Gap up indicator
    'RSI_Norm': 0.15,        # RSI momentum
    'StochRSI_Norm': 0.10,   # Stochastic RSI
    'MFI_Norm': 0.10,        # Money flow
    'ATR_Score': 0.10,       # Volatility (inverse)
    'BB_PctB_Norm': 0.10,    # Bollinger band position
    'Liquidity_Score': 0.10, # Volume/liquidity
    'OBV_Score': 0.05,       # On-balance volume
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
    perf_df = pd.read_csv(str(SCRIPT_DIR / "condition_performance.csv"))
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


CONT_PERF_FILE = str(SCRIPT_DIR / "continuous_feature_perf.csv")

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
        # weekly run: use slightly longer lookback
        compute_continuous_perf_and_update(horizon_days=5, lookback_days=21, lr=0.05, ema_alpha=0.25)
    else:
        # optional: run a lightweight compute but do not update weights
        # compute_continuous_perf_and_update(horizon_days=5, lookback_days=7, lr=0.0, ema_alpha=0.0)
        pass
except Exception as e:
    print(f"⚠️ Continuous perf run failed: {e}")


# ===========================
# SECTION: PyTrader Adapter for PSX Paper Trading
# ===========================
print(f"\n{'='*60}")
print(f"🔧 TRADING PLATFORM: PyTrader (PSX Paper Trading)")
print(f"{'='*60}\n")

class TradingAPIAdapter:
    """Adapter for PyTrader PSX paper trading (replaces Alpaca API)"""
    
    def __init__(self, api_token=None, bot_id="Psx2.2"):
        """Initialize PyTrader adapter for PSX paper trading"""
        try:
            # Import PSXTerminalService for live price fetching
            from pytrader.data.psx_terminal_service import PSXTerminalService
            
            if not api_token:
                api_token = os.getenv('PYTRADER_API_TOKEN', 'dev-token')
            
            self.client = PyTrader(
                bot_id=bot_id,
                api_token=api_token,
                backend_url="https://pytrader-backend.onrender.com"
            )
            
            # Initialize PSXTerminalService for LIVE price fetching (no 15-min delay)
            self.psx_terminal = PSXTerminalService()
            print(f"✅ PSXTerminalService initialized for live prices")
            
            self.positions = {}
            self.cash = 1000000.0  # 1,000,000 PKR
            self.initial_cash = 1000000.0
            self.price_cache = {}
            self.trades = []
            self.equity_history = []
            self.equity_snapshots = []
            self.current_prices = {}
            self.session_start_time = datetime.now().isoformat()
            self.last_sent_trade_index = 0  # For incremental dashboard updates
            
            print(f"✅ PyTrader adapter initialized")
            print(f"   Bot ID: {bot_id}")
            print(f"   Initial Cash: Rs. {self.cash:,.0f}")
            
        except Exception as e:
            print(f"❌ PyTrader initialization failed: {e}")
            raise
    
    def get_account(self):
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
                except Exception:
                    pass
            
            # PRIORITY 2: Fall back to cached price if live fetch failed
            if price == 0 and hasattr(self, 'price_cache') and symbol in self.price_cache:
                price = self.price_cache[symbol]
            
            # PRIORITY 3: Last resort - pypsx (has 15-min delay, only for stocks)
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
                def __init__(self, p):
                    self._raw = {'p': float(p) if p else 0.0}
                    self.price = float(p) if p else 0.0
            return MockTrade(price)
            
        except Exception as e:
            print(f"⚠️ Price fetch failed for {symbol}: {e}")
            class MockTrade:
                def __init__(self, p):
                    self._raw = {'p': 0.0}
                    self.price = 0.0
            return MockTrade(0)
    
    def get_position(self, symbol):
        if symbol not in self.positions:
            raise Exception(f"Position for {symbol} does not exist")
        pos = self.positions[symbol]
        current_price = self.current_prices.get(symbol, pos.get('avg_entry_price', 0))
        
        class MockPosition:
            def __init__(self, data, curr_price):
                self.symbol = data['symbol']
                self.qty = data['qty']
                self.qty_available = data['qty']
                self.avg_entry_price = data['avg_entry_price']
                self.current_price = curr_price
                self.market_value = curr_price * data['qty']
                self.unrealized_pl = (curr_price - data['avg_entry_price']) * data['qty']
        return MockPosition(pos, current_price)
    
    def list_positions(self):
        positions = []
        for symbol, pos in self.positions.items():
            current_price = self.current_prices.get(symbol, pos.get('avg_entry_price', 0))
            class MockPosition:
                def __init__(self, data, curr_price):
                    self.symbol = data['symbol']
                    self.qty = data['qty']
                    self.qty_available = data['qty']
                    self.avg_entry_price = data['avg_entry_price']
                    self.current_price = curr_price
                    self.market_value = curr_price * data['qty']
                    self.unrealized_pl = (curr_price - data['avg_entry_price']) * data['qty']
            positions.append(MockPosition(pos, current_price))
        return positions
    
    def submit_order(self, symbol, side, type, qty, time_in_force='day', **kwargs):
        try:
            trade = self.get_latest_trade(symbol)
            current_price = trade._raw['p']
            if current_price <= 0:
                raise Exception(f"Invalid price for {symbol}: {current_price}")
            
            slippage = 0.0025
            if side.lower() == 'buy':
                execution_price = current_price * (1 + slippage)
                cost = execution_price * qty
                if cost > self.cash:
                    raise Exception(f"Insufficient funds: need Rs.{cost:.2f}, have Rs.{self.cash:.2f}")
                self.cash -= cost
                if symbol in self.positions:
                    old_pos = self.positions[symbol]
                    old_qty = old_pos['qty']
                    old_avg = old_pos['avg_entry_price']
                    new_qty = old_qty + qty
                    new_avg = ((old_qty * old_avg) + (qty * execution_price)) / new_qty
                    self.positions[symbol] = {'symbol': symbol, 'qty': new_qty, 'avg_entry_price': new_avg}
                else:
                    self.positions[symbol] = {'symbol': symbol, 'qty': qty, 'avg_entry_price': execution_price}
                self.current_prices[symbol] = execution_price
                # Log trade for dashboard
                self.trades.append({
                    'timestamp': datetime.now().isoformat(),
                    'symbol': symbol,
                    'side': 'BUY',
                    'qty': qty,
                    'price': execution_price,
                    'cost': cost
                })
                print(f"✅ [PyTrader] BUY {qty} shares of {symbol} @ Rs.{execution_price:.2f}")
            elif side.lower() == 'sell':
                if symbol not in self.positions:
                    raise Exception(f"No position to sell for {symbol}")
                pos = self.positions[symbol]
                if qty > pos['qty']:
                    raise Exception(f"Cannot sell {qty} shares, only have {pos['qty']}")
                execution_price = current_price * (1 - slippage)
                proceeds = execution_price * qty
                self.cash += proceeds
                remaining_qty = pos['qty'] - qty
                if remaining_qty > 0.0001:
                    self.positions[symbol]['qty'] = remaining_qty
                else:
                    del self.positions[symbol]
                # Log trade for dashboard
                self.trades.append({
                    'timestamp': datetime.now().isoformat(),
                    'symbol': symbol,
                    'side': 'SELL',
                    'qty': qty,
                    'price': execution_price,
                    'proceeds': proceeds
                })
                print(f"✅ [PyTrader] SELL {qty} shares of {symbol} @ Rs.{execution_price:.2f}")
            return {'status': 'filled', 'filled_avg_price': execution_price}
        except Exception as e:
            print(f"❌ [PyTrader] Order failed: {e}")
            raise
    
    def get_equity(self):
        positions_value = sum(
            pos['qty'] * self.current_prices.get(symbol, pos['avg_entry_price'])
            for symbol, pos in self.positions.items()
        )
        return self.cash + positions_value
    
    def get_all_positions(self):
        """Alias for list_positions for Alpaca-py compatibility"""
        return self.list_positions()
    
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
            'bot_id': 'Psx2.2',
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
            session_file = Path(__file__).parent / "testing2.2_session.json"
            with open(session_file, 'w') as f:
                json.dump(state, f, indent=2)
            print(f"💾 State saved to {session_file}")
        except Exception as e:
            print(f"❌ Failed to save state: {e}")
    
    def load_state(self) -> bool:
        """Load bot state from session file."""
        from pathlib import Path
        
        session_file = Path(__file__).parent / "testing2.2_session.json"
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
                    except Exception as e:
                        print(f"      {symbol}: Could not revalue ({e})")
            
            # Sync portfolio CSV with session quantities for consistency
            try:
                portfolio_file = Path(__file__).parent / "portfolio_2.2.csv"
                if portfolio_file.exists():
                    port_df = pd.read_csv(portfolio_file)
                    updated = False
                    
                    for symbol, pos_data in self.positions.items():
                        session_qty = pos_data.get('qty', 0)
                        if symbol in port_df['Symbol'].values:
                            csv_qty = float(port_df.loc[port_df['Symbol'] == symbol, 'Qty'].values[0])
                            if abs(csv_qty - session_qty) > 0.001:
                                port_df.loc[port_df['Symbol'] == symbol, 'Qty'] = session_qty
                                if 'Remaining_Qty' in port_df.columns:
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
        """Send current state to dashboard with metrics and incremental trades."""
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
        
        # Only append equity snapshots when value changes significantly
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
                'bot_id': 'Psx2.2',
                'initial_cash': self.initial_cash,
                'start_time': getattr(self, 'session_start_time', datetime.now().isoformat()),
                'status': 'active',
            }
        }
        
        # Send to dashboard
        if hasattr(dashboard_handle, 'publish'):
            dashboard_handle.publish(payload)



def reset_equity_peak_if_fresh(api_adapter):
    """
    If the bot has been effectively offline (no cash banked/available changes) for more than 4 hours,
    or if the equity peak is suspiciously high compared to current equity (e.g. > 20% diff immediately on load),
    reset the equity peak to current equity.
    This prevents the bot from waking up in "DEFENSIVE" or "PAUSE" mode due to stale state.
    """
    try:
        peak_file = "equity_peak.txt"
        if not os.path.exists(peak_file):
            return

        with open(peak_file, 'r') as f:
            try:
                stored_peak = float(f.read().strip())
            except:
                stored_peak = 0.0

        if stored_peak <= 0:
            return

        # Get current equity (best effort)
        try:
            acct = api_adapter.get_account()
            current_equity = float(acct.equity)
        except:
            # fallback if API fails
            return

        if current_equity <= 0:
            return

        # Condition 1: Peak is insanely higher than current (> 20% gap) 
        # which implies we withdrew funds or market crashed while off, 
        # but we don't want to start in PAUSE mode.
        gap = (stored_peak - current_equity) / stored_peak
        if gap > 0.20: 
            print(f"⚠️ Gap {gap*100:.1f}% > 20% detected on startup. Resetting equity peak from {stored_peak} to {current_equity}")
            with open(peak_file, 'w') as f:
                f.write(str(current_equity))
            # update global if it exists
            if 'equity_peak' in globals():
                globals()['equity_peak'] = current_equity

    except Exception as e:
        print(f"⚠️ reset_equity_peak_if_fresh failed: {e}")

# Initialize Trading Adapter
DASHBOARD_PORT = 8789
api = TradingAPIAdapter(bot_id="Psx2.2")
api.load_state()
reset_equity_peak_if_fresh(api)

print(f"\n{'='*60}")
print(f"🎨 Starting Dashboard")
print(f"{'='*60}")

class DummyStrategy(Strategy):
    def on_start(self): pass
    def on_data(self, data): pass

try:
    dashboard_trader = Trader(strategy=DummyStrategy(), symbols=[], bot_id="Psx2.2", initial_cash=1000000)
    dashboard_handle = start_dashboard(dashboard_trader, port=DASHBOARD_PORT, auto_open=True, log_level='warning')
    print(f"✅ Dashboard: http://localhost:{DASHBOARD_PORT}")
except Exception as e:
    print(f"⚠️ Dashboard failed to start: {e}")
    dashboard_handle = None

# --- User Config ---
STOCK_CSV = r'C:\Users\DELL\Desktop\pyPsx bot\testing2.2\KMI30_symbols.csv'
MAX_BUDGET = api.cash
MIN_HOLD_DAYS = 0.25  # 4 hours = 1/4 day
MAX_HOLD_DAYS = 7
hold_buffer_days = 0.25  # 4 hours = 1/4 day before banking allowed
EARLY_EXIT_PCT = 5.0      # Early sell at +5% profit
PROFIT_TARGET = 2.5       # Hybrid target at 2.5% profit
STOP_LOSS = 5.0           # Stop loss at -5%
DIP_MIN = -2.5
SLEEP_MINUTES = 20  # Changed from SLEEP_HOURS for faster loop iterations
MAX_SHARES_PER_STOCK = 5000  # PSX whole shares limit
DAILY_PROFIT_TARGET_DOLLARS = 5.0
DAILY_PROFIT_TARGET_PCT = 5.0
DAILY_PROFIT_TARGET = 5.0
SLIPPAGE_BPS = 0.0025   # slippage assumption (0.15%)
MAX_CANDIDATES = 10
PERSISTENCE_READINGS = 3

# --- File Paths (use absolute paths relative to script directory) ---
from pathlib import Path
_SCRIPT_DIR = Path(__file__).parent
IND_CSV = str(_SCRIPT_DIR / 'stock_indicators_2.2.csv')
OHLCV_CSV = str(_SCRIPT_DIR / 'stock_prices_2.2.csv')
KMI30_HISTORY_FILE = str(_SCRIPT_DIR / 'kmi30_history.csv')
DAILY_CORR_FILE = 'daily_correlations.csv'

# EWMA Correlation Constants
EWMA_HALFLIFE_DAYS = 20
CORR_BOOST_PCT = 0.15
CORR_TOP_N_TARGETS = 5
CORR_BASE_SCORE_MIN = 0.50
CORR_BOOST_CAP = 0.40
PORTFOLIO = str(_SCRIPT_DIR / 'portfolio_2.2.csv')
TRADES_LOG = str(_SCRIPT_DIR / 'Trade_Logs_2.2.csv')
BANKING_STATUS_FILE = str(_SCRIPT_DIR / "banking_status_2.2.txt")

# Score column names
TOTAL_SCORE_ML_COL = "Total_Score_ML"
TOTAL_SCORE_BUYUP_COL = "Total_Score_BUYUP"
SCORE_COL = globals().get('SCORE_COL', 'Total_Score')

# Index configuration - Use PSX KMI30 instead of ^DJI
PRIMARY_INDEX = "KMI30"

##===============
##CONSTANTS
##================
GAP_THRESH = 0.001
CURR_THRESH = 0.001

BREADTH_THRESH_BULL = 0.55
MARKET_SIGMA_THRESH = 0.015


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

# === REGIME STATE CONSTANTS ===
REGIME_STATE_FILE = "regime_state.json"
INTRADAY_CRASH_THRESHOLD = -0.015  # 1.5% drop = FORCE BEAR (PSX more volatile than US)

# === CORRELATION BOOST THRESHOLDS (from alpaca.py) ===
POS_CORR_THRESH = 0.40              # Min positive correlation for win spillover
NEG_CORR_THRESH = -0.30             # Max negative correlation for loss hedging  
BASE_BOOST = 0.10                   # 10% base boost
MAX_TOTAL_BOOST = 0.40              # 40% max cumulative boost
MIN_SCORE_FOR_LOG = 50.0            # Minimum score to log boost events
CORR_LOG_FILE = "daily_correlations.csv"
CORR_FILE = "correlation_matrix.csv"

# === SCORE THRESHOLDS BY REGIME (exact values from alpaca.py) ===
REGIME_THRESHOLDS = {
    'STRONG_BULL': {'floor': 55.0, 'quantile': 0.60, 'score_col': 'Total_Score_BUYUP'},
    'WEAK_BULL': {'floor': 60.0, 'quantile': 0.75, 'score_col': 'Total_Score_BUYUP'},
    'BULL': {'floor': 58.0, 'quantile': 0.60, 'score_col': 'Total_Score_BUYUP'},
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
# SECTION 1.5: REGIME STATE & KMI30 CALCULATOR
# ===========================

from datetime import timezone

# -------------------- Regime State Persistence --------------------
def load_regime_state():
    if os.path.exists(REGIME_STATE_FILE):
        try:
            with open(REGIME_STATE_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_regime_state(state):
    try:
        tmp = REGIME_STATE_FILE + ".tmp"
        with open(tmp, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        os.replace(tmp, REGIME_STATE_FILE)
    except Exception as e:
        print(f"⚠️ save_regime_state failed: {e}")

def _append_index_price(state, index_key, price, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    state.setdefault(index_key, {})
    state[index_key].setdefault('prices', [])
    state[index_key]['prices'].append([price, timestamp])
    state[index_key]['prices'] = state[index_key]['prices'][-10:]
    return state


# -------------------- KMI30 Index Manual Calculator --------------------
def calculate_kmi30_index_value(price_source='historical', target_date=None, price_column='Close'):
    """Calculate KMI30 index value from constituent stock prices and weights."""
    try:
        constituents = pypsx.index_constituents("KMI30")
        if constituents is None or constituents.empty:
            return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
        
        if 'Symbol' not in constituents.columns:
            constituents = constituents.reset_index()
        
        if 'IDX_WTG' not in constituents.columns:
            for alt in ['Weight', 'WEIGHT', 'Weightage', 'IDX_WEIGHT']:
                if alt in constituents.columns:
                    constituents['IDX_WTG'] = constituents[alt]
                    break
        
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
        weight_map = dict(zip(symbols, weights))
        
        if price_source == 'constituents':
            if 'CURRENT' in constituents.columns or 'Current' in constituents.columns:
                price_col = 'CURRENT' if 'CURRENT' in constituents.columns else 'Current'
                prices = constituents.set_index('Symbol')[price_col].to_dict() if 'Symbol' in constituents.columns else constituents[price_col].to_dict()
                date_str = datetime.now().strftime('%Y-%m-%d')
            else:
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
        
        elif price_source == 'historical':
            if not os.path.exists(OHLCV_CSV):
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
            
            df = pd.read_csv(OHLCV_CSV, parse_dates=['Date'])
            df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
            
            if target_date:
                target_dt = pd.to_datetime(target_date).normalize()
                df = df[df['Date'] == target_dt]
            else:
                target_dt = df['Date'].max()
                df = df[df['Date'] == target_dt]
            
            if df.empty:
                return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
            
            prices = {}
            for _, row in df.iterrows():
                sym = str(row.get('Symbol', '')).upper()
                if sym and price_column in df.columns:
                    prices[sym] = float(row[price_column])
            
            date_str = target_dt.strftime('%Y-%m-%d')
        else:
            return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}
        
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
            return {'value': None, 'source': 'error', 'stocks_used': stocks_used, 'date': date_str}
        
        normalized_value = total_weighted_value / total_weight_used * 100
        print(f"📊 KMI30 Calculated: {normalized_value:.2f} ({price_source}, {stocks_used} stocks)")
        
        return {'value': normalized_value, 'source': price_source, 'stocks_used': stocks_used, 'date': date_str}
    except Exception as e:
        print(f"⚠️ calculate_kmi30_index_value failed: {e}")
        return {'value': None, 'source': 'error', 'stocks_used': 0, 'date': None}


# -------------------- KMI30 Data & History Management --------------------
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
                    # If last date is TODAY (<= 0 days ago), we assume good. Otherwise update.
                    if (datetime.now() - last_date).days <= 0:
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
            else:
                # First time seeing a price today -> save as synthetic open
                s['synthetic_open'] = current
                s['synthetic_open_date'] = today_str
                save_regime_state(state)
                today_open = current
                print(f"[KMI30] Synthetic Open set: {today_open:,.2f}")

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


def apply_regime_smoothing(state, index_key, new_regime, persistence=None):
    if persistence is None:
        persistence = PERSISTENCE_READINGS
    
    try:
        s = state.setdefault(index_key, {})
        hist = s.setdefault('regime_history', [])
        hist.append({'regime': str(new_regime), 'ts': datetime.now(timezone.utc).isoformat()})
        hist = hist[-persistence:]
        s['regime_history'] = hist
        
        smoothed = s.get('smoothed_regime')
        if len(hist) >= persistence and all(h.get('regime') == new_regime for h in hist):
            smoothed = str(new_regime)
        elif not smoothed:
            counts = {}
            for h in hist:
                counts[h['regime']] = counts.get(h['regime'], 0) + 1
            smoothed = max(counts.items(), key=lambda x: x[1])[0] if counts else str(new_regime)
        
        s['smoothed_regime'] = smoothed
        state[index_key] = s
        save_regime_state(state)
        return smoothed, state
    except Exception:
        return str(new_regime), state


# -------------------- Drawdown Tier Helper --------------------
def apply_drawdown_tiers(equity, peak, draw_caution=DRAW_CAUTION, draw_defensive=DRAW_DEFENSIVE, draw_pause=DRAW_PAUSE):
    if peak is None or peak <= 0:
        return 'NORMAL', {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0}
    
    drawdown = (peak - equity) / peak
    
    if drawdown >= draw_pause:
        return 'PAUSE', {'risk_pct_mult': 0, 'max_per_trade_mult': 0, 'min_buy_amount_mult': 0, 'cash_buffer': 0.5}
    elif drawdown >= draw_defensive:
        return 'DEFENSIVE', {'risk_pct_mult': 0.5, 'max_per_trade_mult': 0.5, 'min_buy_amount_mult': 1.5, 'cash_buffer': 0.25}
    elif drawdown >= draw_caution:
        return 'CAUTION', {'risk_pct_mult': 0.75, 'max_per_trade_mult': 0.75, 'min_buy_amount_mult': 1.25, 'cash_buffer': 0.1}
    return 'NORMAL', {'risk_pct_mult': 1.0, 'max_per_trade_mult': 1.0, 'min_buy_amount_mult': 1.0, 'cash_buffer': 0}


# -------------------- Equity Peak Tracking --------------------
PEAK_FILE = "equity_peak.txt"

def read_equity_peak():
    try:
        if os.path.exists(PEAK_FILE):
            with open(PEAK_FILE, 'r') as f:
                return float(f.read().strip())
    except Exception:
        pass
    return None

def update_equity_peak(current_equity):
    peak = read_equity_peak()
    if peak is None or current_equity > peak:
        try:
            with open(PEAK_FILE, 'w') as f:
                f.write(str(current_equity))
            return current_equity
        except Exception:
            pass
    return peak if peak else current_equity


def get_active_weights_for_regime(regime):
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
# First try to fetch KMI30 constituents dynamically from pypsx
print(f"📥 Fetching {PRIMARY_INDEX} symbols from PyPSX...")
try:
    kmi30_df = pypsx.index_constituents(PRIMARY_INDEX)
    if kmi30_df is not None and not kmi30_df.empty and 'Symbol' in kmi30_df.columns:
        tickers = kmi30_df['Symbol'].dropna().unique().tolist()
        print(f"✅ Loaded {len(tickers)} symbols from PyPSX for {PRIMARY_INDEX}")
    else:
        raise ValueError("Empty index constituents")
except Exception as e:
    print(f"⚠️ Failed to fetch {PRIMARY_INDEX} symbols: {e}")
    print(f"   Fallback to CSV...")
    df_stocks = pd.read_csv(STOCK_CSV)
    tickers = df_stocks['Symbol'].dropna().unique().tolist()

ind_rows, price_rows, failed_symbols = [], [], []

print(f"📥 Downloading 2y data from PyPSX...")

for sym in tqdm(tickers):
    success = False

    for attempt in range(RETRIES):
        try:
            # Use pypsx to download historical data
            ticker = pypsx.PSXTicker(sym)
            end_date = date.today()
            start_date = end_date - timedelta(days=730)  # 2 years
            
            data = ticker.get_historical(
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d'),
                show_progress=False
            )

            if data is None or data.empty or len(data) < MIN_DATA_POINTS:
                raise ValueError("Data too short or empty")

            data.dropna(inplace=True)
            
            # PyPSX uses uppercase column names - normalize them
            data.columns = [c.upper() for c in data.columns]
            
            # Map columns to standard names
            col_map = {'CLOSE': 'Close', 'OPEN': 'Open', 'HIGH': 'High', 
                       'LOW': 'Low', 'VOLUME': 'Volume', 'TURNOVER': 'Volume'}
            for old, new in col_map.items():
                if old in data.columns and new not in data.columns:
                    data[new] = data[old]
            
            if 'Close' not in data.columns and 'CLOSE' in data.columns:
                data['Close'] = data['CLOSE']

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
    pd.DataFrame(failed_symbols, columns=["Failed Symbols"]).to_csv(str(SCRIPT_DIR / "failed_downloads.csv"), index=False)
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

        # User expectation: Score 0-100
        return score * 100.0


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
    # For now, default to ML score (will be overridden in main loop based on actual regime)
    if 'Total_Score' not in combined_ind.columns:
        combined_ind['Total_Score'] = combined_ind.get(TOTAL_SCORE_ML_COL, 0.0)

except Exception as e:
    print(f"⚠️ Could not compute mu/sigma z-scores and Total_Score: {e}")
    # fallback: compute Total_Score from binary only if something failed
    try:
        bw = weights if 'weights' in globals() else default_weights
        combined_ind['binary_weighted'] = combined_ind.apply(lambda r: sum(float(r.get(c,0))*bw.get(c,0) for c in bw), axis=1)
        combined_ind['Total_Score'] = (combined_ind['binary_weighted'] / sum(bw.values())) * 100.0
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
        now = datetime.now(timezone.utc).timestamp()
        if not isinstance(payload, dict):
            return
        if sym not in payload:
            payload[sym] = {'score': 0.0, 'last_updated_ts': now}
        payload[sym]['score'] = float(payload[sym].get('score', 0.0)) + float(increment)
        payload[sym]['last_updated_ts'] = now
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
                            counters[target_sym] = {'score': float(counters.get(target_sym, 0.0)), 'last_updated_ts': datetime.now(timezone.utc).timestamp()}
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
    """Return best-effort current price for sym (float) using PyPSX/price cache."""
    # Try api.price_cache first (populated from indicator data)
    try:
        if sym in api.price_cache and api.price_cache[sym] > 0:
            return float(api.price_cache[sym])
    except Exception:
        pass
    
    # Try pypsx ticker.info for live price
    try:
        ticker = pypsx.PSXTicker(sym)
        info = ticker.info
        price = (info.get('CURRENT') or info.get('LDCP') or 
                info.get('CLOSE') or info.get('LAST') or 0)
        if price and float(price) > 0:
            api.price_cache[sym] = float(price)  # Cache it
            return float(price)
    except Exception:
        pass
    
    # Try pypsx snapshot
    try:
        ticker = pypsx.PSXTicker(sym)
        snapshot = ticker.snapshot()
        if snapshot is not None and not snapshot.empty:
            price = float(snapshot.iloc[-1].get('CLOSE', 0))
            if price > 0:
                api.price_cache[sym] = price
                return price
    except Exception:
        pass
    
    # Fallback: try reading from ind_df if available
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

        now_ts = datetime.now(timezone.utc).isoformat()

        # Build the row with defaults
        detail_row = {
            'Timestamp': now_ts,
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
    perf_df.to_csv("condition_performance.csv", index=False)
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


def mine_weekly_patterns(indicator_file=IND_CSV, output_file="weekly_success_patterns.csv"):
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

    for pos in positions:
        sym = pos['symbol'] if isinstance(pos, dict) else pos.symbol
        try:
            available_qty = float(pos['qty'] if isinstance(pos, dict) else pos.qty)
            live_price = float(pos['current_price'] if isinstance(pos, dict) else pos.current_price)
            avg_entry = float(pos.get('avg_entry_price', 0.0) if isinstance(pos, dict) else getattr(pos, 'avg_entry_price', 0.0) or 0.0)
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

            # Use PyTrader adapter for sell order
            api.submit_order(symbol=sym, side='sell', type='market', qty=float(safe_qty))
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
    """
    Check if a symbol is tradable.
    For PSX paper trading via PyTrader, all symbols are tradable.
    Fractional shares are NOT supported on PSX - only whole shares.
    Returns True to allow trading, the bot handles whole share sizing elsewhere.
    """
    try:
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
        port_df = pd.DataFrame(columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty'])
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



REGIME_STATE_FILE = str(SCRIPT_DIR / "regime_state.json")

# Index configuration for PSX - Use KMI30 (not DJI)
# The PRIMARY_INDEX is already defined earlier as 'KMI30' at line 930
INDEX_CONFIG = {
    'KMI30': {'name': 'KMI30 Index', 'ticker': 'KMI30'},
    'KSE100': {'name': 'KSE-100 Index', 'ticker': 'KSE100'},
    'KSE30': {'name': 'KSE-30 Index', 'ticker': 'KSE30'},
}
# PRIMARY_INDEX is already set to 'KMI30' above, don't override it here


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
    Fetch index data using pypsx for PSX indices.
    Returns: {'prev_close': float|None, 'today_open': float|None, 'daily': DataFrame|None}
    """
    try:
        # For PSX indices, use pypsx
        if ticker in ['KMI30', 'KSE100', 'KSE30', 'ALLSHR']:
            # Get index historical data
            end_date = date.today()
            start_date = end_date - timedelta(days=lookback_days + 5)
            
            try:
                # Try to get index data from pypsx
                idx_data = pypsx.index_historical(
                    ticker,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d')
                )
                
                if idx_data is not None and not idx_data.empty:
                    # Normalize column names
                    idx_data.columns = [c.upper() for c in idx_data.columns]
                    
                    close_col = 'CLOSE' if 'CLOSE' in idx_data.columns else 'Close'
                    if close_col not in idx_data.columns and 'VALUE' in idx_data.columns:
                        close_col = 'VALUE'
                    
                    if close_col in idx_data.columns:
                        idx_data = idx_data.dropna(subset=[close_col])
                        
                        if len(idx_data) >= 2:
                            prev_close = float(idx_data[close_col].iloc[-2])
                            today_close = float(idx_data[close_col].iloc[-1])
                            return {'prev_close': prev_close, 'today_open': today_close, 'daily': idx_data}
                        elif len(idx_data) == 1:
                            return {'prev_close': float(idx_data[close_col].iloc[0]), 'today_open': None, 'daily': idx_data}
            except Exception as e:
                print(f"[PYPSX INDEX] Error fetching {ticker}: {e}")
            
            # Fallback: use constituents average price
            try:
                constituents = pypsx.index_constituents(ticker)
                if constituents is not None and not constituents.empty and 'Symbol' in constituents.columns:
                    prices = []
                    for sym in constituents['Symbol'].head(10):  # Sample first 10
                        try:
                            if sym in api.price_cache:
                                prices.append(api.price_cache[sym])
                        except Exception:
                            pass
                    if prices:
                        avg_price = sum(prices) / len(prices)
                        return {'prev_close': avg_price, 'today_open': avg_price, 'daily': None}
            except Exception:
                pass
        
        # Neutral fallback
        return {'prev_close': None, 'today_open': None, 'daily': None}
        
    except Exception as e:
        print(f"[INDEX] Error in get_index_prev_open: {e}")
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

    ticker = INDEX_CONFIG.get(index_key, {}).get('ticker', 'KMI30')  # Default to KMI30 for PSX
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
        today_open = kmi30_data.get('today_open')
        current = kmi30_data.get('current')
        
        if prev_close is None or today_open is None:
            # print(f"⚠️ Could not calculate KMI30 values")
            return "NEUTRAL", {'reason': 'no_index_data'}, state
        
        # Use current if available, otherwise fall back to today_open
        current_price = current if current else today_open
        
    except Exception as e:
        print(f"⚠️ Regime Index Calculation Failed: {e}")
        return "NEUTRAL", {'reason': f'calc_error: {e}'}, state
    
    # Update price in state (inline append, since helper might be missing)
    if current_price:
         now_ts = datetime.now(timezone.utc).isoformat()
         s = state.setdefault(index_key, {})
         p_list = s.setdefault('prices', [])
         p_list.append([float(current_price), now_ts])
         s['prices'] = p_list[-10:] # Keep last 10
         state[index_key] = s
    
    # 2. Calculate Gap and Intraday Movement
    gap_pct = 0.0
    intraday_pct = 0.0
    
    if prev_close and prev_close > 0:
        if today_open:
            gap_pct = (today_open - prev_close) / prev_close
        if current_price:
            total_move_pct = (current_price - prev_close) / prev_close
    
    if today_open and today_open > 0 and current_price:
        intraday_pct = (current_price - today_open) / today_open
    
    # 3. Score the Regime
    score = 0
    
    # Gap Analysis (30 pts max)
    if gap_pct > 0.005:  # >0.5% gap up
        score += 15
    if gap_pct > 0.01:   # >1% gap up
        score += 15
    elif gap_pct < -0.005:  # Gap down
        score -= 15
    elif gap_pct < -0.01:  # Big gap down
        score -= 15
    
    # Intraday Movement (40 pts max)
    if intraday_pct > 0:
        score += 20  # Positive intraday
    if intraday_pct > 0.005:  # >0.5% intraday
        score += 20
    elif intraday_pct < -0.005:  # Negative intraday
        score -= 20
    elif intraday_pct < -0.01:  # Big negative intraday
        score -= 20
    
    # Price vs Previous Close (for trend context)
    if current_price and prev_close and prev_close > 0:
        day_change = (current_price - prev_close) / prev_close
        if day_change > 0:
            score += 10
        elif day_change < -0.005:
            score -= 10
    
    # 4. INTRADAY CRASH PROTECTION
    if intraday_pct < INTRADAY_CRASH_THRESHOLD:
        print(f"📉 Intraday Crash Detected ({intraday_pct:.2%}) → FORCING BEAR")
        save_regime_state(state)
        return "BEAR", {
            'score': 0,
            'drop': round(intraday_pct, 4),
            'reason': 'crash_detected',
            'index_price': round(current_price, 2) if current_price else 0
        }, state
    
    # 5. Final Mapping
    if score >= 50:
        regime = "STRONG_BULL"
    elif score >= 30:
        regime = "WEAK_BULL"
    elif score >= 10:
        regime = "NEUTRAL"
    else:
        regime = "BEAR"
    
    print(f"🛡️ Regime: {regime} (Score: {score}) | Gap: {gap_pct:+.2%} | Intraday: {intraday_pct:+.2%}")
    save_regime_state(state)
    return regime, {
        'score': score, 
        'gap_pct': round(gap_pct*100, 2), 
        'intraday_pct': round(intraday_pct*100, 2),
        'index_price': round(current_price, 2) if current_price else 0
    }, state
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

        # current price (try api.price_cache first, fallback to pypsx index)
        try:
            curr_price = float(api.get_latest_trade(ticker)._raw['p'])
        except Exception:
            # Try pypsx for index constituents average
            try:
                if ticker in ['KMI30', 'KSE100', 'KSE30', 'ALLSHR']:
                    constituents = pypsx.index_constituents(ticker)
                    if constituents is not None and not constituents.empty and 'Symbol' in constituents.columns:
                        prices = []
                        for sym in constituents['Symbol'].head(15):
                            if sym in api.price_cache and api.price_cache[sym] > 0:
                                prices.append(api.price_cache[sym])
                        if prices:
                            curr_price = sum(prices) / len(prices)
            except Exception:
                curr_price = None


    # If we have neither current nor prev_close, fallback to simple neutral regime
    if curr_price is None:
        return 'NEUTRAL', {'reason': 'no_index_price'}, state


    # Append to state with special handling for start-of-day samples
    s = state.setdefault(index_key, {})
    s.setdefault('prices', [])

    seeded_today = s.get('seeded_date') == datetime.now(timezone.utc).strftime('%Y-%m-%d')
    if not seeded_today:
        if prev_close is not None:
            s['prices'].append((float(prev_close), now_ts + "_seed_prev"))
        if today_open is not None:
            s['prices'].append((float(today_open), now_ts + "_seed_open"))
        s['seeded_date'] = datetime.now(timezone.utc).strftime('%Y-%m-%d')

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
    # Normalize weights sum to 1.0 (approx)
    score_cont = (w_gap * gap_score_cont + w_curr * curr_score_cont + w_bread * bread_score_cont) / (w_gap + w_curr + w_bread)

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
        elif score_cont < 0.45:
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

# Use absolute paths relative to this script's directory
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
def compute_ewmc_matrix(price_csv=None, halflife=None):
    """
    Compute Exponentially Weighted Moving Correlation (EWMC) matrix.
    """
    try:
        if price_csv is None:
            # Use globals() to resolve OHLCV_CSV if not passed
            price_csv = globals().get('OHLCV_CSV', 'stock_prices_2.2.csv')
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
            price_csv = globals().get('OHLCV_CSV', 'stock_prices_2.2.csv')
        
        # Use global constants with fallbacks
        if boost_pct is None:
            boost_pct = globals().get('CORR_BOOST_PCT', 0.15)
        top_n = globals().get('CORR_TOP_N_TARGETS', 5)
        # Use 0.50 as default if not defined
        base_score_min = globals().get('CORR_BASE_SCORE_MIN', 0.50)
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
            
        print(f"\\n🔗 Checking Correlations ({len(port_df)} holdings)...")
        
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
            print(f"🚀 Applied EWMC boosts to {boosted_count} candidates.")
            
        return candidates

    except Exception as e:
        print(f"⚠️ apply_ewmc_boosts error: {e}")
        return candidates
    """
    Compute Exponentially Weighted Moving Correlation (EWMC) matrix.
    Returns a DataFrame: index=Symbol, columns=Symbol, values=Correlation
    """
    try:
        if not os.path.exists(price_csv):
            return pd.DataFrame()
            
        df = pd.read_csv(price_csv, parse_dates=['Date'])
        pivot = df.pivot(index='Date', columns='Symbol', values='Close').sort_index()
        
        # Compute EWMC
        ewm_corr = pivot.ewm(span=span).corr()
        
        # The result is a MultiIndex (Date, Symbol) x Symbol
        # We want the LAST slice (most recent date)
        latest_date = ewm_corr.index.get_level_values(0)[-1]
        latest_matrix = ewm_corr.xs(latest_date)
        
        # Clean up
        latest_matrix = latest_matrix.fillna(0.0)
        return latest_matrix
    except Exception as e:
        print(f"⚠️ EWMC Calc Failed: {e}")
        return pd.DataFrame()

# NOTE: The legacy apply_ewmc_boosts with 0.5/-0.5 thresholds was removed.
# The correct version with 0.4/-0.3 thresholds is defined above.

def safe_sell(symbol, qty, order_type='market', time_in_force='day'):
    """
    Strictly checks position ownership before selling to prevent shorts.
    """
    try:
        # Pre-flight Check
        try:
            pos = api.get_position(symbol)
            qty_owned = float(pos.qty)
            if qty_owned < float(qty):
                # Auto-correct qty
                print(f"⚠️ SafeSell Adjustment: Req {qty} > Owned {qty_owned}. Adjusting...")
                qty = qty_owned
                
            if qty <= 0:
                print(f"🚫 SafeSell Blocked: Qty {qty} <= 0")
                return None
        except Exception:
            # 404 Not Found or other error -> Position doesn't exist
            print(f"🚫 SafeSell Blocked: Position for {symbol} not found.")
            return None
            
        # Execute using PyTrader adapter
        if order_type == 'market':
            return api.submit_order(symbol=symbol, side='sell', type='market', qty=float(qty))
        return None
        
    except Exception as e:
        print(f"❌ SafeSell Exception for {symbol}: {e}")
        return None


# === OPTIONAL: Weekly ML Update on Monday Morning ===
try:
    if datetime.now().weekday() == 0:  # Monday
        import ml_weight_optimizer_Psx2_2 as ml_opt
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
                    kmi30_csv_path = r'C:\Users\DELL\Desktop\pyPsx bot\testing2.2\KMI30_symbols.csv'
                    if os.path.exists(kmi30_csv_path):
                        kmi30_df = pd.read_csv(kmi30_csv_path)
                        if 'Symbol' in kmi30_df.columns:
                            kmi30_symbols = kmi30_df['Symbol'].dropna().unique().tolist()
                except Exception as e:
                    print(f"   ⚠️ Could not load KMI30 symbols: {e}")
                
                # Combine and deduplicate
                symbols_to_fetch = list(set(position_symbols + kmi30_symbols))
                print(f"   📡 Fetching LIVE prices for {len(symbols_to_fetch)} symbols...")
                
                live_price_count = 0
                for sym in symbols_to_fetch:
                    try:
                        price_data = api.psx_terminal.get_price(sym)
                        if price_data and price_data.get('price'):
                            live_price = float(price_data['price'])
                            api.price_cache[sym] = live_price
                            if hasattr(api, 'current_prices'):
                                api.current_prices[sym] = live_price
                            live_price_count += 1
                    except Exception:
                        pass
                
                print(f"   ✅ Updated {live_price_count}/{len(symbols_to_fetch)} with LIVE prices")
            else:
                # Fallback: Populate API price cache from indicator data (stale prices)
                price_cols = ['Price', 'CLOSE', 'Close', 'Current', 'Last_Price', 'LTP']
                for col in price_cols:
                    if col in ind_df.columns:
                        for _, row in ind_df.iterrows():
                            sym = row['Symbol']
                            try:
                                val = row[col]
                                if val and float(val) > 0 and sym not in api.price_cache:
                                    api.price_cache[sym] = float(val)
                            except Exception:
                                pass
                        print(f"   📊 Price cache populated from '{col}' column ({len(api.price_cache)} prices)")
                        break
            
            # Update ind_df with live prices from cache (so indicator DataFrame has current prices)
            if 'Price' in ind_df.columns and len(api.price_cache) > 0:
                updated_count = 0
                for idx, row in ind_df.iterrows():
                    sym = row['Symbol']
                    if sym in api.price_cache and api.price_cache[sym] > 0:
                        ind_df.at[idx, 'Price'] = api.price_cache[sym]
                        updated_count += 1
                print(f"   📈 Updated {updated_count} indicator prices with LIVE data")
        else:
            print(f"⚠️ Indicator file {IND_CSV} not found! Using empty DataFrame")
            ind_df = pd.DataFrame(columns=['Symbol', 'Price', 'Total_Score'])


        port_df = pd.read_csv(PORTFOLIO, parse_dates=['Buy_Date']) if os.path.exists(PORTFOLIO) else pd.DataFrame(
            columns=['Symbol', 'Buy_Date', 'Buy_Price', 'Qty']
        )

        # Sync: reconcile port_df with actual API positions to avoid "Sell error: Position does not exist"
        try:
            live_positions = {p.symbol for p in api.list_positions()}
            # Only keep rows where the symbol is actually held in the API
            original_len = len(port_df)
            port_df = port_df[port_df['Symbol'].isin(live_positions)]
            if len(port_df) < original_len:
                print(f"🔄 Synced portfolio CSV: Removed {original_len - len(port_df)} ghost positions (not in API).")
                port_df.to_csv(PORTFOLIO, index=False)
        except Exception as e:
            print(f"⚠️ Portfolio sync failed: {e}")

        # Load mined patterns (once per loop)
        try:
            if os.path.exists(str(SCRIPT_DIR / "weekly_success_patterns.csv")):
                pattern_df = pd.read_csv(str(SCRIPT_DIR / "weekly_success_patterns.csv"))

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
            
            # FIX: Use actual cash available, not MAX_BUDGET - market_value
            # The user's actual cash is what they can spend, not a theoretical budget limit
            actual_cash = float(api.cash)  # Use cash from TradingAPIAdapter
            avail = max(0.0, actual_cash)
            
            # Sync global 'used'
            used = mkt_value_live
        except Exception:
            # Fallback: try to get cash from api directly
            try:
                avail = max(0.0, float(api.cash))
                used = 0.0
            except:
                avail = 0.0
                used = 0.0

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
                # Fallback: compute once (rare).
                # New KMI30 logic only needs ind_df (and optional index_key)
                immediate_regime, regime_info, state = get_market_regime(ind_df, index_key=PRIMARY_INDEX)
                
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

        # ==============================================================================
        # === LIVE INDICATOR UPDATE & SCORING RECALC ===
        # ==============================================================================
        print(f"🔄 Recalculating scores for Regime: {regime}...")
        
        # Select Weight Set
        if regime == 'BULL':
            active_weights = globals().get('weights_buyup', default_weights)
            print(f"   -> Using BULLISH weights (BuyUp)")
        else:
            active_weights = globals().get('weights_ml', default_weights)
            print(f"   -> Using DEFENSIVE/NEUTRAL weights (ML)")
            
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
                                position = api.get_position(sym)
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
            # ---------------- Regime check & drawdown-aware gating (non-drastic insertion) ----------------
            # ---------------- Regime check & drawdown-aware gating (non-drastic insertion) ----------------
            # --- SINGLE TOP-OF-LOOP Regime compute + smoothing (one call per loop) ---
            try:
                # immediate regime from price + indicators
                immediate_regime, regime_info, regime_state = get_market_regime(ind_df, index_key=PRIMARY_INDEX)


                # apply smoothing/persistence (requires apply_regime_smoothing to exist)
                try:
                    smoothed_regime, regime_state = apply_regime_smoothing(
                        regime_state, PRIMARY_INDEX, immediate_regime, persistence=PERSISTENCE_READINGS
                    )
                except TypeError:
                    # older signature fallback (if your apply_regime_smoothing doesn't accept persistence kwarg)
                    smoothed_regime, regime_state = apply_regime_smoothing(
                        regime_state, PRIMARY_INDEX, immediate_regime
                    )

                # final regime (prefer the smoothed value)
                regime = smoothed_regime if smoothed_regime else immediate_regime

                # persist and expose for the rest of the loop so we don't call get_market_regime again
                save_regime_state(regime_state)
                globals()['REGIME_INFO'] = regime_info
                globals()['REGIME_STATE'] = regime_state
                globals()['REGIME'] = regime

                # safe printing using .get()
                print(
                    f"🔔 Market Regime -> {regime} | score={regime_info.get('score', 0):.3f} | gap={regime_info.get('gap', 0):.3f} | breadth={regime_info.get('breadth', 0):.2%} | sigma={regime_info.get('market_sigma', 0):.4f} | samples={regime_info.get('samples_count', 0)}")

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
            is_bullish = regime in ('BULL', 'STRONG_BULL', 'WEAK_BULL')
            
            # NEW LOGIC: BULL regime can OVERRIDE the PAUSE tier
            if tier == 'PAUSE' and is_bullish:
                print(f"🔔 BULL regime overrides PAUSE tier: Market is bullish ({regime}) - allowing strict filtered buying.")
                tier = 'DEFENSIVE'
                tier_mult = {'risk_pct_mult': 0.50, 'max_per_trade_mult': 0.50,
                             'min_buy_amount_mult': 1.5, 'cash_buffer': 0.15}
            
            if regime == 'BEAR' or tier in ('DEFENSIVE', 'PAUSE'):
                print(
                    f"⚠️ Defensive gating active: Regime={regime} | Tier={tier} -> tightening thresholds and disabling strategy boost.")
                strategy_boost = False

                # PAUSE = complete block (only if NOT bullish), DEFENSIVE = very strict
                if tier == 'PAUSE':
                    # completely block buys in PAUSE tier (only reached if NOT bullish)
                    candidates = candidates.iloc[0:0]
                    print("🛑 PAUSE tier: All buying blocked due to >20% drawdown (market is not bullish)")
                else:
                    # Set floor according to situation
                    # When BULL overrides PAUSE -> DEFENSIVE, use the BULL floor (58) not the strict DEFENSIVE floor (70)
                    if tier == 'DEFENSIVE' and is_bullish:
                        floor = 58.0  # BULL floor - be more permissive since market is bullish
                        print(f"   📊 DEFENSIVE (BULL override): Using floor={floor}")
                    elif tier == 'DEFENSIVE':
                        floor = 70.0  # Normal DEFENSIVE tier (not from BULL override)
                        print(f"   📊 DEFENSIVE tier active: Using floor={floor}")
                    elif regime == 'BEAR':
                        floor = 58.0  # user requested: base score 58
                    else:
                        # fallback safety
                        floor = 58.0

                    # Filter on ML score if available, else fallback to Total_Score
                    if TOTAL_SCORE_ML_COL in candidates.columns:
                        candidates = candidates[candidates[TOTAL_SCORE_ML_COL] >= floor].copy()
                    elif 'Total_Score' in candidates.columns:
                        candidates = candidates[candidates['Total_Score'] >= floor].copy()
                    else:
                        candidates = candidates.iloc[0:0]
                    
                    # Set quantile_level for defensive mode (lower = more permissive)
                    quantile_level = 0.40

            else:
                # Not defensive/paused — pick quantiles as before but keep NEUTRAL more permissive if desired
                if regime == 'BULL' and tier == 'NORMAL':
                    quantile_level = 0.80 if not strategy_boost else 0.70
                elif regime == 'NEUTRAL' and tier == 'NORMAL':
                    # keep neutral a bit more permissive (you requested >= 0.60 floor, quantile drives additional selectivity)
                    quantile_level = 0.75 if not strategy_boost else 0.65
                else:
                    quantile_level = 0.60 if not strategy_boost else 0.50

            # ---------------- end gating ----------------
            # If still non-empty, choose score column and compute dynamic threshold and filter
            if not candidates.empty:
                # --- Decide which score column to use this loop (regime-aware) ---
                try:
                    if regime == 'BULL' and tier == 'NORMAL' and TOTAL_SCORE_BUYUP_COL in candidates.columns:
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

                # Determine absolute floor per your requested rules
                # Determine absolute floor per your requested rules
                # User Request (22-Dec): Unify all condition floors to 58.0
                if regime == 'BULL' and score_col == TOTAL_SCORE_BUYUP_COL:
                    floor = 58.0
                elif regime == 'BEAR':
                    floor = 58.0
                elif regime == 'NEUTRAL':
                    floor = 58.0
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

                # If the regime is BULL but BUYUP column isn't present and we fell back to ML,
                # keep the user's requested minimum baseline of 0.58.
                if regime == 'BULL' and score_col != TOTAL_SCORE_BUYUP_COL:
                    # warn user that BUYUP was not found, but enforce 0.58 baseline
                    print(
                        f"⚠️ BUYUP column not found; falling back to {score_col} but enforcing BULL baseline floor=58.0")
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

            # --- PER-LOOP CORRELATION BOOSTING (EWMC) ---
            try:
                candidates = apply_ewmc_boosts(candidates, port_df, price_csv=OHLCV_CSV, boost_pct=0.20)
                
                # diagnostic print
                try:
                    print("🔗 EWMC boosts applied (sample):")
                    if 'Corr_Boost' in candidates.columns:
                        print(candidates[['Symbol', 'Total_Score', 'Corr_Boost']].sort_values(by='Total_Score',
                                                                                              ascending=False).head(8))
                except Exception:
                    pass

            except Exception as e:
                print(f"⚠️ Correlation boost error (EWMC): {e}")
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

            # fallback per-symbol pypsx approach if pivot not usable
            if (not betas or not avg_vols) and top_buy_candidates.shape[0] > 0:
                for s in cand_syms:
                    if s in betas and s in avg_vols:
                        continue
                    try:
                        # Use pypsx to fetch historical data for beta calculation
                        ticker = pypsx.PSXTicker(s)
                        end_date = date.today()
                        start_date = end_date - timedelta(days=365)
                        
                        tdf = ticker.get_historical(
                            start_date=start_date.strftime('%Y-%m-%d'),
                            end_date=end_date.strftime('%Y-%m-%d'),
                            show_progress=False
                        )
                        
                        if tdf is None or tdf.empty:
                            betas[s] = 0.0
                            avg_vols[s] = 0
                            continue
                        
                        # Normalize columns
                        tdf.columns = [c.upper() for c in tdf.columns]
                        close_col = 'CLOSE' if 'CLOSE' in tdf.columns else 'Close'
                        
                        if close_col not in tdf.columns:
                            betas[s] = 0.0
                            avg_vols[s] = 0
                            continue
                        
                        # For PSX, use the stock's returns variance as simpler beta proxy
                        # (True beta requires index returns which may not be available)
                        sret = tdf[close_col].pct_change().dropna()
                        if len(sret) >= 21:
                            # Use volatility as beta proxy (higher vol = higher beta)
                            beta_val = min(2.0, sret.std() * 15)  # Scale volatility to beta-like range
                        else:
                            beta_val = 0.0
                        
                        betas[s] = round(beta_val, 4)
                        
                        # Avg volume
                        vol_col = 'VOLUME' if 'VOLUME' in tdf.columns else 'Volume'
                        if vol_col in tdf.columns:
                            avg_vols[s] = int(tdf[vol_col].tail(20).mean())
                        else:
                            avg_vols[s] = 0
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
                    safe_sell(sym, sell_qty)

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
                    safe_sell(sym, sell_qty)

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

                        safe_sell(sym, qty)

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

        ## === MICRO POSITION TRIMMER + BANKING ===
        try:
            positions = api.get_all_positions()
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
            # FIX: Use actual cash from api, not MAX_BUDGET - used
            try:
                avail = max(0.0, float(api.cash))
            except:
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
                                         int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT) * 1.0))
                else:  # PAUSE (or unknown)
                    KELLY_ALPHA = 0.0
                    RISK_PER_TRADE_PCT = 0.0
                    MAX_PER_TRADE = 0
                    # Set MIN_BUY_AMOUNT to default to allow resuming later without massive threshold
                    MIN_BUY_AMOUNT = int(globals().get('MIN_BUY_AMOUNT', DEFAULT_MIN_BUY_AMOUNT))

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
                    if per_stock_shares_cap <= 0 or (planned_order_value < local_MIN_BUY and local_MAX_PER_TRADE > 0):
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
                    alloc_kelly = kelly_f * equity if kelly_f > 0 else alloc_score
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
                    
                    # -------------------------------------------------------------------------------
                    # SIMPLIFIED STRICT ALLOCATION LOGIC (Fractional Support)
                    # -------------------------------------------------------------------------------
                    
                    # 1. Determine local constraints
                    local_MIN = float(globals().get('MIN_BUY_AMOUNT', 50000))
                    local_MAX = float(globals().get('MAX_PER_TRADE', 300000))
                    local_MAX_SHARES = float(globals().get('MAX_SHARES_PER_STOCK', 50000))  # STRICT SHARE LIMIT
                    local_MAX_BUDGET = float(globals().get('MAX_BUDGET', 1000000))  # STRICT BUDGET LIMIT
                    
                    # 2. REVISED ALLOCATION: Start with equal distribution of available cash
                    # Goal: Buy each qualified stock with MIN_BUY_AMOUNT, or distribute cash evenly
                    num_candidates = len(top_buy_candidates) if len(top_buy_candidates) > 0 else 1
                    equal_share = avail / num_candidates
                    
                    # Target is the smaller of: equal share, alloc-based, or MIN_BUY_AMOUNT
                    # User wants MIN_BUY_AMOUNT per stock if possible
                    target_dollars = min(equal_share, local_MIN)  # Use MIN_BUY as preferred target
                    
                    # If we have more cash than MIN_BUY * candidates, distribute extra equally
                    if avail > local_MIN * num_candidates and equal_share > local_MIN:
                        target_dollars = equal_share  # Each stock gets an equal share
                    
                    # 3. Enforce Floor (MIN_BUY_AMOUNT) - bump up if too low
                    if target_dollars < local_MIN and avail >= local_MIN:
                        target_dollars = local_MIN
                        
                    # 4. Enforce Cap (MAX_PER_TRADE)
                    if target_dollars > local_MAX:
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
                    
                    # NOTE: We already checked `target_dollars > avail` above (line 6032).
                    # The old check `used + order > MAX_BUDGET` was incorrect because `used` is
                    # already-spent money (cost of existing positions), not relevant for new buys.
                    # The proper constraint is `order <= avail` which we've already verified.
                        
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
                    
                    # Verify order value doesn't exceed available cash
                    final_order_value = final_qty * price
                    if final_order_value > avail:
                        # Try to reduce to what we can afford
                        if avail >= local_MIN and price > 0:
                            final_qty = round(avail / price, 4)
                            final_order_value = final_qty * price
                            print(f"  [BUDGET] adjusting {sym} to available cash: {final_qty:.4f} shares (${final_order_value:.2f})")
                        else:
                            print(f"  🚫 Final check: Skipping {sym}: order ${final_order_value:.2f} > avail ${avail:.2f}")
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
                        # PSX only supports whole shares - no fractional trading
                        if final_qty >= 1:
                            qty_int = int(final_qty)
                            api.submit_order(symbol=sym, side='buy', type='market', qty=qty_int)
                            used_cost = qty_int * price
                            reason = f"Top10 Score={row['Total_Score']} (whole)"
                            qty_submitted = float(qty_int)
                        else:
                            # For PSX, we can't do fractional - skip or buy 1 share
                            if price <= avail:
                                qty_int = 1
                                api.submit_order(symbol=sym, side='buy', type='market', qty=qty_int)
                                used_cost = qty_int * price
                                reason = f"Top10 Score={row['Total_Score']} (min 1 share)"
                                qty_submitted = 1.0
                            else:
                                print(f"  → Skipping {sym}: cannot afford 1 share at Rs.{price:.2f}")
                                continue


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
                        # FIX: Use actual cash from api after buy
                        try:
                            avail = max(0.0, float(api.cash) - used_cost)
                        except:
                            avail = max(0.0, avail - used_cost)
                        if avail < 1.0:
                            break

                    except Exception as e:
                        print(f"❌ Buy error {sym}: {e}")
                        continue

                        # === BUY loop above this...

        # === UPDATE DASHBOARD AND SAVE STATE ===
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

        # Update dashboard with live prices after all buy/sell logic
        api.update_dashboard(dashboard_handle)
        api.save_state()
        
        print(f"\U0001F6CC Sleeping for {SLEEP_MINUTES} minute(s)...")
        time.sleep(SLEEP_MINUTES * 60)

    except KeyboardInterrupt:
        print("\U0001F6D1 Interrupted by user. Exiting loop.")
        break

    except Exception as e:
        print(f"❗ Error in loop: {e}")
        time.sleep(60)



