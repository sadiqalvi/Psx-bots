"""
ml_weight_optimizer_Psx2.0.py

Production version for Testing2.0/Psx2.0.py bot.
1. Reconstructs historical Market Regime.
2. Trains Random Forest models (Dynamic Scaling + Anti-Overfitting).
3. Updates PRODUCTION weights ('learned_weights_ml.json', 'learned_weights_buyup.json').
"""

import pandas as pd
import numpy as np
# import yfinance as yf  <-- REMOVED
import json
import os
import time
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRADES_LOG = os.path.join(BASE_DIR, 'Trade_Logs_2.0.csv')
IND_CSV = os.path.join(BASE_DIR, 'stock_indicators_volume.csv')

# PRODUCTION TARGETS
WEIGHTS_FILE_ML_TARGET = os.path.join(BASE_DIR, 'learned_weights_ml.json')
WEIGHTS_FILE_BUYUP_TARGET = os.path.join(BASE_DIR, 'learned_weights_buyup.json')

BLEND_RATIO = 0.30 
MIN_TRADES = 10     

# Map CSV Columns -> Weight Keys
FEATURE_MAP = {
    'RSI_14': 'RSI_Norm',
    'Mu_21d': 'Mu_Norm',
    'Gap_Up': 'Gap_Up',
    'StochRSI': 'StochRSI_Norm',
    'MACD_Diff': 'MACD_Norm',
    'MFI_14': 'MFI_Norm',
    'Log_Liquidity': 'Liquidity_Score',
    'OBV_Positive': 'OBV_Score',
    'ATR_14': 'ATR_Score',
    'BB_PctB': 'BB_PctB_Norm',
    'Sigma_21d': 'Sigma_Score',
    'Total_Score': 'Total_Score',
    'mu_score': 'Mu_Norm',       
    'sigma_score': 'Sigma_Score',
    # Default mappings for compatibility
    'C_SMA3_gt_SMA20': 'C_SMA3_gt_SMA20',
    'C_SMA20_gt_SMA50': 'C_SMA20_gt_SMA50',
    'C_Volume_gt_250k': 'C_Volume_gt_250k',
    'C_ATR_not_too_high': 'C_ATR_not_too_high',
    'C_RSI_Bullish': 'C_RSI_Bullish'
}

def get_historical_regimes_from_kmi30():
    kmi_path = os.path.join(BASE_DIR, 'kmi30_history.csv')
    print(f"⏳ [ML] Reading local KMI30 history from {kmi_path}...")
    try:
        if not os.path.exists(kmi_path):
             print(f"⚠️ [ML] {kmi_path} not found. Cannot reconstruct regimes.")
             return {}
             
        df = pd.read_csv(kmi_path)
        if 'Close' not in df.columns:
            print("⚠️ [ML] KMI30 CSV missing 'Close' column.")
            return {}
            
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        
        # Calculate Indicators
        df['EMA_9'] = df['Close'].ewm(span=9, adjust=False).mean()
        df['EMA_21'] = df['Close'].ewm(span=21, adjust=False).mean()
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        df['RSI'] = df['RSI'].fillna(50)

        regime_map = {}
        for _, row in df.iterrows():
            date_str = row['Date'].strftime('%Y-%m-%d')
            price = row['Close']
            ema9 = row['EMA_9']
            ema21 = row['EMA_21']
            rsi = row['RSI']
            
            score = 0
            if price > ema9: score += 20
            if ema9 > ema21: score += 20
            if rsi > 50: score += 15
            if rsi > 60: score += 15
            
            if score >= 65: regime = "STRONG_BULL"
            elif score >= 50: regime = "WEAK_BULL"
            elif score >= 35: regime = "NEUTRAL"
            else: regime = "BEAR"
            regime_map[date_str] = regime
            
        print(f"✅ [ML] Reconstructed market regime from KMI30 ({len(regime_map)} days).")
        return regime_map
    except Exception as e:
        print(f"⚠️ [ML] Failed to reconstruct regimes from KMI30: {e}")
        return {}

def train_and_blend(trade_data, current_weights, label="General"):
    if len(trade_data) < MIN_TRADES:
        print(f"   ℹ️ [{label}] Not enough trades ({len(trade_data)}/{MIN_TRADES}). Skipping.")
        return current_weights

    valid_features = [col for col in FEATURE_MAP.keys() if col in trade_data.columns]
    if not valid_features: return current_weights

    X = trade_data[valid_features].fillna(0)
    y = trade_data['Spread'].fillna(0)

    model = RandomForestRegressor(
        n_estimators=100, 
        max_depth=3,          
        min_samples_leaf=3,   
        max_features='sqrt',
        random_state=42
    )
    model.fit(X, y)
    
    score = model.score(X, y) 
    print(f"   🎯 [{label}] Model Accuracy (R²): {score:.4f}")

    importances = dict(zip(valid_features, model.feature_importances_))
    total_existing_mass = sum(current_weights.values())
    if total_existing_mass < 10: total_existing_mass = 100.0 
    
    print(f"   ⚖️ [{label}] Scale Detected: Total Weight Mass = {total_existing_mass:.1f}")

    new_weights = current_weights.copy()
    print(f"   📊 [{label}] Optimization Results (Blend: {BLEND_RATIO*100}%):")

    for csv_col, imp_score in importances.items():
        weight_key = FEATURE_MAP[csv_col]
        ml_suggested = imp_score * total_existing_mass
        old_weight = float(new_weights.get(weight_key, 0.0))
        final_weight = (old_weight * (1 - BLEND_RATIO)) + (ml_suggested * BLEND_RATIO)
        final_weight = max(0.5, min(50.0, final_weight)) 
        new_weights[weight_key] = round(final_weight, 3)
        if abs(final_weight - old_weight) > 0.5:
            print(f"      🔹 {weight_key.ljust(15)} | Old: {old_weight:.2f} -> New: {final_weight:.2f} (Imp: {imp_score:.2f})")

    return new_weights

def optimize_strategy_weights(w_ml, w_buyup, save_ml_path=None, save_buyup_path=None):
    if save_ml_path is None: save_ml_path = WEIGHTS_FILE_ML_TARGET
    if save_buyup_path is None: save_buyup_path = WEIGHTS_FILE_BUYUP_TARGET

    print("\n🧠 [ML Manager] Starting Dual-Regime Optimization (PRODUCTION)...")
    
    if not os.path.exists(TRADES_LOG) or not os.path.exists(IND_CSV):
        print(f"⚠️ Missing CSV files.")
        return w_ml, w_buyup

    trades = pd.read_csv(TRADES_LOG)
    inds = pd.read_csv(IND_CSV)
    
    valid_actions = ['SELL', 'STOP_SELL', 'TRIM', 'FORCE_SELL', 'TakeProfit1', 'TrailingStop', 'Early +7%', 'Early -7%', 'Stop -4%', 'SMA3<20']
    # Relaxed filtering logic to catch more trades (checks if string contains SELL or similar)
    trades = trades[trades['Action'].astype(str).str.contains('SELL|TRIM', case=False, regex=True)].copy()
    
    print(f"   📄 Loaded {len(trades)} Closed Trades.")

    trades['Date_Key'] = pd.to_datetime(trades['Time']).dt.strftime('%Y-%m-%d')
    full_data = pd.merge(trades, inds, left_on=['Symbol', 'Date_Key'], right_on=['Symbol', 'Date'], how='inner')
    
    if full_data.empty: return w_ml, w_buyup

    regime_history = get_historical_regimes_from_kmi30()
    full_data['Regime_At_Trade'] = full_data['Date_Key'].map(lambda d: regime_history.get(d, 'NEUTRAL'))
    
    bull_data = full_data[full_data['Regime_At_Trade'].isin(['STRONG_BULL', 'WEAK_BULL', 'BULL'])]
    bear_data = full_data[full_data['Regime_At_Trade'].isin(['BEAR', 'NEUTRAL', 'CRASH', 'Correction'])]
    
    print(f"   🔎 Data Split: {len(bull_data)} Bull Trades | {len(bear_data)} Bear/Neutral Trades")

    print("\n   --- Optimizing DEFENSIVE (ML) Weights ---")
    new_w_ml = train_and_blend(bear_data, w_ml, label="Defensive/ML")
    
    print("\n   --- Optimizing BULLISH (BuyUp) Weights ---")
    new_w_buyup = train_and_blend(bull_data, w_buyup, label="Bullish/BuyUp")

    try:
        with open(save_ml_path, 'w') as f: json.dump(new_w_ml, f, indent=2)
        with open(save_buyup_path, 'w') as f: json.dump(new_w_buyup, f, indent=2)
        print(f"✅ [ML Manager] Weights updated in: {save_ml_path} & {save_buyup_path}")
    except Exception as e:
        print(f"⚠️ Failed to save JSONs: {e}")

    return new_w_ml, new_w_buyup

if __name__ == "__main__":
    print("Test Runner for ml_weight_optimizer_Psx2.0")
    w_ml_path = WEIGHTS_FILE_ML_TARGET
    w_bu_path = WEIGHTS_FILE_BUYUP_TARGET
    default_w = {"RSI_Norm": 10.0, "Total_Score": 10.0}
    
    def safe_load(p):
        if os.path.exists(p):
            with open(p) as f: return json.load(f)
        return default_w.copy()

    optimize_strategy_weights(safe_load(w_ml_path), safe_load(w_bu_path))
