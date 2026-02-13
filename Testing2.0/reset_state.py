import os
import json

def reset_file(filepath, content_type, header=None):
    """
    Resets a file based on its content type.
    - 'csv': writes header if provided, else empty.
    - 'json': writes '{}'.
    - 'txt': writes '0.0'.
    - 'empty': clears content completely.
    """
    try:
        if not os.path.exists(filepath):
            print(f"⚠️ Not Found: {filepath}")
            # If not found, we refrain from creating it to avoid errors if the bot doesn't expect it?
            # Actually, user wants to "clean out". If file is gone, it's effectively clean.
            # But if we want to ensure "start from scratch", creating empty files with headers 
            # might be safer if the bot crashes on missing files.
            # However, for now, let's just create it if we are resetting it.
            # print(f"   Creating new...")
            pass

        with open(filepath, 'w', encoding='utf-8', newline='') as f:
            if content_type == 'csv' and header:
                f.write(header + '\n')
            elif content_type == 'json':
                f.write('{}')
            elif content_type == 'txt':
                f.write('0.0')
            elif content_type == 'empty':
                pass # Just open in 'w' mode clears it
        
        print(f"✅ Cleared: {filepath}")

    except Exception as e:
        print(f"❌ Error resetting {filepath}: {e}")

# Define files and their reset configurations
files_to_reset = {
    # CSVs with headers
    "portfolio_volume.csv": {
        "type": "csv",
        "header": "Symbol,Buy_Date,Buy_Price,Qty,Trailing_Stop,Take_Target1,Take_Ratio1,Remaining_Qty,Highest_Price,Chosen_Strategy,Chosen_Score"
    },
    "position_manager_log.csv": {
        "type": "csv",
        "header": "Timestamp,Symbol,Action,Qty,Price,Value,Reason,Regime,Tier,Chosen_Strategy,Chosen_Score,Buy_Date,Buy_Price,Days_Held,Unrealized_Pct,ATR,Trailing_Stop,Order_ID,Fill_Status"
    },
    "Trade_Logs.csv": {
        "type": "csv",
        "header": "Action,Symbol,Time,Price,Qty,Reason,Spread,Mu_21d,Sigma_21d,F_star,Alloc,Kelly_f"
    },
    "weekly_profit_log.csv": {
        "type": "csv",
        "header": "Date,Symbol,PnL"
    },
    "closed_positions.csv": {
        "type": "csv",
        "header": "Symbol,Buy_Date,Buy_Price,Qty,Trailing_Stop,Take_Target1,Take_Ratio1,Remaining_Qty,Highest_Price,Chosen_Strategy,Chosen_Score,Close_Date,Close_Price"
    },

    # Files to empty (no header or plain text)
    "weekly_pnl_log.csv": {
        "type": "empty"
    },

    # JSONs
    "regime_state.json": {
        "type": "json"
    },
    "testing_session.json": {
        "type": "json"
    },

    # TXTs (Values)
    "banked_cash.txt": {
        "type": "txt"
    },
    "equity_peak.txt": {
        "type": "txt"
    }
}

print("Starting Bot State Reset...")
print("-" * 30)

cwd = os.getcwd()
print(f"Working Directory: {cwd}")

for filename, config in files_to_reset.items():
    filepath = os.path.join(cwd, filename)
    reset_file(filepath, config['type'], config.get('header'))

print("-" * 30)
print("Reset Complete.")
