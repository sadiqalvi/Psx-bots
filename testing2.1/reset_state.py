import os
import json

def reset_file(filepath, content_type, header=None):
    try:
        if not os.path.exists(filepath):
            pass # Keep silent if not found, to imply "already clean" or "not created yet"

        with open(filepath, 'w', encoding='utf-8', newline='') as f:
            if content_type == 'csv' and header:
                f.write(header + '\n')
            elif content_type == 'json':
                f.write('{}')
            elif content_type == 'txt':
                f.write('0.0')
            elif content_type == 'empty':
                pass 
        
        print(f"✅ Cleared: {os.path.basename(filepath)}")

    except Exception as e:
        print(f"❌ Error resetting {filepath}: {e}")

# Define files and their reset configurations for Testing2.1
files_to_reset = {
    # CSVs with headers
    "portfolio_2.1.csv": {
        "type": "csv",
        "header": "Symbol,Qty,Buy_Price,Current_Price,Market_Value,Unrealized_Pct,Buy_Date,Trailing_Stop,Take_Target1,Take_Ratio1,Remaining_Qty,Highest_Price,Chosen_Strategy,Chosen_Score"
    },
    "position_manager_log.csv": {
        "type": "csv",
        "header": "Timestamp,Symbol,Action,Qty,Price,Value,Reason,Regime,Tier,Chosen_Strategy,Chosen_Score,Buy_Date,Buy_Price,Days_Held,Unrealized_Pct,ATR,Trailing_Stop,Order_ID,Fill_Status"
    },
    "Trade_Logs_2.1.csv": {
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
    "testing2.1_session.json": {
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

print("Starting Bot State Reset (Testing2.1)...")
cwd = os.getcwd()
print(f"Working Directory: {cwd}")

for filename, config in files_to_reset.items():
    filepath = os.path.join(cwd, filename)
    reset_file(filepath, config['type'], config.get('header'))

print("Reset Complete.")
