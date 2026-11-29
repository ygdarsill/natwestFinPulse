import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

# These MUST match the SEGMENTS array in app.py
SEGMENTS = [
    "stable_salaried", "stretched_salaried", "gig_worker", "freelancer",
    "young_professional", "near_retiree", "sme_seasonal", "sme_distressed"
]

def generate_synthetic_data(n_customers=1000, days=365):
    print("Generating bank-grade synthetic data for FinPulse...")
    os.makedirs(DATA_DIR, exist_ok=True)
    out = lambda name: os.path.join(DATA_DIR, name)
    np.random.seed(42)  # Lock for reproducibility
    
    end_date = datetime.now().date()
    dates = pd.date_range(end=end_date, periods=days, freq='D')
    
    meta_records = []
    pop_records = []
    
    for i in range(n_customers):
        cid = f"CUST-{str(i+1).zfill(4)}"
        seg = np.random.choice(SEGMENTS)
        
        # Base financial health profiles based on segment
        if "stable" in seg or "retiree" in seg:
            base_bal = np.random.uniform(3000, 10000)
            volatility = 50
            fhs_base = np.random.uniform(65, 95)
        elif "distressed" in seg or "stretched" in seg:
            base_bal = np.random.uniform(100, 1500)
            volatility = 100
            fhs_base = np.random.uniform(20, 45)
        else:
            base_bal = np.random.uniform(800, 4000)
            volatility = 150
            fhs_base = np.random.uniform(40, 75)
            
        # Simulate time series: daily spending, bi-weekly income, monthly rent
        daily_changes = np.random.normal(0, volatility, days)
        daily_changes[::14] += np.random.uniform(500, 2000)  # Income
        daily_changes[28::30] -= np.random.uniform(400, 1500) # Big bills
        
        balances = base_bal + np.cumsum(daily_changes)
        balances = np.clip(balances, -500, 50000) # Allow realistic overdrafts
        
        # Financial Health Score (FHS) random walk
        fhs_walk = fhs_base + np.cumsum(np.random.normal(0, 0.5, days))
        fhs_walk = np.clip(fhs_walk, 10, 100)
        
        # Derive app.py metrics
        runway = np.clip((balances / (np.abs(daily_changes) + 10)), 0, 180)
        velocity = np.clip(np.random.normal(1.0, 0.2, days), 0.5, 3.0)
        
        # Meta stats for population_meta.csv
        green_days = int(np.sum(fhs_walk >= 60))
        risk_tier = "Low" if np.mean(fhs_walk) > 65 else ("High" if np.mean(fhs_walk) < 35 else "Medium")
        
        meta_records.append({
            "customer_id": cid,
            "segment": seg,
            "risk_tier": risk_tier,
            "green_days": green_days
        })
        
        # Historical stats for population.csv
        df_cust = pd.DataFrame({
            "date": dates,
            "customer_id": cid,
            "balance": balances,
            "fhs": fhs_walk,
            "liquidity_runway": runway,
            "spend_velocity_ratio": velocity
        })
        pop_records.append(df_cust)
        
    print(f"Concatenating {n_customers * days:,} daily records...")
    df_pop = pd.concat(pop_records, ignore_index=True)
    df_meta = pd.DataFrame(meta_records)
    
    print("Calculating segment summaries...")
    df_pop["segment"] = df_pop["customer_id"].map(df_meta.set_index("customer_id")["segment"])
    df_seg = df_pop.groupby(["date", "segment"])["balance"].median().reset_index()
    df_seg.rename(columns={"balance": "median_balance"}, inplace=True)
    
    # --- 1. Save Core Historical Data ---
    df_pop.drop(columns=["segment"]).to_csv(out("population.csv"), index=False)
    df_meta.to_csv(out("population_meta.csv"), index=False)
    df_seg.to_csv(out("segment_summary.csv"), index=False)
    
    # --- 2. Scaffold Empty Forecast Files (Prevents app.py crash before Phase 3) ---
    pd.DataFrame(columns=["date", "customer_id", "segment", "balance_pred", "balance_lower", "balance_upper", "naive_balance", "balance_stressed", "ews_overdraft_flag", "ews_seasonal_spike"]).to_csv(out("forecasts.csv"), index=False)
    pd.DataFrame(columns=["date", "segment", "forecast_week", "liquidity_exposure_pct", "stress_exposure_pct", "median_fhs", "p25_balance", "p75_balance", "median_balance", "median_naive", "market_divergence"]).to_csv(out("segment_forecasts.csv"), index=False)
    pd.DataFrame(columns=["date", "customer_id", "segment", "anomaly_severity", "actual_balance", "yhat", "yhat_lower"]).to_csv(out("anomalies.csv"), index=False)
    pd.DataFrame(columns=["customer_id", "segment", "overdraft_days", "forecast_fhs_day14", "forecast_fhs_day30", "fhs_trend", "min_forecast_balance", "n_anomalies"]).to_csv(out("forecast_meta.csv"), index=False)
    
    print("Success! Data engine populated the 'data/' directory with all 7 required files.")
    print("Next step: python src/forecaster.py")


if __name__ == "__main__":
    generate_synthetic_data()
