import pandas as pd
import numpy as np
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")

def run_forecast():
    print("Initializing FinPulse Intelligence Engine...")
    pop = pd.read_csv("data/population.csv", parse_dates=["date"])
    meta = pd.read_csv("data/population_meta.csv")
    pop = pop.merge(meta[["customer_id", "segment"]], on="customer_id", how="left")
    
    last_date = pop["date"].max()
    forecast_days = 42 
    future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_days + 1)]
    
    forecast_records, meta_records, anomaly_records = [], [], []
    
    # Calculate historical medians per customer for spike detection [cite: 15]
    hist_medians = pop.groupby("customer_id")["balance"].median().to_dict()

    print("Analyzing 1,000 customers for overdraft and seasonal spike risks...")
    cust_stats = pop[pop["date"] >= (last_date - timedelta(days=30))].groupby(["customer_id", "segment"]).agg(
        last_bal=("balance", "last"),
        bal_trend=("balance", lambda x: (x.iloc[-1] - x.iloc[0]) / 30),
        bal_std=("balance", "std"),
        last_fhs=("fhs", "last")
    ).reset_index()

    for _, row in cust_stats.iterrows():
        cid, seg, base, trend, std = row["customer_id"], row["segment"], row["last_bal"], row["bal_trend"], max(row["bal_std"], 50)
        h_median = hist_medians.get(cid, base)
        
        # Generate 30 days of forecast
        noise = np.random.normal(0, std * 0.2, 30)
        bal_pred = base + np.cumsum(np.linspace(trend, trend * 1.1, 30) + noise)
        bal_lower = bal_pred - (std * 1.5)
        
        # Logic: Flag spike if balance > 120% of historical median [cite: 37]
        is_spike = bal_pred > (h_median * 1.2)
        ews_spike = ["⚠️ SPIKE DETECTED" if s else "SAFE" for s in is_spike]
        ews_od = ["🚨 CRITICAL" if b < 0 else "SAFE" for b in bal_lower]
        
        df_f = pd.DataFrame({
            "date": future_dates[:30], "customer_id": cid, "segment": seg,
            "balance_pred": bal_pred, "balance_lower": bal_lower,
            "balance_upper": bal_pred + (std * 1.5), "naive_balance": np.full(30, base),
            "balance_stressed": bal_pred - (base * 0.1), "ews_overdraft_flag": ews_od,
            "ews_seasonal_spike": ews_spike
        })
        forecast_records.append(df_f)
        
        od_count = int(np.sum(bal_lower < 0))
        meta_records.append({
            "customer_id": cid, "segment": seg, "overdraft_days": od_count,
            "forecast_fhs_day14": max(10, row["last_fhs"] - (od_count * 0.5)),
            "forecast_fhs_day30": max(10, row["last_fhs"] - (od_count * 1.2)),
            "fhs_trend": -od_count * 0.5, "min_forecast_balance": min(bal_lower),
            "n_anomalies": 1 if od_count > 5 else 0
        })

    # Save outputs
    pd.concat(forecast_records).to_csv("data/forecasts.csv", index=False)
    pd.DataFrame(meta_records).to_csv("data/forecast_meta.csv", index=False)
    
    # Generate segment-level heatmap data [cite: 26, 284]
    df_f = pd.concat(forecast_records)
    df_f["forecast_week"] = np.ceil((df_f["date"] - last_date).dt.days / 7)
    seg_fore = df_f.groupby(["segment", "forecast_week"]).apply(
        lambda x: pd.Series({
            "liquidity_exposure_pct": (x["balance_lower"] < 0).mean() * 100,
            "stress_exposure_pct": (x["balance_stressed"] < 0).mean() * 100,
            "median_balance": x["balance_pred"].median(),
            "median_fhs": 75 - ((x["balance_lower"] < 0).mean() * 50),
            "p25_balance": x["balance_pred"].quantile(0.25),
            "p75_balance": x["balance_pred"].quantile(0.75),
            "median_naive": base
        })
    ).reset_index()
    
    # Map back to daily dates for app.py
    seg_daily = []
    for date in future_dates:
        wk = np.ceil((date - last_date).days / 7)
        d_row = seg_fore[seg_fore["forecast_week"] == wk].copy()
        d_row["date"] = date
        seg_daily.append(d_row)
    pd.concat(seg_daily).to_csv("data/segment_forecasts.csv", index=False)
    print("Success! Intelligence data generated.")

if __name__ == "__main__":
    run_forecast()