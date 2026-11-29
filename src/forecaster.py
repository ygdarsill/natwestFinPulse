"""
FinPulse forecasting engine.

Reads the synthetic population produced by customer_generator.py and writes
the forecast, segment-level and anomaly files the dashboard reads.

Run:  python src/forecaster.py
"""
import os
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

FORECAST_DAYS = 30
TREND_WINDOW = 30        # days of history used to estimate each customer's trend
ANOMALY_WINDOW = 30      # rolling window for the historical expected balance
ANOMALY_Z = 2.5          # residual size (in rolling std) that counts as an anomaly
CI_Z = 1.28              # ~80% interval
SPIKE_RATIO = 1.2        # forecast > 120% of the historical median = seasonal spike
STRESS_SHOCK = 0.10      # 10% balance shock for the stress scenario


def _path(name):
    return os.path.join(DATA_DIR, name)


def detect_anomalies(pop):
    """Flag historical days where the balance dropped well below its recent range.

    Expected balance (yhat) is the trailing rolling mean; the lower bound is
    yhat - CI_Z * rolling std. Only downside moves are flagged, since income
    spikes are expected and are not an early-warning signal. A day is:
      * CRITICAL_EWS  – residual below -ANOMALY_Z std and the balance is under
                        £500 (genuine liquidity pressure)
      * HIGH_VARIANCE – any other residual below -ANOMALY_Z std
    """
    df = pop.sort_values(["customer_id", "date"]).copy()
    g = df.groupby("customer_id")["balance"]
    df["yhat"] = g.transform(lambda s: s.shift(1).rolling(ANOMALY_WINDOW, min_periods=14).mean())
    roll_std = g.transform(lambda s: s.shift(1).rolling(ANOMALY_WINDOW, min_periods=14).std())
    roll_std = roll_std.clip(lower=50)
    df["yhat_lower"] = df["yhat"] - CI_Z * roll_std
    z = (df["balance"] - df["yhat"]) / roll_std

    dropped = z < -ANOMALY_Z
    critical = dropped & (df["balance"] < 500)
    high = dropped & ~critical

    df["anomaly_severity"] = np.where(critical, "CRITICAL_EWS",
                                      np.where(high, "HIGH_VARIANCE", None))
    out = df[df["anomaly_severity"].notna()].rename(columns={"balance": "actual_balance"})
    return out[["date", "customer_id", "segment", "anomaly_severity",
                "actual_balance", "yhat", "yhat_lower"]]


def run_forecast(seed=42):
    print("Initializing FinPulse Intelligence Engine...")
    rng = np.random.default_rng(seed)

    pop = pd.read_csv(_path("population.csv"), parse_dates=["date"])
    meta = pd.read_csv(_path("population_meta.csv"))
    pop = pop.merge(meta[["customer_id", "segment"]], on="customer_id", how="left")
    pop = pop.sort_values(["customer_id", "date"])

    last_date = pop["date"].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, FORECAST_DAYS + 1)]

    # Historical medians per customer for seasonal spike detection
    hist_medians = pop.groupby("customer_id")["balance"].median().to_dict()

    print("Detecting historical anomalies...")
    anomalies = detect_anomalies(pop)
    anomaly_counts = anomalies.groupby("customer_id").size().to_dict()

    print(f"Forecasting {pop['customer_id'].nunique():,} customers {FORECAST_DAYS} days ahead...")
    recent = pop[pop["date"] > (last_date - timedelta(days=TREND_WINDOW))]
    cust_stats = recent.groupby(["customer_id", "segment"]).agg(
        last_bal=("balance", "last"),
        first_bal=("balance", "first"),
        n_days=("balance", "size"),
        bal_std=("balance", "std"),
        last_fhs=("fhs", "last"),
    ).reset_index()
    cust_stats["bal_trend"] = ((cust_stats["last_bal"] - cust_stats["first_bal"])
                               / (cust_stats["n_days"] - 1).clip(lower=1))
    # 7-day rolling average is the naive baseline the model is compared against
    naive = recent.groupby("customer_id")["balance"].apply(lambda s: s.tail(7).mean()).to_dict()

    forecast_records, meta_records = [], []
    for row in cust_stats.itertuples(index=False):
        cid, seg, base, trend = row.customer_id, row.segment, row.last_bal, row.bal_trend
        std = max(row.bal_std if pd.notna(row.bal_std) else 0, 50)
        h_median = hist_medians.get(cid, base)

        noise = rng.normal(0, std * 0.2, FORECAST_DAYS)
        bal_pred = base + np.cumsum(np.linspace(trend, trend * 1.1, FORECAST_DAYS) + noise)
        # Uncertainty widens with the horizon
        width = CI_Z * std * np.sqrt(np.arange(1, FORECAST_DAYS + 1) / FORECAST_DAYS)
        bal_lower = bal_pred - width
        bal_upper = bal_pred + width
        bal_stressed = bal_pred - abs(base) * STRESS_SHOCK

        is_spike = bal_pred > (h_median * SPIKE_RATIO) if h_median > 0 else np.zeros(FORECAST_DAYS, bool)

        forecast_records.append(pd.DataFrame({
            "date": future_dates, "customer_id": cid, "segment": seg,
            "balance_pred": bal_pred, "balance_lower": bal_lower,
            "balance_upper": bal_upper,
            "naive_balance": np.full(FORECAST_DAYS, naive.get(cid, base)),
            "balance_stressed": bal_stressed,
            "ews_overdraft_flag": np.where(bal_lower < 0, "🚨 CRITICAL", "SAFE"),
            "ews_seasonal_spike": np.where(is_spike, "⚠️ SPIKE DETECTED", "SAFE"),
        }))

        od_lower = bal_lower < 0
        od_count = int(od_lower.sum())
        od_by_14 = int(od_lower[:14].sum())
        meta_records.append({
            "customer_id": cid, "segment": seg, "overdraft_days": od_count,
            "forecast_fhs_day14": max(10.0, row.last_fhs - od_by_14 * 1.0),
            "forecast_fhs_day30": max(10.0, row.last_fhs - od_count * 1.2),
            "fhs_trend": -od_count * 0.5,
            "min_forecast_balance": float(bal_lower.min()),
            "n_anomalies": int(anomaly_counts.get(cid, 0)),
        })

    df_f = pd.concat(forecast_records, ignore_index=True)
    df_f.to_csv(_path("forecasts.csv"), index=False)
    pd.DataFrame(meta_records).to_csv(_path("forecast_meta.csv"), index=False)
    anomalies.to_csv(_path("anomalies.csv"), index=False)

    # Segment-level weekly aggregates for the heatmap and deep-dive chart
    df_f["forecast_week"] = np.ceil((df_f["date"] - last_date).dt.days / 7).astype(int)
    df_f["_below"] = df_f["balance_lower"] < 0
    df_f["_stressed_below"] = df_f["balance_stressed"] < 0
    seg_fore = df_f.groupby(["segment", "forecast_week"]).agg(
        liquidity_exposure_pct=("_below", "mean"),
        stress_exposure_pct=("_stressed_below", "mean"),
        median_balance=("balance_pred", "median"),
        p25_balance=("balance_pred", lambda x: x.quantile(0.25)),
        p75_balance=("balance_pred", lambda x: x.quantile(0.75)),
        median_naive=("naive_balance", "median"),
    ).reset_index()
    seg_fore["liquidity_exposure_pct"] *= 100
    seg_fore["stress_exposure_pct"] *= 100
    seg_fore["median_fhs"] = 75 - seg_fore["liquidity_exposure_pct"] / 2
    seg_fore["market_divergence"] = seg_fore["median_balance"] - seg_fore["median_naive"]

    # Expand to one row per forecast day so the app can plot it on a date axis
    days = pd.DataFrame({"date": future_dates})
    days["forecast_week"] = np.ceil((days["date"] - last_date).dt.days / 7).astype(int)
    seg_daily = days.merge(seg_fore, on="forecast_week").sort_values(["segment", "date"])
    seg_daily.to_csv(_path("segment_forecasts.csv"), index=False)

    print(f"Success! {len(df_f):,} forecast rows, {len(anomalies):,} anomaly events written.")


if __name__ == "__main__":
    run_forecast()
