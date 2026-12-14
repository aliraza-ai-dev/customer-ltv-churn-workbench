from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd


def prepare_churn_sources(data_dir: Path, seed: int = 909) -> dict[str, Path]:
    """Generate multi-source telecom/subscription data (CSV, SQLite, JSON) with messy anomalies."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    csv_path = data_dir / "customers_profile.csv"
    db_path = data_dir / "monthly_usage_billing.db"
    json_path = data_dir / "retention_shocks.json"

    n_customers = 200
    contracts = ["Month-to-Month", "1-Year", "2-Year"]
    payments = ["Auto-Pay Card", "Bank Transfer", "Manual Invoice"]
    regions = ["North Zone", "South Zone", "East Zone", "West Zone"]
    base_fees = {"Month-to-Month": 45.0, "1-Year": 38.0, "2-Year": 32.0}

    chosen_contracts = rng.choice(contracts, size=n_customers, p=[0.45, 0.35, 0.20])
    fees = np.array([round(base_fees[c] + float(rng.uniform(-5.0, 18.0)), 2) for c in chosen_contracts])

    customers = pd.DataFrame({
        "customer_id": [f"CUS-{i:04d}" for i in range(1, n_customers + 1)],
        "region": rng.choice(regions, size=n_customers, p=[0.30, 0.26, 0.24, 0.20]),
        "contract_type": chosen_contracts,
        "payment_method": rng.choice(payments, size=n_customers, p=[0.52, 0.28, 0.20]),
        "tenure_months": rng.integers(1, 61, size=n_customers),
        "base_monthly_fee": fees,
        "satisfaction_score": np.round(rng.normal(loc=7.2, scale=1.8, size=n_customers), 1),
    })

    # Inject messy rows in customer master CSV
    customers.loc[rng.choice(n_customers, size=12, replace=False), "satisfaction_score"] = np.nan
    customers.loc[rng.choice(n_customers, size=5, replace=False), "tenure_months"] = -2
    customers = pd.concat([customers, customers.iloc[[0, 19, 73, 125]]], ignore_index=True)
    customers.to_csv(csv_path, index=False)

    months = [
        "2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01",
        "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01",
        "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01",
    ]
    rows = []
    for _, crow in customers.drop_duplicates("customer_id").iterrows():
        fee = float(crow["base_monthly_fee"])
        sat_raw = crow["satisfaction_score"]
        low_sat = bool(pd.isna(sat_raw) or float(sat_raw) < 5.5)
        m2m = crow["contract_type"] == "Month-to-Month"
        base_gb = float(rng.uniform(15.0, 140.0))

        for m_idx, m_str in enumerate(months):
            gb_used = round(max(1.0, float(rng.normal(base_gb * (1.0 + 0.02 * m_idx), base_gb * 0.25))), 1)
            voice_mins = int(max(10, rng.normal(320.0, 110.0)))
            roaming = round(max(0.0, float(rng.exponential(scale=4.5))) if rng.random() < 0.35 else 0.0, 2)
            calls = int(rng.poisson(lam=2.4 if low_sat else 0.9))

            if rng.random() < 0.02:
                billed = -15.0
            elif rng.random() < 0.03:
                billed = np.nan
            else:
                overage = max(0.0, gb_used - 100.0) * 0.25
                billed = round(fee + overage + roaming, 2)

            churn_p = (0.11 if m2m else 0.03) + (0.07 if low_sat else 0.0) + (0.04 if calls >= 4 else 0.0)
            churned = int(rng.random() < min(0.55, churn_p))
            rows.append((crow["customer_id"], m_str, gb_used, voice_mins, roaming, calls, billed, churned))

    usage_df = pd.DataFrame(
        rows,
        columns=[
            "customer_id",
            "billing_month",
            "data_gb_used",
            "voice_mins",
            "roaming_charges_usd",
            "support_calls",
            "billed_usd",
            "churned_flag",
        ],
    )
    usage_df = pd.concat([usage_df, usage_df.iloc[[3, 41, 108, 312]]], ignore_index=True)

    with sqlite3.connect(db_path) as conn:
        usage_df.to_sql("monthly_usage_billing", conn, if_exists="replace", index=False)

    shocks = [
        {"scenario_name": "Baseline Retention", "churn_add": 0.00, "arpu_mult": 1.00},
        {"scenario_name": "Competitor Price War", "churn_add": 0.06, "arpu_mult": 0.88},
        {"scenario_name": "Network Outage + Tariff Hike", "churn_add": 0.14, "arpu_mult": 0.94},
    ]
    json_path.write_text(json.dumps(shocks, indent=2), encoding="utf-8")

    return {"csv": csv_path, "db": db_path, "json": json_path}


def load_churn_raw(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Load customer profile CSV, SQLite monthly usage/billing, and JSON retention shocks."""
    customers_raw = pd.read_csv(paths["csv"])
    with sqlite3.connect(paths["db"]) as conn:
        usage_raw = pd.read_sql("SELECT * FROM monthly_usage_billing", conn)
    shocks = json.loads(paths["json"].read_text(encoding="utf-8"))
    return customers_raw, usage_raw, shocks


def audit_and_merge_churn(customers_raw: pd.DataFrame, usage_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit raw issues across sources and merge monthly billing/usage with customer master data."""
    audit = {
        "customers_raw_rows": int(len(customers_raw)),
        "usage_raw_rows": int(len(usage_raw)),
        "customer_duplicates": int(customers_raw.duplicated().sum()),
        "usage_duplicates": int(usage_raw.duplicated().sum()),
        "invalid_tenure_months": int((customers_raw["tenure_months"] <= 0).sum()),
        "missing_satisfaction": int(customers_raw["satisfaction_score"].isna().sum()),
        "negative_billed_usd": int((usage_raw["billed_usd"] < 0).sum()),
        "missing_billed_usd": int(usage_raw["billed_usd"].isna().sum()),
    }

    cust_clean = customers_raw.drop_duplicates(subset=["customer_id"], keep="first").copy()
    usg_clean = usage_raw.drop_duplicates().copy()

    merged = pd.merge(usg_clean, cust_clean, on="customer_id", how="left")
    audit["merged_rows"] = int(len(merged))
    return merged, audit


def clean_and_engineer_churn(
    merged_df: pd.DataFrame,
    shocks: list[dict],
    audit: dict,
) -> tuple[pd.DataFrame, dict]:
    """Sanitize invalid/missing values and engineer LTV, rolling spikes, Z-scores & shock LTV at risk."""
    df = (
        merged_df.assign(
            billing_month=lambda d: pd.to_datetime(d["billing_month"]),
            tenure_months=lambda d: d["tenure_months"].where(d["tenure_months"] > 0, np.nan),
            satisfaction_score=lambda d: d["satisfaction_score"].clip(0.0, 10.0),
            billed_usd=lambda d: d["billed_usd"].where(d["billed_usd"] >= 0, np.nan),
            data_gb_used=lambda d: d["data_gb_used"].where(d["data_gb_used"] >= 0, np.nan),
        )
        .sort_values(["customer_id", "billing_month"])
        .reset_index(drop=True)
    )

    df["tenure_months"] = (
        df["tenure_months"]
        .fillna(df.groupby("contract_type")["tenure_months"].transform("median"))
        .fillna(12.0)
        .round(0)
    )
    df["satisfaction_score"] = (
        df["satisfaction_score"]
        .fillna(df.groupby("contract_type")["satisfaction_score"].transform("median"))
        .fillna(7.0)
        .round(1)
    )
    df["data_gb_used"] = (
        df["data_gb_used"]
        .fillna(df.groupby("customer_id")["data_gb_used"].transform("median"))
        .fillna(50.0)
        .round(1)
    )
    df["billed_usd"] = (
        df["billed_usd"]
        .fillna(df.groupby("customer_id")["billed_usd"].transform("median"))
        .fillna(df["base_monthly_fee"])
        .round(2)
    )

    g = df.groupby("customer_id")
    df["gb_3m_avg"] = g["data_gb_used"].transform(lambda s: s.rolling(3, min_periods=1).mean()).round(1)
    df["calls_3m_sum"] = g["support_calls"].transform(lambda s: s.rolling(3, min_periods=1).sum()).round(0)

    bill_mean = df["billed_usd"].mean()
    bill_std = df["billed_usd"].std() if df["billed_usd"].std() > 0 else 1.0

    # Gross margin ~68%, baseline monthly churn hazard anchored at >= 4% so LTV stays finite & realistic
    gross_margin_usd = df["billed_usd"] * 0.68
    base_hazard = np.where(df["contract_type"] == "Month-to-Month", 0.09, np.where(df["contract_type"] == "1-Year", 0.05, 0.04))

    df = df.assign(
        z_billed=((df["billed_usd"] - bill_mean) / bill_std).round(2),
        tenure_cohort=lambda d: pd.cut(
            d["tenure_months"],
            bins=[0, 12, 24, 36, 120],
            labels=["0-12m", "13-24m", "25-36m", "36m+"],
            include_lowest=True,
        ).astype(str),
        estimated_ltv_usd=lambda d: (gross_margin_usd / np.maximum(0.04, base_hazard)).round(2),
        high_churn_risk_flag=lambda d: ((d["satisfaction_score"] < 5.5) | (d["support_calls"] >= 4)).astype(int),
    )

    for sc in shocks:
        col_name = "ltv_at_risk_" + sc["scenario_name"].lower().replace(" ", "_").replace("+", "and")
        shocked_hazard = np.clip(base_hazard + sc["churn_add"] + np.where(df["high_churn_risk_flag"] == 1, 0.08, 0.0), 0.04, 0.85)
        shocked_ltv = (df["billed_usd"] * sc["arpu_mult"] * 0.68) / shocked_hazard
        df[col_name] = (shocked_ltv * np.clip(shocked_hazard * 1.5, 0.05, 0.95)).round(2)

    audit["clean_rows"] = int(len(df))
    audit["remaining_nans"] = int(df.isna().sum().sum())
    return df, audit