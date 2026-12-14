import pandas as pd


def _sc_col(scenario_name: str) -> str:
    return "ltv_at_risk_" + scenario_name.lower().replace(" ", "_").replace("+", "and")


def summarize_churn_kpis(df: pd.DataFrame, shocks: list[dict], active_scenario: str) -> dict:
    """Compute ARPU, estimated LTV, churn rate, high-risk share, and scenario LTV at risk."""
    col = _sc_col(active_scenario)
    risk_ltv = float(df[col].sum()) if col in df.columns else 0.0

    return {
        "rows": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "avg_arpu_usd": round(float(df["billed_usd"].mean()), 2),
        "avg_ltv_usd": round(float(df["estimated_ltv_usd"].mean()), 2),
        "churn_rate_pct": round(float(df["churned_flag"].mean() * 100.0), 2),
        "high_risk_rate_pct": round(float(df["high_churn_risk_flag"].mean() * 100.0), 2),
        "active_ltv_at_risk": round(risk_ltv, 2),
    }


def build_contract_summary(df: pd.DataFrame, shocks: list[dict]) -> pd.DataFrame:
    """Summarize ARPU, LTV, satisfaction, churn rate, and scenario LTV at risk by contract type."""
    summary = (
        df.groupby("contract_type", as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            avg_arpu=("billed_usd", "mean"),
            avg_ltv=("estimated_ltv_usd", "mean"),
            avg_satisfaction=("satisfaction_score", "mean"),
            churn_rate=("churned_flag", "mean"),
            high_risk_rate=("high_churn_risk_flag", "mean"),
        )
        .sort_values("avg_ltv", ascending=False)
        .reset_index(drop=True)
    )

    for sc in shocks:
        col = _sc_col(sc["scenario_name"])
        if col in df.columns:
            sc_df = df.groupby("contract_type", as_index=False)[col].sum()
            summary = summary.merge(sc_df, on="contract_type", how="left")

    return summary.round({
        "avg_arpu": 2,
        "avg_ltv": 2,
        "avg_satisfaction": 2,
        "churn_rate": 4,
        "high_risk_rate": 4,
    })


def build_monthly_churn_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Build monthly ARPU, total billed revenue, churn rate, and 3-month rolling data usage."""
    return (
        df.groupby("billing_month", as_index=False)
        .agg(
            total_billed=("billed_usd", "sum"),
            avg_arpu=("billed_usd", "mean"),
            avg_3m_gb=("gb_3m_avg", "mean"),
            churn_rate=("churned_flag", "mean"),
        )
        .sort_values("billing_month")
        .reset_index(drop=True)
        .round({"total_billed": 2, "avg_arpu": 2, "avg_3m_gb": 1, "churn_rate": 4})
    )


def build_customer_watchlist(df: pd.DataFrame, min_tenure: int = 0) -> pd.DataFrame:
    """Rank customers by churn events, support call spikes, Z-score, and estimated LTV."""
    w = (
        df.groupby(["customer_id", "contract_type", "region", "payment_method"], as_index=False)
        .agg(
            tenure_months=("tenure_months", "first"),
            avg_arpu=("billed_usd", "mean"),
            z_billed=("z_billed", "mean"),
            avg_satisfaction=("satisfaction_score", "mean"),
            est_ltv=("estimated_ltv_usd", "mean"),
            total_calls=("support_calls", "sum"),
            churn_events=("churned_flag", "sum"),
        )
    )
    if min_tenure > 0:
        w = w[w["tenure_months"] >= min_tenure]
    return (
        w.sort_values(["churn_events", "total_calls", "est_ltv"], ascending=[False, False, False])
        .reset_index(drop=True)
        .round({"avg_arpu": 2, "z_billed": 2, "avg_satisfaction": 1, "est_ltv": 2})
    )