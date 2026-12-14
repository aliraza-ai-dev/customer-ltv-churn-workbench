from pathlib import Path
from src.churn_metrics import summarize_churn_kpis
from src.churn_prep import (
    audit_and_merge_churn,
    clean_and_engineer_churn,
    load_churn_raw,
    prepare_churn_sources,
)


def test_churn_pipeline_end_to_end(tmp_path: Path):
    paths = prepare_churn_sources(tmp_path, seed=909)
    cust_raw, usg_raw, shocks = load_churn_raw(paths)
    merged, audit = audit_and_merge_churn(cust_raw, usg_raw)
    clean_df, audit = clean_and_engineer_churn(merged, shocks, audit)

    assert len(clean_df) > 0
    assert audit["remaining_nans"] == 0
    assert (clean_df["billed_usd"] >= 0).all()
    assert (clean_df["estimated_ltv_usd"] > 0).all()

    kpis = summarize_churn_kpis(clean_df, shocks, "Baseline Retention")
    assert kpis["unique_customers"] == 200