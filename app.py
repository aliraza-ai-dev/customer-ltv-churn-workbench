from pathlib import Path
import seaborn as sns
import streamlit as st
from src.churn_charts import (
    plot_cohort_contract_heatmap,
    plot_contract_scenario_risk_ltv,
    plot_ltv_by_contract_box,
    plot_monthly_billed_and_churn,
    plot_payment_arpu_bar,
    plot_satisfaction_vs_arpu,
)
from src.churn_metrics import (
    build_contract_summary,
    build_customer_watchlist,
    build_monthly_churn_trend,
    summarize_churn_kpis,
)
from src.churn_prep import (
    audit_and_merge_churn,
    clean_and_engineer_churn,
    load_churn_raw,
    prepare_churn_sources,
)

st.set_page_config(page_title="Customer LTV, Churn & Retention Workbench", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_churn_data():
    base_dir = Path(__file__).resolve().parent
    paths = prepare_churn_sources(base_dir / "data", seed=909)
    cust_raw, usg_raw, shocks = load_churn_raw(paths)
    merged, audit = audit_and_merge_churn(cust_raw, usg_raw)
    clean_df, audit = clean_and_engineer_churn(merged, shocks, audit)
    return clean_df, shocks, audit


df, shocks, audit = get_churn_data()

st.title("Telecom & Subscription Customer LTV, Churn & Retention Elasticity Workbench")
st.caption("Customer Retention & LTV Analytics • Multi-Source Data (CSV + SQLite + JSON)")

st.sidebar.header("Retention & Scenario Controls")
contracts = sorted(df["contract_type"].unique())
regions = sorted(df["region"].unique())
scenario_names = [sc["scenario_name"] for sc in shocks]

sel_contracts = st.sidebar.multiselect("Contract Type", contracts, default=contracts)
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
active_scenario = st.sidebar.selectbox("Retention Shock Scenario", scenario_names, index=0)
min_tenure = st.sidebar.slider("Watchlist Min Tenure (Months)", min_value=0, max_value=55, value=0, step=5)
only_high_risk = st.sidebar.checkbox("Only High Churn-Risk Rows", value=False)

sub = df[df["contract_type"].isin(sel_contracts) & df["region"].isin(sel_regions)]
if only_high_risk:
    sub = sub[sub["high_churn_risk_flag"] == 1]

if sub.empty:
    st.warning("No customer records match the selected filters.")
    st.stop()

kpis = summarize_churn_kpis(sub, shocks, active_scenario)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Avg ARPU", f"${kpis['avg_arpu_usd']:,.2f}")
c2.metric("Avg Est. LTV", f"${kpis['avg_ltv_usd']:,.0f}")
c3.metric("Churn Rate", f"{kpis['churn_rate_pct']:.2f}%")
c4.metric("High-Risk Share", f"{kpis['high_risk_rate_pct']:.2f}%")
c5.metric(f"LTV at Risk ({active_scenario})", f"${kpis['active_ltv_at_risk']:,.0f}")

tab_ov, tab_vis, tab_tbl, tab_code = st.tabs([
    "Overview",
    "Visual Analytics (6 Charts)",
    "Retention Tables & Audit",
    "Source Code",
])

with tab_ov:
    st.subheader("Problem")
    st.write(
        "Subscription and telecom businesses lose high-value revenue when customers churn early due to low "
        "satisfaction, support friction, flexible contract terms, or competitive pricing pressure. Looking only "
        "at average billing hides which cohorts and contract segments carry the highest LTV at risk."
    )
    st.subheader("Solution")
    st.write(
        "This workbench combines customer profile CSV data, SQLite monthly usage/billing logs, and JSON shock "
        "scenarios, calculates ARPU, estimated LTV, rolling usage/call trends, Z-scores, and scenario LTV at risk, "
        "and provides interactive filters and customer watchlists."
    )
    st.subheader("Process")
    st.markdown(
        "- **1. Multi-Source Load & Audit (`src/churn_prep.py`):** Load customer CSV, SQLite billing/usage records, and JSON shock models; audit duplicates, invalid tenure, missing satisfaction, and negative/missing billing; deduplicate customers before merging.\n"
        "- **2. Clean & Engineer LTV & Churn Metrics:** Sanitize invalid entries, impute missing values, compute 3-month rolling usage/support spikes, Z-scores, tenure cohorts, estimated LTV, and scenario LTV at risk.\n"
        "- **3. Visualize, Rank & Inspect:** Explore 6 visual charts, contract shock tables, cohort-contract heatmaps, customer watchlists, audit JSON, and source code."
    )

with tab_vis:
    trend_df = build_monthly_churn_trend(sub)
    contract_df = build_contract_summary(sub, shocks)

    r1_l, r1_r = st.columns(2)
    with r1_l:
        fig, _ = plot_monthly_billed_and_churn(trend_df)
        st.pyplot(fig)
    with r1_r:
        fig, _ = plot_contract_scenario_risk_ltv(contract_df, shocks)
        st.pyplot(fig)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig, _ = plot_ltv_by_contract_box(sub)
        st.pyplot(fig)
    with r2_r:
        fig, _ = plot_satisfaction_vs_arpu(sub)
        st.pyplot(fig)

    r3_l, r3_r = st.columns(2)
    with r3_l:
        fig, _ = plot_cohort_contract_heatmap(sub)
        st.pyplot(fig)
    with r3_r:
        fig, _ = plot_payment_arpu_bar(sub)
        st.pyplot(fig)

with tab_tbl:
    st.subheader("Contract Segment Summary & Shock LTV at Risk")
    st.dataframe(build_contract_summary(sub, shocks), use_container_width=True)

    st.subheader("Customer Churn & Support Watchlist")
    st.dataframe(build_customer_watchlist(sub, min_tenure=min_tenure), use_container_width=True)

    st.subheader("Data Quality Audit")
    st.json(audit)

with tab_code:
    selected_mod = st.selectbox(
        "Inspect module",
        ["src/churn_prep.py", "src/churn_metrics.py", "src/churn_charts.py"],
    )
    mod_path = Path(__file__).resolve().parent / selected_mod
    st.code(mod_path.read_text(encoding="utf-8"), language="python")