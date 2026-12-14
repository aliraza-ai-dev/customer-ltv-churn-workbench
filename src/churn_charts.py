import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_monthly_billed_and_churn(trend_df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot monthly total billed revenue and churn rate (%) over time."""
    labels = trend_df["billing_month"].dt.strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(labels, trend_df["total_billed"], alpha=0.45, color="#2563EB", width=0.5, label="Total Billed ($)")
    ax2 = ax.twinx()
    ax2.plot(labels, trend_df["churn_rate"] * 100.0, marker="o", linewidth=2.2, color="#DC2626", label="Churn Rate (%)")
    ax.set_title("Monthly Billed Revenue & Churn Rate (%)")
    ax.set_xlabel("Billing Month")
    ax.set_ylabel("Total Billed ($)")
    ax2.set_ylabel("Churn Rate (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig, ax


def plot_contract_scenario_risk_ltv(contract_df: pd.DataFrame, shocks: list[dict]) -> tuple[plt.Figure, plt.Axes]:
    """Compare LTV at risk ($) across contract types under retention shock scenarios."""
    cols = ["ltv_at_risk_" + sc["scenario_name"].lower().replace(" ", "_").replace("+", "and") for sc in shocks]
    avail = [c for c in cols if c in contract_df.columns]
    melted = contract_df.melt(id_vars="contract_type", value_vars=avail, var_name="scenario", value_name="risk_ltv")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=melted, x="contract_type", y="risk_ltv", hue="scenario", palette="Set2", ax=ax)
    ax.set_title("LTV at Risk ($) by Contract Type & Scenario")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("LTV at Risk ($)")
    ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    return fig, ax


def plot_ltv_by_contract_box(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Show estimated LTV distribution across contract types."""
    order = ["Month-to-Month", "1-Year", "2-Year"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.boxplot(
        data=df,
        x="contract_type",
        y="estimated_ltv_usd",
        hue="contract_type",
        order=order,
        hue_order=order,
        palette="pastel",
        legend=False,
        ax=ax,
    )
    ax.set_title("Estimated LTV ($) Distribution by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Estimated LTV ($)")
    ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    return fig, ax


def plot_satisfaction_vs_arpu(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot satisfaction score against monthly billed spend colored by churned flag."""
    sample = df.sample(min(len(df), 500), random_state=909)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.scatterplot(
        data=sample,
        x="satisfaction_score",
        y="billed_usd",
        hue="churned_flag",
        alpha=0.72,
        palette="coolwarm",
        ax=ax,
    )
    ax.axvline(5.5, color="#DC2626", linestyle="--", linewidth=1.2, label="Low Sat (5.5)")
    ax.set_title("Satisfaction Score vs. Monthly Billed ($)")
    ax.set_xlabel("Satisfaction Score (0-10)")
    ax.set_ylabel("Monthly Billed ($)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig, ax


def plot_cohort_contract_heatmap(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot heatmap of churn rate across tenure cohorts and contract types."""
    piv = pd.pivot_table(df, values="churned_flag", index="tenure_cohort", columns="contract_type", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.4, ax=ax)
    ax.set_title("Churn Rate: Tenure Cohort vs. Contract")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Tenure Cohort")
    plt.tight_layout()
    return fig, ax


def plot_payment_arpu_bar(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot average monthly billed spend by payment method and churn status."""
    grp = df.groupby(["payment_method", "churned_flag"], as_index=False)["billed_usd"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=grp, x="payment_method", y="billed_usd", hue="churned_flag", palette="viridis", ax=ax)
    ax.set_title("Avg Billed ($) by Payment Method & Churn")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Avg Billed ($)")
    ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    return fig, ax