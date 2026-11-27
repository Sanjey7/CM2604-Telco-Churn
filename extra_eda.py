
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df.loc[
    df["TotalCharges"].isna() & (df["tenure"] == 0),
    "TotalCharges"
] = 0

df["ChurnBinary"] = df["Churn"].map({"No": 0, "Yes": 1})

# Descriptive statistics
print("\n--- DESCRIPTIVE STATISTICS ---")

statistics = df[
    ["tenure", "MonthlyCharges", "TotalCharges"]
].describe().round(2)

print(statistics)

statistics.to_csv(OUTPUT_DIR / "eda_statistics.csv")


# Churn rate by customer tenure
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 months",
        "13-24 months",
        "25-48 months",
        "49-72 months"
    ]
)

tenure_summary = df.groupby(
    "TenureGroup", observed=True
)["ChurnBinary"].agg(["mean", "count"])

tenure_summary["mean"] *= 100
tenure_summary.columns = ["Churn Rate (%)", "Customers"]

print("\n--- CHURN RATE BY TENURE ---")
print(tenure_summary.round(2))

tenure_summary.to_csv(
    OUTPUT_DIR / "tenure_churn_summary.csv"
)

fig, ax = plt.subplots(figsize=(9, 5))

tenure_summary["Churn Rate (%)"].plot(
    kind="bar",
    color="steelblue",
    ax=ax
)

ax.set_title("Customer Churn Rate by Tenure")
ax.set_xlabel("Customer Tenure")
ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis="x", rotation=0)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "tenure_churn.png",
    dpi=150
)
plt.close(fig)


# Monthly charges comparison
stayed = df.loc[
    df["Churn"] == "No", "MonthlyCharges"
]

churned = df.loc[
    df["Churn"] == "Yes", "MonthlyCharges"
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.boxplot(
    [stayed, churned],
    tick_labels=["Stayed", "Churned"]
)

ax.set_title("Monthly Charges by Churn Status")
ax.set_xlabel("Customer Status")
ax.set_ylabel("Monthly Charges")

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "monthly_charges_boxplot.png",
    dpi=150
)
plt.close(fig)

print("\nAdditional EDA completed successfully...")
