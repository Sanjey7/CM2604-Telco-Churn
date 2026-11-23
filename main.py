
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load the Telco Customer Churn dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display dataset size
print("Dataset Shape:")
print(df.shape)

# Display first five records
print("\nFirst 5 Customers:")
print(df.head())

# Display column names and data types
print("\nDataset Information:")
df.info()

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check customer churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Calculate percentage of customers who churned
churn_rate = (df["Churn"] == "Yes").mean() * 100

print("\nCustomer Churn Rate:")
print(round(churn_rate, 2), "%")




# Create a folder to save EDA results
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Graph 1: Customer Churn Distribution
churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(churn_counts.index, churn_counts.values,
        color=["seagreen", "tomato"])

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(output_dir / "churn_distribution.png")
plt.show()


# Graph 2: Customer Churn Rate by Contract Type
df["ChurnBinary"] = df["Churn"].map({"Yes": 1, "No": 0})

contract_churn = df.groupby("Contract")["ChurnBinary"].mean() * 100

print("\nChurn Rate by Contract Type:")
print(contract_churn.round(2))

plt.figure(figsize=(8, 5))
plt.bar(contract_churn.index, contract_churn.values,
        color="steelblue")

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.tight_layout()

plt.savefig(output_dir / "churn_by_contract.png")
plt.show()
