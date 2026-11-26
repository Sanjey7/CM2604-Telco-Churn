
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display dataset size
print("Dataset Shape:")
print(df.shape)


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



churn_rate = (df["Churn"] == "Yes").mean() * 100

print("\nCustomer Churn Rate:")
print(round(churn_rate, 2), "%")




# folder creating stuff to save EDA results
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





# Stage 2 - Data Quality Checks

print("\n--- DATA QUALITY CHECKS ---")

# Check for duplicate customer IDs
duplicates = df["customerID"].duplicated().sum()
print("Duplicate Customer IDs:", duplicates)

# Convert TotalCharges into numeric values
# Invalid or blank values become NaN
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values after conversion
print("\nMissing Values After Conversion:")
print(df.isnull().sum())

# Display records with missing TotalCharges
missing_total = df[df["TotalCharges"].isnull()]

print("\nCustomers with Missing TotalCharges:")
print(missing_total[["customerID", "tenure", "TotalCharges"]])



# Handle missing TotalCharges for new customers
df.loc[
    (df["TotalCharges"].isna()) & (df["tenure"] == 0),
    "TotalCharges"
] = 0

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)




# Stage 3 - Prepare the dataset for machine learning

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Separate input features and target
X = df.drop(columns=["customerID", "Churn", "ChurnBinary"])
y = df["Churn"].map({"No": 0, "Yes": 1})

print("\nNumber of Input Features:", X.shape[1])
print("Target Classes:", y.unique())

# Identify numerical and categorical features
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

print("\nNumerical Features:", numeric_features)
print("\nCategorical Features:", categorical_features)

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Prepare numerical features
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical features
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nTraining Dataset:", X_train.shape)
print("Testing Dataset:", X_test.shape)
print("\nTraining Churn Distribution:")
print(y_train.value_counts())

print("\nTesting Churn Distribution:")
print(y_test.value_counts())

print("\nPreprocessing pipeline prepared successfully!")







# Stage 4 - Baseline Machine Learning Models

from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

baseline_results = []

for name, classifier in models.items():

    print(f"\n--- Training {name} ---")

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    baseline_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


# Compare baseline model performance
results_df = pd.DataFrame(baseline_results)

print("\n--- BASELINE MODEL COMPARISON ---")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    output_dir / "baseline_results.csv",
    index=False
)

print("\nBaseline results saved successfully!")
    