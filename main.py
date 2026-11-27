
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
baseline_fitted_models = {}

for name, classifier in models.items():

    print(f"\n--- Training {name} ---")

    model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)
    baseline_fitted_models[name] = model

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








# Stage 5 - Hyperparameter Tuning

from sklearn.model_selection import GridSearchCV, StratifiedKFold
import json

param_grids = {
    "KNN": {
        "classifier__n_neighbors": [5, 11, 21],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2]
    },

    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"]
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 10],
        "classifier__min_samples_leaf": [1, 3],
        "classifier__class_weight": [None, "balanced"]
    }
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tuned_results = []
best_parameters = {}
tuned_fitted_models = {}

for name, classifier in models.items():

    print(f"\n--- Tuning {name} ---")

    tuning_pipeline = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", clone(classifier))
    ])

    grid_search = GridSearchCV(
        estimator=tuning_pipeline,
        param_grid=param_grids[name],
        scoring="f1",
        cv=cv,
        n_jobs=2,
        refit=True
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    tuned_fitted_models[name] = best_model

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("Best Cross-Validation F1:",
          round(grid_search.best_score_, 4))

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    tuned_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_prob),
        "CV F1": grid_search.best_score_
    })

    best_parameters[name] = grid_search.best_params_

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


# Save tuned model comparison
tuned_df = pd.DataFrame(tuned_results)

print("\n--- TUNED MODEL COMPARISON ---")
print(tuned_df.round(4).to_string(index=False))

tuned_df.to_csv(
    output_dir / "tuned_results.csv",
    index=False
)

with open(output_dir / "best_parameters.json", "w") as file:
    json.dump(best_parameters, file, indent=4)

# Combine baseline and tuned results
baseline_comparison = results_df.copy()
baseline_comparison["Setting"] = "Baseline"

tuned_comparison = tuned_df.drop(columns=["CV F1"]).copy()
tuned_comparison["Setting"] = "Tuned"

comparison_df = pd.concat(
    [baseline_comparison, tuned_comparison],
    ignore_index=True
)

comparison_df.to_csv(
    output_dir / "model_comparison.csv",
    index=False
)

print("\nBaseline vs Tuned Results:")
print(comparison_df.round(4).to_string(index=False))

print("\nHyperparameter tuning completed successfully!")




# Stage 6 - Model Evaluation Visualizations

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

all_fitted_models = {
    "Baseline": baseline_fitted_models,
    "Tuned": tuned_fitted_models
}

# Generate confusion matrices for all 6 model settings
for setting, fitted_models in all_fitted_models.items():

    for name, trained_model in fitted_models.items():

        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_estimator(
            trained_model,
            X_test,
            y_test,
            labels=[0, 1],
            display_labels=["Stayed", "Churned"],
            cmap="Blues",
            values_format="d",
            colorbar=False,
            ax=ax
        )

        ax.set_title(f"{name} - {setting} Confusion Matrix")
        fig.tight_layout()

        filename = (
            f"confusion_{name.lower().replace(' ', '_')}"
            f"_{setting.lower()}.png"
        )

        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

print("\nAll confusion matrices saved successfully!")


# ROC curves for baseline and tuned models
fig, ax = plt.subplots(figsize=(9, 7))

for setting, fitted_models in all_fitted_models.items():

    for name, trained_model in fitted_models.items():

        RocCurveDisplay.from_estimator(
            trained_model,
            X_test,
            y_test,
            ax=ax,
            name=f"{name} ({setting})"
        )

ax.plot(
    [0, 1], [0, 1],
    "k--",
    label="Random guessing"
)

ax.set_title("ROC Curves - Baseline vs Tuned Models")
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=8)

fig.tight_layout()
fig.savefig(output_dir / "roc_comparison.png", dpi=150)
plt.close(fig)

print("ROC comparison saved successfully!")


# Compare baseline and tuned F1 scores
f1_comparison = comparison_df.pivot(
    index="Model",
    columns="Setting",
    values="F1 Score"
)

f1_comparison = f1_comparison.reindex(
    list(models.keys())
)

f1_comparison = f1_comparison[["Baseline", "Tuned"]]

ax = f1_comparison.plot(
    kind="bar",
    figsize=(9, 5),
    color=["steelblue", "seagreen"]
)

ax.set_title("Baseline vs Tuned - F1 Score")
ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / "f1_comparison.png", dpi=150)
plt.close()

print("F1 score comparison saved successfully!")


# Compare baseline and tuned recall
recall_comparison = comparison_df.pivot(
    index="Model",
    columns="Setting",
    values="Recall"
)

recall_comparison = recall_comparison.reindex(
    list(models.keys())
)

recall_comparison = recall_comparison[["Baseline", "Tuned"]]

ax = recall_comparison.plot(
    kind="bar",
    figsize=(9, 5),
    color=["steelblue", "seagreen"]
)

ax.set_title("Baseline vs Tuned - Recall")
ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / "recall_comparison.png", dpi=150)
plt.close()

print("Recall comparison saved successfully!")
print("\nStage 6 evaluation visualizations completed!")




# Stage 7 - AI Ethics and Fairness Evaluation

# Select the tuned model with the highest cross-validation F1.
best_name = tuned_df.loc[tuned_df["CV F1"].idxmax(), "Model"]
best_model = tuned_fitted_models[best_name]

print("\n--- AI ETHICS AND FAIRNESS AUDIT ---")
print("Model selected using CV F1:", best_name)

# Predict churn for the test customers
fairness_predictions = pd.Series(
    best_model.predict(X_test),
    index=X_test.index
)

fairness_results = []

# Compare results across customer groups
for attribute in ["gender", "SeniorCitizen"]:

    for group in sorted(X_test[attribute].dropna().unique()):

        mask = X_test[attribute] == group

        actual = y_test.loc[mask]
        predicted = fairness_predictions.loc[mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        recall = tp / (tp + fn) if tp + fn else float("nan")
        false_positive_rate = (
            fp / (fp + tn) if fp + tn else float("nan")
        )

        fairness_results.append({
            "Attribute": attribute,
            "Group": str(group),
            "Customers": len(actual),
            "Actual Churners": int(tp + fn),
            "Recall": recall,
            "False Positive Rate": false_positive_rate
        })

fairness_df = pd.DataFrame(fairness_results)

print("\nFairness Evaluation Results:")
print(fairness_df.round(4).to_string(index=False))

fairness_df.to_csv(
    output_dir / "fairness_audit.csv",
    index=False
)

print("\nFairness audit saved successfully!")
