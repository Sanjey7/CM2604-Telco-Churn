
# CM2604 - Telco Customer Churn Prediction

## Project Overview

This project was developed for the CM2604 Machine Learning coursework.

The objective is to predict whether a telecommunications customer will churn using supervised machine learning.

## Dataset

Dataset: Telco Customer Churn

Source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains 7,043 customer records and 21 original columns.

Target variable: Churn (Yes / No)

## Machine Learning Algorithms

Three classification algorithms were implemented:

- K-Nearest Neighbors (KNN)
- Logistic Regression
- Random Forest

## Data Preprocessing

The preprocessing process includes:

- Checking missing values and duplicate customer IDs
- Converting TotalCharges to numeric values
- Handling missing TotalCharges for zero-tenure customers
- One-hot encoding categorical variables
- Standardizing numerical features
- Stratified 80/20 train-test splitting

## Model Training and Evaluation

The models were trained using scikit-learn.

Both baseline and hyperparameter-tuned settings were evaluated.

GridSearchCV with five-fold stratified cross-validation was used for hyperparameter tuning.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix

## Results

Logistic Regression achieved the highest baseline F1 score (0.6040).

After tuning, Random Forest achieved the highest test F1 score (0.6255) and the highest cross-validation F1 score (0.6337).

The tuned Logistic Regression achieved the highest recall (0.7861).

## AI Ethics

Model performance was examined across gender and senior citizen groups using recall and false positive rate.

## Running the Project

Install Python and the required libraries:

    python -m pip install -r requirements.txt

Download the dataset and place the original CSV file inside the data folder.

Run the additional EDA:

    python extra_eda.py

Run the complete ML workflow:

    python main.py

Generated results and visualizations are saved in the outputs folder.

## Project Files

- main.py - Main machine learning implementation
- extra_eda.py - Additional exploratory data analysis
- requirements.txt - Python dependencies
- outputs/ - Generated results and visualizations
- data/ - Local dataset directory (CSV excluded from Git)
