import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Load Datasets:
df_train = pd.read_csv("Data/customer_churn_dataset-training-master.csv")
df_test = pd.read_csv("Data/customer_churn_dataset-testing-master.csv")

print("Dataset Preview:")
print(df_train.head())

# Drop Rows Where the Target 'Churn' is Null:
df_train.dropna(subset=['Churn'], inplace=True)
df_test.dropna(subset=['Churn'], inplace=True)

# Define Features and Target:
X_train = df_train.drop(columns=['Churn'])
y_train = df_train['Churn']

X_test = df_test.drop(columns=['Churn'])
y_test = df_test['Churn']

# Drop Uncessary Columns:
X_train = X_train.drop(columns=['CustomerID'])
X_test = X_test.drop(columns=['CustomerID'])

# Drop Null Values:
numerical_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = ["Gender", "Subscription Type", "Contract Length"]

imputer_num = SimpleImputer(strategy='mean')
X_train[numerical_cols] = imputer_num.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = imputer_num.transform(X_test[numerical_cols])

imputer_cat = SimpleImputer(strategy='most_frequent')
X_train[categorical_cols] = imputer_cat.fit_transform(
    X_train[categorical_cols])
X_test[categorical_cols] = imputer_cat.transform(X_test[categorical_cols])

# Encode Categorical Columns:
label_encoder = LabelEncoder()
for cols in categorical_cols:
    X_train[cols] = label_encoder.fit_transform(X_train[cols])
    X_test[cols] = label_encoder.transform(X_test[cols])

# Scale Numerical Features:
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Train Models:
model1 = LogisticRegression(class_weight='balanced')
model1.fit(X_train, y_train)

model2 = RandomForestClassifier(class_weight='balanced', random_state=42)
model2.fit(X_train, y_train)


# Evaluate on Test Set:
y_pred1 = model1.predict(X_test)
print("Logistic Regression Model Evaluation:")
print("Accuracy score:", accuracy_score(y_test, y_pred1))
print("Classification report:", classification_report(y_test, y_pred1))

y_pred2 = model2.predict(X_test)
print("Random Forest Model Evaluation:")
print("Accuracy score:", accuracy_score(y_test, y_pred2))
print("Classification report:", classification_report(y_test, y_pred2))
