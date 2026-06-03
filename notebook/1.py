# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Data
df = pd.read_csv("dataset.csv")

# Basic Checks
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.shape)

# Features & Target
X = df.drop("target", axis=1)
y = df["target"]

# Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
from sklearn.metrics import r2_score

print("R2 Score:", r2_score(y_test, y_pred))