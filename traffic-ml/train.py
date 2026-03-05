# train.py
# -------------------------
# Traffic Prediction Model Training Script
# -------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

# -------------------------
# 1. Load Dataset
# -------------------------

DATA_FILE = "indian_smart_traffic_dataset_pro.csv"

if not os.path.exists(DATA_FILE):
    print(f"❌ Dataset not found: {DATA_FILE}")
    exit()

data = pd.read_csv(DATA_FILE)
print("✅ Dataset loaded successfully")
print(data.head())

# -------------------------
# 2. Handle Timestamp
# -------------------------

data["Timestamp"] = pd.to_datetime(data["Timestamp"])

data["Hour"] = data["Timestamp"].dt.hour
data["Day"] = data["Timestamp"].dt.day
data["Month"] = data["Timestamp"].dt.month

data.drop(columns=["Timestamp"], inplace=True)
print("✅ Timestamp converted")

# -------------------------
# 3. Handle Categorical Columns
# -------------------------

# Automatically encode all text columns
data = pd.get_dummies(data, drop_first=True)

print("✅ Categorical columns encoded")

# -------------------------
# 4. Split Features & Target
# -------------------------

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

print("✅ Features and target separated")

# -------------------------
# 5. Train-Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("✅ Data split")

# -------------------------
# 6. Train Model
# -------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
print("✅ Model trained")

# -------------------------
# 7. Evaluate
# -------------------------

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print(f"📊 Mean Squared Error: {mse}")

# -------------------------
# 8. Save Model
# -------------------------

joblib.dump(model, "traffic_model.pkl")
print("✅ Model saved as traffic_model.pkl")
print("🎉 TRAINING COMPLETED SUCCESSFULLY")