# ============================================================
# 🧠 Medical Disease Predictor (ML + Rule-Based Hybrid)
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import joblib
import os

# ============================================================
# Step 1: Load datasets
# ============================================================
print("📂 Reading: CBC, Cardio, and Diabetes datasets...")

cbc = pd.read_csv(r"C:\Users\vels7\OneDrive\Desktop\CBC data_for_meandeley_csv.csv")
cardio = pd.read_csv(r"C:\Users\vels7\OneDrive\Desktop\cardio_train (1).csv")
diabetes = pd.read_csv(r"C:\Users\vels7\OneDrive\Desktop\diabetes.csv")

# ============================================================
# Step 2: Combine datasets (simplified demo)
# ============================================================
data = pd.concat([cbc, cardio, diabetes], axis=1, join="inner")
print(f"✅ Combined Dataset Shape: {data.shape}")

# Step 3: Create dummy target label (for demo)
data["disease"] = "cardio"

# Step 4: Prepare features and labels
X = data.select_dtypes(include=["number"]).copy()
y = data["disease"]

feature_order = list(X.columns)

# Step 5: Define ML pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Step 6: Train/test split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
acc = accuracy_score(y_test, pipeline.predict(X_test))
print(f"🎯 Model trained successfully! Accuracy: {acc:.2f}")

# ============================================================
# Step 7: Save full model bundle
# ============================================================
bundle = {
    "pipeline": pipeline,
    "feature_order": list(X.columns)
}

os.makedirs("model", exist_ok=True)
joblib.dump(bundle, "model/health_model.pkl")
print("✅ Model bundle saved successfully to model/health_model.pkl")