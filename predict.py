import joblib
import pandas as pd

# ==============================
# LOAD MODEL + FEATURES
# ==============================
bundle = joblib.load('output/salary_predictor.joblib')

model = bundle["model"]
feature_columns = bundle["features"]

# ==============================
# INPUT（只填你有的）
# ==============================
input_data = {
    "Age": 30,
    "Department": "IT",
    "Education": "Bachelor",
    "YearsExperience": 5
}

# ==============================
# AUTO FIX FEATURE MISMATCH
# ==============================
df = pd.DataFrame([input_data])

# 补齐缺失列
for col in feature_columns:
    if col not in df.columns:
        df[col] = None

# 保证顺序一致
df = df[feature_columns]

# ==============================
# PREDICT
# ==============================
prediction = model.predict(df)[0]

print("Predicted Salary:", prediction)