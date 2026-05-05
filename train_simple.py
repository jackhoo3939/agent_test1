import pandas as pd
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. LOAD DATA
df = pd.read_csv('data/HRDataset_v14.csv')

TARGET = 'Salary'
df = df.dropna(subset=[TARGET])

# 2. CALCULATE AGE AND YEARS OF EXPERIENCE
# Calculate Age from DOB
df['DOB'] = pd.to_datetime(df['DOB'], errors='coerce')
current_date = pd.to_datetime('2024-01-01')
df['Age'] = ((current_date - df['DOB']).dt.days / 365.25).astype(int)

# Calculate YearsExperience from DateofHire
df['DateofHire'] = pd.to_datetime(df['DateofHire'], errors='coerce')
df['YearsExperience'] = ((current_date - df['DateofHire']).dt.days / 365.25)

# 3. CREATE EDUCATION FEATURE
# Create a simple education mapping based on position level
def map_education(position):
    if pd.isna(position):
        return 'Bachelor'
    position = str(position).lower()
    if 'director' in position or 'vp' in position or 'president' in position:
        return 'Master'
    elif 'manager' in position or 'senior' in position or 'sr.' in position:
        return 'Master'
    elif 'analyst' in position or 'specialist' in position:
        return 'Bachelor'
    else:
        return 'Bachelor'

df['Education'] = df['Position'].apply(map_education)

# 4. SELECT FEATURES
features_to_use = ['Age', 'Department', 'Education', 'YearsExperience']
df_clean = df[features_to_use + [TARGET]].dropna()

X = df_clean[features_to_use]
y = df_clean[TARGET]

print(f"Dataset shape: {X.shape}")
print(f"Features: {features_to_use}")
print(f"\nSample data:")
print(X.head())

# 5. FEATURE TYPES
numeric_features = ['Age', 'YearsExperience']
categorical_features = ['Department', 'Education']

# 6. PIPELINE
numeric_transformer = Pipeline([
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42, max_depth=10))
])

# 7. TRAIN
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining model...")
model.fit(X_train, y_train)

# 8. EVALUATE
preds = model.predict(X_test)
print(f"\nModel Performance:")
print(f"MAE: ${mean_absolute_error(y_test, preds):,.2f}")
print(f"R2 Score: {r2_score(y_test, preds):.4f}")

# 9. TEST WITH SAMPLE DATA
sample_data = pd.DataFrame([{
    'Age': 35,
    'Department': 'IT',
    'Education': 'Master',
    'YearsExperience': 8.0
}])
sample_pred = model.predict(sample_data)[0]
print(f"\nSample prediction (Age=35, Dept=IT, Edu=Master, Exp=8): ${sample_pred:,.2f}")

# 10. SAVE MODEL
joblib.dump({
    "model": model,
    "features": features_to_use
}, 'output/salary_predictor.joblib')

print("\n✅ Model saved to output/salary_predictor.joblib")
print(f"Features: {features_to_use}")
