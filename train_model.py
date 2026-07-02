import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Reproducibility
np.random.seed(42)

# Generate synthetic dataset
num_samples = 2000  # More samples improves training
previous_grades = np.random.uniform(50, 100, num_samples)
attendance = np.random.uniform(60, 100, num_samples)
mid_marks = np.random.uniform(0, 30, num_samples)
mid_marks_normalized = (mid_marks / 30) * 100
study_hours = np.random.uniform(1, 10, num_samples)
stress_level = np.random.uniform(1, 10, num_samples)
sleep_hours = np.random.uniform(4, 10, num_samples)

# Final grade formula (realistic weights)
final_grade = (
    0.35 * previous_grades +
    0.25 * attendance +
    0.2* mid_marks_normalized +
    0.15 * (study_hours * 10) -
    0.08 * (stress_level * 5) +
    0.12 * (sleep_hours * 10) +
    np.random.normal(0, 2, num_samples)
)
final_grade = np.clip(final_grade, 0, 100)

# Features & target
X = np.column_stack((previous_grades, attendance, mid_marks_normalized, study_hours, stress_level, sleep_hours))
y = final_grade

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"✅ Model Trained | MSE: {mse:.2f}, R²: {r2:.3f}")

# Save model
joblib.dump(model, "student_final_grade_model.pkl")
print("💾 Model saved as student_final_grade_model.pkl")
