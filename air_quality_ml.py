# ============================================
# Air Quality Monitoring and Prediction
# Machine Learning Code
# ============================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import joblib

# --------------------------------------------
# 2. Load Dataset
# --------------------------------------------
df = pd.read_csv("city_day.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)
print(df.head())

# --------------------------------------------
# 3. Data Cleaning
# --------------------------------------------

# Drop columns with too many missing values
df = df.drop(columns=['Benzene', 'Toluene', 'Xylene'])

# Fill missing numerical values with column mean
df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# --------------------------------------------
# 4. Feature Selection
# --------------------------------------------

X = df[['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'NH3']]
y = df['AQI']

print("\nSelected Features:", X.columns.tolist())
print("Target Variable: AQI")

# --------------------------------------------
# 5. Train-Test Split
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# --------------------------------------------
# 6. Model Training (Random Forest Regressor)
# --------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed")

# --------------------------------------------
# 7. Model Prediction
# --------------------------------------------

y_pred = model.predict(X_test)

# --------------------------------------------
# 8. Model Evaluation
# --------------------------------------------

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("RMSE:", rmse)
print("R2 Score:", r2)

# --------------------------------------------
# 9. Save the Model
# --------------------------------------------

joblib.dump(model, "air_quality_model.pkl")
print("\nModel saved as air_quality_model.pkl")

# --------------------------------------------
# 10. Predict AQI for New Input Data
# --------------------------------------------

new_data = pd.DataFrame({
    'PM2.5': [120],
    'PM10': [250],
    'NO2': [60],
    'SO2': [20],
    'CO': [1.2],
    'O3': [40],
    'NH3': [30]
})

predicted_aqi = model.predict(new_data)

print("\nPredicted AQI for new data:", predicted_aqi[0])

# --------------------------------------------
# 11. Save Prediction Result
# --------------------------------------------

prediction_df = new_data.copy()
prediction_df['Predicted_AQI'] = predicted_aqi

prediction_df.to_csv("prediction_results.csv", index=False)

print("\nPrediction results saved to prediction_results.csv")

# ============================================
# END OF MACHINE LEARNING CODE
# ============================================
