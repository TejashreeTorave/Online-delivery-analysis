import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# --- 1. Load Data and Full Preprocessing ---
df = pd.read_csv("Dataset .csv")
df['Cuisines'].fillna('Unknown', inplace=True) # Handle missing values

# Convert binary features to 1/0
binary_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# Feature Engineering: One-Hot Encoding for Top 10 Cuisines
cuisine_list = df['Cuisines'].str.split(', ').explode()
top_10_cuisines = cuisine_list.value_counts().head(10).index.tolist()

for cuisine in top_10_cuisines:
    col_name = f'Cuisine_{cuisine.replace(" ", "_")}'
    df[col_name] = df['Cuisines'].apply(lambda x: 1 if cuisine in x else 0)

# 2. Filter out unrated restaurants (Aggregate rating = 0.0)
df_rated = df[df['Aggregate rating'] > 0.0].copy()

# 3. Define the comprehensive feature set (X)
# Features: Votes, Price range, and all 10 new Cuisine features
cuisine_cols = [col for col in df_rated.columns if col.startswith('Cuisine_')]
feature_cols = ['Votes', 'Price range'] + cuisine_cols

X = df_rated[feature_cols]
y = df_rated['Aggregate rating']

# 4. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train the Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 6. Evaluate the model
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("--- FINAL TASK OUTPUT: COMPREHENSIVE REGRESSION MODELING ---")
print(f"Features Used: {len(feature_cols)} features (Votes, Price range, and Top 10 Cuisines)")
print(f"Total rows used for training: {len(df_rated)}")

print("\n**Model Performance Metrics (Comprehensive Model):**")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R²): {r2:.4f}")

print("\n**Feature Importance (Top 5):**")
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
print(importance.to_markdown(floatfmt=".4f"))