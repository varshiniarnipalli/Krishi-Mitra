import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings

# Optional: For LSTM model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

warnings.filterwarnings('ignore')

# --- Step 1: Mock Weather API Function ---
# In a real-world scenario, you would call a weather API.
# This function simulates that call to make the script runnable.
def get_weather_data(year, season, state):
    """
    Simulates fetching weather data from an API for a given year, season, and state.
    Returns a dictionary with average temperature, rainfall, and humidity.
    """
    # Simulate different weather patterns based on season
    if season.lower() == 'kharif':
        temp = np.random.uniform(25, 35)  # Hotter
        rainfall = np.random.uniform(300, 1000) # Wetter
        humidity = np.random.uniform(70, 95)
    elif season.lower() == 'rabi':
        temp = np.random.uniform(15, 25) # Cooler
        rainfall = np.random.uniform(50, 200) # Drier
        humidity = np.random.uniform(50, 75)
    else: # Summer/Zaid
        temp = np.random.uniform(30, 42) # Hottest
        rainfall = np.random.uniform(20, 100) # Driest
        humidity = np.random.uniform(30, 60)

    return {'temperature': temp, 'season_rainfall': rainfall, 'humidity': humidity}

# --- Step 2: Load and Preprocess the Dataset ---
try:
    df = pd.read_csv(r"C:\Users\ASUS\OneDrive\Desktop\ML\crop_yield.csv")
    # In yeild_train.py, after df = pd.read_csv(...)
except FileNotFoundError:
    print("Error: 'crop_yield_india.csv' not found. Using a dummy dataset for demonstration.")
    # Create a dummy dataframe based on the user's columns
    data = {
        'Crop': ['Rice', 'Wheat', 'Cotton', 'Sugarcane', 'Rice'],
        'Crop_Year': [2010, 2010, 2011, 2011, 2012],
        'Season': ['Kharif', 'Rabi', 'Kharif', 'Kharif', 'Kharif'],
        'State': ['Andhra Pradesh', 'Punjab', 'Gujarat', 'Uttar Pradesh', 'Andhra Pradesh'],
        'Area': [1000, 2000, 1500, 3000, 1100],
        'Production': [3500, 9000, 2000, 150000, 3800],
        'Annual_Rainfall': [1200, 600, 800, 1000, 1250],
        'Fertilizer': [15000, 30000, 20000, 50000, 16000],
        'Pesticide': [300, 600, 400, 800, 320],
        'Yield': [3.5, 4.5, 1.33, 50.0, 3.45]
    }
    df = pd.DataFrame(data)

print("Original dataset shape:", df.shape)
df['Yield'] = df['Yield'] / 1000 # Convert kg/ha to tonnes/ha

# --- Step 3: Merge Weather API Data ---
print("\nFetching and merging weather data...")
weather_data = []
for index, row in df.iterrows():
    weather = get_weather_data(row['Crop_Year'], row['Season'], row['State'])
    weather_data.append(weather)

weather_df = pd.DataFrame(weather_data)
df = pd.concat([df, weather_df], axis=1)
print("Dataset shape after merging weather data:", df.shape)
print("Columns added:", weather_df.columns.tolist())

# --- Step 4: Preprocessing and Feature Engineering ---
# Drop columns that are not needed or are redundant
df_processed = df.drop(['Production', 'Annual_Rainfall'], axis=1) # Yield is a better target than Production

# One-Hot Encode categorical features
categorical_features = ['Crop', 'Season', 'State']
df_processed = pd.get_dummies(df_processed, columns=categorical_features, drop_first=True)

# --- Step 5: Split the dataset into training and testing sets ---
X = df_processed.drop('Yield', axis=1)
y = df_processed['Yield']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Step 6: Train and Evaluate Multiple Models ---
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {'RMSE': rmse, 'R²': r2, 'model_instance': model}
    print(f"{name} - RMSE: {rmse:.4f}, R²: {r2:.4f}")

# --- Step 7: Train and Evaluate LSTM Model (Optional) ---
# Note: LSTMs are best for sequential data. Here we adapt tabular data.
# We reshape the data to have a "timestep" of 1.
X_train_lstm = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
X_test_lstm = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))

print("\nTraining LSTM model...")
lstm_model = Sequential()
lstm_model.add(LSTM(units=50, activation='relu', input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])))
lstm_model.add(Dense(units=1))
lstm_model.compile(optimizer='adam', loss='mean_squared_error')

lstm_model.fit(X_train_lstm, y_train, epochs=50, batch_size=32, verbose=0)
y_pred_lstm = lstm_model.predict(X_test_lstm)

rmse_lstm = np.sqrt(mean_squared_error(y_test, y_pred_lstm))
r2_lstm = r2_score(y_test, y_pred_lstm)
results['LSTM'] = {'RMSE': rmse_lstm, 'R²': r2_lstm, 'model_instance': lstm_model}
print(f"LSTM - RMSE: {rmse_lstm:.4f}, R²: {r2_lstm:.4f}")

# ... inside yeild_train.py ...
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(X.columns, 'model_columns.joblib')


# --- Step 8: Compare Performance and Save the Best Model ---
best_model_name = max(results, key=lambda name: results[name]['R²'])
best_model_instance = results[best_model_name]['model_instance']

print(f"\nBest performing model: {best_model_name} with R² score of {results[best_model_name]['R²']:.4f}")

# Save the best model
model_filename = 'best_crop_yield_model.joblib'
if best_model_name != 'LSTM':
    joblib.dump(best_model_instance, model_filename)
    print(f"Best model ({best_model_name}) saved as '{model_filename}'")
else:
    best_model_instance.save('best_crop_yield_model.h5')
    print(f"Best model (LSTM) saved as 'best_crop_yield_model.h5'")

# --- Step 9: Feature Importance Analysis ---
# Feature importance is readily available for tree-based models like Random Forest and XGBoost.
if best_model_name in ['Random Forest', 'XGBoost']:
    print(f"\nFeature Importance Analysis for {best_model_name}:")
    importances = best_model_instance.feature_importances_
    feature_names = X.columns
    
    # Create a DataFrame for visualization
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
    
    # Plotting
    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance_df.head(15)) # Top 15 features
    plt.title(f'Top 15 Feature Importances - {best_model_name}')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()
