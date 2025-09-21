import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

def predict_yield_lstm(input_data):
    """
    Loads the trained LSTM model and associated files to predict crop yield.

    Args:
        input_data (dict): A dictionary containing the data for a single prediction.
                           Example:
                           {
                               'Crop': 'Rice', 'Crop_Year': 2025, 'Season': 'Kharif',
                               'State': 'Andhra Pradesh', 'Area': 1150,
                               'Fertilizer': 17000, 'Pesticide': 350,
                               'temperature': 29.5, 'season_rainfall': 900, 'humidity': 85
                           }

    Returns:
        float: The predicted crop yield in tonnes per hectare.
    """
    try:
        # --- Step 1: Load the Saved Model and Required Files ---
        # Load the Keras model (.h5 file)
        model = tf.keras.models.load_model('best_crop_yield_model.h5')
        scaler = joblib.load('scaler.joblib')
        model_columns = joblib.load('model_columns.joblib')
        print("LSTM Model and required files loaded successfully.")

    except (FileNotFoundError, IOError) as e:
        print(f"Error loading files: {e}")
        print("Please ensure you have run the training pipeline first to generate the model files.")
        return None

    # --- Step 2: Preprocess the Input Data ---
    # Convert the input dictionary to a pandas DataFrame
    df_input = pd.DataFrame([input_data])

    # One-Hot Encode the new data to match the training format
    df_processed = pd.get_dummies(df_input)
    df_processed = df_processed.reindex(columns=model_columns, fill_value=0)

    # --- Step 3: Scale the Data and Make a Prediction ---
    # Scale the processed data using the loaded scaler
    scaled_input = scaler.transform(df_processed)
    
    # Reshape the data for the LSTM model (add the timestep dimension)
    scaled_input_lstm = np.reshape(scaled_input, (scaled_input.shape[0], 1, scaled_input.shape[1]))

    # Make the prediction
    prediction = model.predict(scaled_input_lstm)
    
    return prediction[0][0]


# --- Main Execution Block ---
if __name__ == "__main__":
    # This is an example of new data for a future prediction.
    # In your app, a farmer would provide this information.
    # The weather data would come from a forecast API.
    new_prediction_data = {
        'Crop': 'Rice',
        'Crop_Year': 2025,
        'Season': 'Kharif',
        'State': 'Andhra Pradesh',
        'Area': 1150,         # Area in Hectares
        'Fertilizer': 17000,  # Fertilizer usage in Tonnes
        'Pesticide': 350,     # Pesticide usage in Tonnes
        'temperature': 29.5,  # Forecasted avg temperature for the season
        'season_rainfall': 900, # Forecasted total rainfall (mm) for the season
        'humidity': 85        # Forecasted avg humidity (%) for the season
    }

    predicted_yield = predict_yield_lstm(new_prediction_data)

    if predicted_yield is not None:
        print("\n--- Smart Crop Advisory System ---")
        print(f"Prediction for a {new_prediction_data['Crop']} crop in {new_prediction_data['State']}:")
        print(f"Predicted Yield: {predicted_yield:.2f} tonnes per hectare")
        print("----------------------------------\n")

