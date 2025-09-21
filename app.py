import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suppress TensorFlow warnings
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import traceback

# IMPORTANT: Make sure predict_yield.py is in the same 'backend' folder
# FIX: Changed 'predict_yield' to 'yield_test' to match your actual filename.
from yield_test import predict_yield_lstm

app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # --- Log the received data for debugging ---
        print("Received data from app:")
        print(data)

        # --- Extract all required features from the incoming data ---
        # The keys here ('Crop', 'Area', etc.) must match what the frontend sends
        input_data = {
            'Crop': data['Crop'],
            'Crop_Year': int(data['Crop_Year']),
            'Season': data['Season'],
            'State': data['State'],
            'Area': float(data['Area']),
            'Fertilizer': float(data['Fertilizer']),
            'Pesticide': float(data['Pesticide']),
            'temperature': float(data['temperature']),
            'season_rainfall': float(data['season_rainfall']),
            'humidity': float(data['humidity']),
        }

        # --- Get the prediction from your model ---
        prediction = predict_yield_lstm(input_data)

        # Ensure the prediction is a standard Python float before sending
        prediction_value = float(np.float64(prediction))

        return jsonify({'predicted_yield': prediction_value})

    except Exception as e:
        # --- Error Handling ---
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Use 0.0.0.0 to make the server accessible on your local network
    app.run(host='0.0.0.0', port=5000, debug=True)

