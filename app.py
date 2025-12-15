from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load the trained model and metadata
try:
    model = joblib.load('best_taxi_model.pkl')
    model_info = joblib.load('model_info.pkl')
    scaler = joblib.load('feature_scaler.pkl')
    print("Model loaded successfully!")
    print(f"Best model: {model_info['best_model']}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    model_info = None
    scaler = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get input data from form
        data = request.get_json()
        
        # Create feature vector based on available features
        features = {}
        
        # Basic features
        if 'hour' in data:
            features['hour'] = int(data['hour'])
        if 'day_of_week' in data:
            features['day_of_week_num'] = int(data['day_of_week'])
        
        # Encode categorical features using the trained encoders
        if 'location' in data and 'Pickup_Area_encoded' in model_info['feature_columns']:
            try:
                features['Pickup_Area_encoded'] = model_info['label_encoders']['Pickup_Area'].transform([data['location']])[0]
            except:
                features['Pickup_Area_encoded'] = 0
        
        if 'traffic' in data and 'Traffic_Level_encoded' in model_info['feature_columns']:
            try:
                features['Traffic_Level_encoded'] = model_info['label_encoders']['Traffic_Level'].transform([data['traffic']])[0]
            except:
                features['Traffic_Level_encoded'] = 0
        
        if 'weather' in data and 'Weather_encoded' in model_info['feature_columns']:
            try:
                features['Weather_encoded'] = model_info['label_encoders']['Weather'].transform([data['weather']])[0]
            except:
                features['Weather_encoded'] = 0
        
        if 'ride_type' in data and 'Ride_Type_encoded' in model_info['feature_columns']:
            try:
                features['Ride_Type_encoded'] = model_info['label_encoders']['Ride_Type'].transform([data['ride_type']])[0]
            except:
                features['Ride_Type_encoded'] = 0
        
        # Create rush hour feature
        hour = features.get('hour', 12)
        features['rush_hour'] = 1 if (7 <= hour <= 9) or (17 <= hour <= 19) else 0
        
        # Create weekend feature
        day_of_week = features.get('day_of_week_num', 1)
        features['is_weekend'] = 1 if day_of_week >= 5 else 0
        
        # Add default drivers available (average from dataset)
        features['Drivers_Available'] = 12.5
        
        # Add any additional features with default values
        for col in model_info['feature_columns']:
            if col not in features:
                features[col] = 0  # Default value for missing features
        
        # Create feature array in the correct order
        feature_array = np.array([[features[col] for col in model_info['feature_columns']]])
        
        # Apply scaling if needed
        if scaler is not None and model_info['best_model'] == 'Linear Regression':
            feature_array = scaler.transform(feature_array)
        
        # Make prediction
        prediction = model.predict(feature_array)[0]
        
        return jsonify({
            'predicted_wait_time': float(round(prediction, 2)),
            'features_used': {k: float(v) if isinstance(v, (np.int64, np.float64)) else v for k, v in features.items()}
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def get_model_info():
    if model_info is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'best_model': model_info['best_model'],
        'feature_columns': model_info['feature_columns'],
        'available_encoders': list(model_info['label_encoders'].keys()) if model_info['label_encoders'] else []
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)