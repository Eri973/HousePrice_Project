from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "model/house_price_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

# Neighborhood list from dataset analysis
NEIGHBORHOODS = [
    'CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst', 'NWAmes', 
    'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes', 'SawyerW', 'IDOTRR', 
    'MeadowV', 'Edwards', 'Timber', 'Gilbert', 'StoneBr', 'ClearCr', 'NPkVill', 
    'Blmngtn', 'BrDale', 'SWISU', 'Blueste'
]

@app.route('/')
def home():
    return render_template('index.html', neighborhoods=sorted(NEIGHBORHOODS))

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not found. Please run model_development.py first.'}), 500
    
    try:
        data = request.json
        
        # Prepare input data for the model
        # Features: 'OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'Neighborhood'
        input_data = pd.DataFrame({
            'OverallQual': [int(data['OverallQual'])],
            'GrLivArea': [float(data['GrLivArea'])],
            'TotalBsmtSF': [float(data['TotalBsmtSF'])],
            'GarageCars': [int(data['GarageCars'])],
            'FullBath': [int(data['FullBath'])],
            'Neighborhood': [data['Neighborhood']]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        return jsonify({'prediction': round(float(prediction), 2)})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)
