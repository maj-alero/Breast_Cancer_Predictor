from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# 1. Load the saved artifacts
# This contains the 'model', the 'scaler', and the 'features' list
artifacts = joblib.load('breast_cancer_model.pkl')
model = artifacts['model']
scaler = artifacts['scaler']
features = artifacts['features']

@app.route('/')
def home():
    return render_template('index.html', features=features)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 2. Extract inputs in the correct order
            input_values = [float(request.form[f]) for f in features]
            
            # 3. Scale the input data using the saved scaler
            final_features = np.array([input_values])
            prediction_scaled = scaler.transform(final_features)
            
            # 4. Make prediction
            prediction = model.predict(prediction_scaled)
            
            # Map numeric prediction to label
            # 0: Malignant, 1: Benign
            result = "Benign" if prediction[0] == 1 else "Malignant"
            color = "#28a745" if result == "Benign" else "#dc3545"

            return render_template('index.html', 
                                 prediction_text=f'Result: {result}',
                                 result_color=color,
                                 features=features)
        except Exception as e:
            return render_template('index.html', 
                                 prediction_text=f'Error: {str(e)}',
                                 features=features)

if __name__ == "__main__":
    app.run(debug=True)