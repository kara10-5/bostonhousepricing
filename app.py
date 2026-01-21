import pickle
import pandas as pd
from flask import Flask, request, jsonify, render_template
import numpy as np

app = Flask(__name__)

# Load model and scaler
regmodel = pickle.load(open('regmodel.pkl', 'rb'))
scaler = pickle.load(open('scaling.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json['data']

    # Convert JSON to DataFrame (IMPORTANT)
    df = pd.DataFrame([data])

    # Scale using column names
    scaled_data = scaler.transform(df)

    # Predict
    output = regmodel.predict(scaled_data)

    return jsonify(float(output[0]))

if __name__ == "__main__":
    app.run(debug=True)
