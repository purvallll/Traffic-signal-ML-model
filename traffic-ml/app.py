# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("traffic_model.pkl")
print("✅ Model loaded successfully")

@app.route("/")
def home():
    return jsonify({
        "message": "🚦 Traffic Prediction API is running"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Convert JSON to DataFrame
        df = pd.DataFrame([data])

        # Predict
        prediction = model.predict(df)

        return jsonify({
            "predicted_waiting_time_seconds": float(prediction[0]),
            "status": "success"
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "failed"
        })

if __name__ == "__main__":
    app.run(debug=True)