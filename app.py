from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

bundle = joblib.load('output/salary_predictor.joblib')
model = bundle["model"]
feature_columns = bundle["features"]

# 👉 Front Page (used in front end)
@app.route('/')
def home():
    # return render_template('templates/index.html')
    return render_template('index.html')
# 👉 Prediction API (for front end)
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])

        for col in feature_columns:
            if col not in df.columns:
                df[col] = None

        df = df[feature_columns]

        prediction = model.predict(df)[0]

        return jsonify({
            "predicted_salary": float(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)