"""Flask web application for heart disease prediction."""

import sys
import os

# let imports find the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, render_template, request

from src.predict import load_model, predict_one

app = Flask(__name__)

model = load_model()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_form():
    features = {
        "age": request.form["age"],
        "sex": request.form["sex"],
        "cp": request.form["cp"],
        "trestbps": request.form["trestbps"],
        "chol": request.form["chol"],
        "fbs": request.form["fbs"],
        "restecg": request.form["restecg"],
        "thalach": request.form["thalach"],
        "exang": request.form["exang"],
        "oldpeak": request.form["oldpeak"],
        "slope": request.form["slope"],
        "ca": request.form["ca"],
        "thal": request.form["thal"],
    }

    result = predict_one(model, features)
    return render_template("index.html", result=result, data=features)


@app.route("/api/predict", methods=["POST"])
def predict_api():
    features = request.get_json()
    result = predict_one(model, features)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
