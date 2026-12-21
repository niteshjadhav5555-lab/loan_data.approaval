import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DecionTree.pkl")

# ---------------------------------------------------------------------------
# OPTIONAL: define your inputs manually (recommended for nicer labels).
# Order MUST match the column order used when you trained the model.
# Leave as [] to auto-detect from the model.
# Example:
# FEATURES = [
#     {"name": "area", "label": "Area (sq ft)", "default": 1500},
#     {"name": "bedrooms", "label": "Bedrooms", "default": 3},
#     {"name": "bathrooms", "label": "Bathrooms", "default": 2},
# ]
# ---------------------------------------------------------------------------
FEATURES = []

APP_TITLE = "House Price Predictor"
APP_SUBTITLE = "Enter the details below and get an instant estimate."
RESULT_LABEL = "Predicted Value"
CURRENCY_PREFIX = "₹"  # set to "" if the output is not money


def load_model(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


model = load_model(MODEL_PATH)


def build_features():
    """Use manual FEATURES if given, otherwise infer from the model."""
    if FEATURES:
        return FEATURES
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [
            {"name": str(n), "label": str(n).replace("_", " ").title(), "default": ""}
            for n in names
        ]
    n = getattr(model, "n_features_in_", None)
    if n is None:
        coef = getattr(model, "coef_", None)
        n = int(np.atleast_2d(coef).shape[1]) if coef is not None else 1
    return [
        {"name": f"feature_{i + 1}", "label": f"Feature {i + 1}", "default": ""}
        for i in range(n)
    ]


FEATURE_LIST = build_features()


@app.route("/")
def home():
    return render_template(
        "index.html",
        features=FEATURE_LIST,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        result_label=RESULT_LABEL,
        currency=CURRENCY_PREFIX,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or request.form
        values = [float(data.get(f["name"], "")) for f in FEATURE_LIST]
    except (TypeError, ValueError):
        return jsonify(error="Please fill in every field with a valid number."), 400

    try:
        X = np.array(values, dtype=float).reshape(1, -1)
        names = getattr(model, "feature_names_in_", None)
        if names is not None:
            import pandas as pd
            X = pd.DataFrame(X, columns=list(names))
        pred = model.predict(X)
        value = pred[0]
        if isinstance(value, (np.generic,)):
            value = value.item()
        return jsonify(prediction=value)
    except Exception as exc:
        return jsonify(error=f"Prediction failed: {exc}"), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
