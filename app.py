import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "DecionTree.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order the model was trained on (read from the model itself).
FEATURE_ORDER = list(model.feature_names_in_)

# ---------------------------------------------------------------------------
# Categorical encodings.
# The tree only sees numbers, so these must match the encoding used in training
# (alphabetical label encoding: the default of LabelEncoder / OrdinalEncoder).
# If your training notebook used a different order, change the numbers here.
# ---------------------------------------------------------------------------
GENDER = {"female": 0, "male": 1}
EDUCATION = {"Associate": 0, "Bachelor": 1, "Doctorate": 2, "High School": 3, "Master": 4}
HOME = {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3}
INTENT = {
    "DEBTCONSOLIDATION": 0,
    "EDUCATION": 1,
    "HOMEIMPROVEMENT": 2,
    "MEDICAL": 3,
    "PERSONAL": 4,
    "VENTURE": 5,
}
DEFAULTS = {"No": 0, "Yes": 1}

# Label shown in the form -> value stored in the encoding dict above.
CHOICES = {
    "person_gender": [("Female", "female"), ("Male", "male")],
    "person_education": [
        ("High School", "High School"),
        ("Associate", "Associate"),
        ("Bachelor", "Bachelor"),
        ("Master", "Master"),
        ("Doctorate", "Doctorate"),
    ],
    "person_home_ownership": [
        ("Rent", "RENT"),
        ("Mortgage", "MORTGAGE"),
        ("Own", "OWN"),
        ("Other", "OTHER"),
    ],
    "loan_intent": [
        ("Personal", "PERSONAL"),
        ("Education", "EDUCATION"),
        ("Medical", "MEDICAL"),
        ("Venture / Business", "VENTURE"),
        ("Home improvement", "HOMEIMPROVEMENT"),
        ("Debt consolidation", "DEBTCONSOLIDATION"),
    ],
    "previous_loan_defaults_on_file": [("No", "No"), ("Yes", "Yes")],
}

ENCODERS = {
    "person_gender": GENDER,
    "person_education": EDUCATION,
    "person_home_ownership": HOME,
    "loan_intent": INTENT,
    "previous_loan_defaults_on_file": DEFAULTS,
}

NUMERIC = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_cred_hist_length",
    "credit_score",
]


@app.route("/")
def home():
    return render_template("index.html", choices=CHOICES)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form

    try:
        row = {}
        for col in NUMERIC:
            row[col] = float(data.get(col, ""))
        for col, enc in ENCODERS.items():
            row[col] = enc[data.get(col, "")]
    except (ValueError, KeyError, TypeError):
        return jsonify(error="Please fill in every field with valid values."), 400

    if row["person_income"] <= 0:
        return jsonify(error="Annual income must be greater than zero."), 400

    # Derived feature: loan amount as a share of annual income.
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)

    try:
        X = pd.DataFrame([row])[FEATURE_ORDER]
        approved = int(model.predict(X)[0]) == 1
        return jsonify(
            approved=approved,
            loan_percent_income=row["loan_percent_income"],
        )
    except Exception as exc:  # pragma: no cover
        return jsonify(error=f"Prediction failed: {exc}"), 500


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
