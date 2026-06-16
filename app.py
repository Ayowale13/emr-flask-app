"""
app.py
-------
EMR (Electronic Medical Records) AI Predictive Analytics System.

This Flask application:
    1. Loads a pre-trained RandomForestClassifier (model.pkl) and a
       StandardScaler (scaler.pkl).
    2. Serves a patient-data input form (templates/index.html).
    3. Validates and preprocesses submitted patient data.
    4. Predicts disease risk (Low Risk / High Risk) using the ML model.
    5. Estimates readmission risk using a rule-based scoring approach.
    6. Generates basic rule-based diagnosis support suggestions.
    7. Displays all results on templates/result.html.

Run locally:
    python app.py

Run with Gunicorn (production):
    gunicorn app:app
"""

import os
import traceback

from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained model and scaler
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

model = None
scaler = None
load_error = None

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model and scaler loaded successfully.")
except Exception as exc:  # noqa: BLE001 - we want to capture any load error
    load_error = str(exc)
    print(f"WARNING: Could not load model/scaler -> {load_error}")
    print("Run 'python train_model.py' to generate model.pkl and scaler.pkl.")


# The order of these features MUST match the order used during training
# in train_model.py (age, glucose, blood_pressure, bmi, insulin).
FEATURE_NAMES = ["age", "glucose", "blood_pressure", "bmi", "insulin"]

# Acceptable input ranges used for basic input validation.
FEATURE_RANGES = {
    "age": (1, 120),
    "glucose": (0, 500),
    "blood_pressure": (0, 300),
    "bmi": (5, 100),
    "insulin": (0, 1000),
}

FIELD_LABELS = {
    "age": "Age",
    "glucose": "Glucose",
    "blood_pressure": "Blood Pressure",
    "bmi": "BMI",
    "insulin": "Insulin",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def validate_input(form):
    """
    Validate the submitted form data.

    Returns:
        values (dict): cleaned float values keyed by feature name
        errors (dict): validation error messages keyed by feature name
    """
    values = {}
    errors = {}

    for field in FEATURE_NAMES:
        raw_value = (form.get(field) or "").strip()
        label = FIELD_LABELS[field]

        if raw_value == "":
            errors[field] = f"{label} is required."
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            errors[field] = f"{label} must be a valid number."
            continue

        low, high = FEATURE_RANGES[field]
        if value < low or value > high:
            errors[field] = f"{label} must be between {low} and {high}."
            continue

        values[field] = value

    return values, errors


def get_diagnosis_suggestions(values):
    """
    Generate basic rule-based diagnosis support suggestions based on
    common clinical thresholds. This is a simulation only and is NOT a
    substitute for professional medical advice.
    """
    suggestions = []

    age = values["age"]
    glucose = values["glucose"]
    bp = values["blood_pressure"]
    bmi = values["bmi"]
    insulin = values["insulin"]

    # Glucose-based suggestions
    if glucose >= 126:
        suggestions.append(
            "Fasting glucose is in the diabetic range (>= 126 mg/dL). "
            "An HbA1c test and physician consultation is recommended."
        )
    elif glucose >= 100:
        suggestions.append(
            "Fasting glucose is in the pre-diabetic range (100-125 mg/dL). "
            "Lifestyle modification and periodic monitoring are advised."
        )

    # Blood pressure-based suggestions
    if bp >= 140:
        suggestions.append(
            "Blood pressure reading suggests Stage 2 Hypertension. "
            "Further clinical evaluation is recommended."
        )
    elif bp >= 130:
        suggestions.append(
            "Blood pressure reading suggests Stage 1 Hypertension. "
            "Monitoring and lifestyle changes are advised."
        )

    # BMI-based suggestions
    if bmi >= 30:
        suggestions.append(
            "BMI indicates obesity, a significant risk factor for "
            "diabetes, hypertension, and cardiovascular disease."
        )
    elif bmi >= 25:
        suggestions.append(
            "BMI indicates an overweight status. A nutrition and "
            "physical activity plan may help reduce long-term health risks."
        )

    # Insulin-based suggestions
    if insulin >= 166:
        suggestions.append(
            "Insulin level is above the typical reference range, which "
            "may indicate insulin resistance."
        )

    # Age-based suggestion
    if age >= 60:
        suggestions.append(
            "Patient age is a contributing risk factor for chronic "
            "conditions. Routine screening is recommended."
        )

    if not suggestions:
        suggestions.append(
            "All key indicators are within typical reference ranges. "
            "Continue routine health checkups and a healthy lifestyle."
        )

    return suggestions


def get_readmission_risk(values, disease_risk_probability):
    """
    Estimate patient readmission risk using a simple rule-based scoring
    system that combines the predicted disease risk probability with
    additional clinical risk factors.

    Returns:
        label (str): "High Readmission Risk" or "Low Readmission Risk"
        score (int): the raw risk score (for transparency/debugging)
    """
    score = 0

    if disease_risk_probability >= 0.6:
        score += 2
    elif disease_risk_probability >= 0.4:
        score += 1

    if values["age"] >= 60:
        score += 1
    if values["bmi"] >= 30:
        score += 1
    if values["glucose"] >= 160:
        score += 1
    if values["blood_pressure"] >= 140:
        score += 1

    label = "High Readmission Risk" if score >= 3 else "Low Readmission Risk"
    return label, score


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Render the patient data input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Validate input, run predictions, and render the results page."""

    if model is None or scaler is None:
        return render_template(
            "result.html",
            error=(
                "The prediction model is not available on the server. "
                "Please run 'python train_model.py' to generate "
                "model.pkl and scaler.pkl, then restart the application."
            ),
        )

    values, errors = validate_input(request.form)

    if errors:
        # Re-render the form with error messages and the previously
        # entered values so the user can correct their input.
        return render_template(
            "index.html",
            errors=errors,
            form_data=request.form,
        )

    try:
        # Build the feature vector in the exact order used during training.
        # A DataFrame with matching column names avoids sklearn feature-name
        # mismatch warnings, since the scaler was fitted on a DataFrame.
        feature_df = pd.DataFrame([[values[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

        # Scale features using the same scaler used during training
        feature_vector_scaled = scaler.transform(feature_df)

        # Predict disease risk
        prediction = model.predict(feature_vector_scaled)[0]
        probability = model.predict_proba(feature_vector_scaled)[0][1]

        risk_label = "High Risk" if int(prediction) == 1 else "Low Risk"
        risk_percent = round(float(probability) * 100, 2)

        # Readmission prediction (rule-based)
        readmission_label, readmission_score = get_readmission_risk(values, probability)

        # Basic diagnosis support simulation (rule-based)
        diagnosis_suggestions = get_diagnosis_suggestions(values)

        return render_template(
            "result.html",
            risk_label=risk_label,
            risk_percent=risk_percent,
            readmission_label=readmission_label,
            diagnosis_suggestions=diagnosis_suggestions,
            patient_data=values,
        )

    except Exception as exc:  # noqa: BLE001 - surface a friendly error message
        traceback.print_exc()
        return render_template(
            "result.html",
            error=f"An unexpected error occurred while generating the prediction: {exc}",
        )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_e):
    return render_template("result.html", error="The requested page was not found (404)."), 404


@app.errorhandler(500)
def server_error(_e):
    return render_template("result.html", error="An internal server error occurred (500)."), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
