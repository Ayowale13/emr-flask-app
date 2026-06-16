"""
train_model.py
----------------
Generates a synthetic EMR (Electronic Medical Records) healthcare dataset,
trains a RandomForestClassifier for disease risk prediction
(Low Risk / High Risk), and saves the trained model and the
StandardScaler used to preprocess the input features.

Run this script once before starting the Flask app:

    python train_model.py

This will create:
    - model.pkl   (trained RandomForestClassifier)
    - scaler.pkl  (fitted StandardScaler)

Both files are saved in the same directory as this script, which is
exactly where app.py expects to find them.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

RANDOM_STATE = 42
N_SAMPLES = 3000

np.random.seed(RANDOM_STATE)


def generate_synthetic_data(n_samples=N_SAMPLES):
    """
    Generates a synthetic healthcare dataset with the following columns:

        age             - patient age (years)
        glucose         - fasting plasma glucose (mg/dL)
        blood_pressure  - diastolic blood pressure (mm Hg)
        bmi             - body mass index (kg/m^2)
        insulin         - serum insulin (mu U/ml)
        outcome         - target label (0 = Low Risk, 1 = High Risk)

    The 'outcome' label is generated using a weighted combination of the
    feature values passed through a logistic function, so the relationship
    between the features and the label is realistic and learnable by the
    model, while still containing some noise (as real clinical data would).
    """

    age = np.random.randint(18, 90, n_samples).astype(float)
    glucose = np.random.normal(110, 30, n_samples)
    blood_pressure = np.random.normal(80, 12, n_samples)
    bmi = np.random.normal(27, 6, n_samples)
    insulin = np.random.normal(85, 55, n_samples)

    # Clip values to realistic clinical ranges
    glucose = np.clip(glucose, 60, 260)
    blood_pressure = np.clip(blood_pressure, 50, 150)
    bmi = np.clip(bmi, 15, 55)
    insulin = np.clip(insulin, 15, 320)

    # Weighted risk score - higher values of each feature increase risk.
    # An offset is subtracted so that the resulting classes are
    # reasonably balanced.
    risk_score = (
        0.025 * (age - 40)
        + 0.045 * (glucose - 100)
        + 0.035 * (blood_pressure - 80)
        + 0.085 * (bmi - 25)
        + 0.012 * (insulin - 80)
        - 1.0
    )

    # Add random noise to simulate real-world variability
    noise = np.random.normal(0, 1.6, n_samples)
    risk_score = risk_score + noise

    # Convert to a probability using a logistic (sigmoid) function
    probability = 1 / (1 + np.exp(-risk_score))

    # Binary outcome: 1 = High Risk, 0 = Low Risk
    outcome = (probability > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "age": age.round(0).astype(int),
            "glucose": glucose.round(1),
            "blood_pressure": blood_pressure.round(1),
            "bmi": bmi.round(1),
            "insulin": insulin.round(1),
            "outcome": outcome,
        }
    )

    return df


def main():
    print("=" * 60)
    print("EMR Disease Risk Prediction - Model Training")
    print("=" * 60)

    print("\n[1/5] Generating synthetic EMR dataset...")
    df = generate_synthetic_data()
    print(f"      Dataset shape: {df.shape}")
    print(f"      Class distribution:\n{df['outcome'].value_counts().to_string()}")

    # Save a copy of the dataset for reference / future retraining
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_dataset.csv")
    df.to_csv(dataset_path, index=False)
    print(f"      Synthetic dataset saved to: {dataset_path}")

    print("\n[2/5] Splitting dataset into train/test sets...")
    X = df.drop("outcome", axis=1)
    y = df["outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

    print("\n[3/5] Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n[4/5] Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    print(f"      Test Accuracy: {acc:.4f}")
    print("\n      Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Low Risk", "High Risk"]))
    print("      Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\n[5/5] Saving model and scaler to disk...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model.pkl")
    scaler_path = os.path.join(base_dir, "scaler.pkl")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"      Saved: {model_path}")
    print(f"      Saved: {scaler_path}")
    print("\nTraining complete! You can now run the Flask app with:")
    print("    python app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
