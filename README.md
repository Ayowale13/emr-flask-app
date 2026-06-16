# EMR AI Predictive Analytics System

An integrated EMR (Electronic Medical Records) digitization and AI-powered
predictive analytics system for enhanced patient care in Nigeria.

## Features

1. **Disease Risk Prediction** — RandomForestClassifier predicts whether a
   patient is **Low Risk** or **High Risk** based on age, glucose, blood
   pressure, BMI, and insulin levels.
2. **Patient Readmission Prediction** — Rule-based scoring estimates
   **High** or **Low Readmission Risk** using the disease-risk probability
   combined with key clinical risk factors.
3. **Basic Diagnosis Support Simulation** — Rule-based suggestions based on
   common clinical thresholds (glucose, blood pressure, BMI, insulin, age).

## Project Structure

```
emr-flask-app/
├── app.py                 # Flask application (routes, validation, predictions)
├── train_model.py          # Generates synthetic dataset & trains the model
├── model.pkl                # Trained RandomForestClassifier
├── scaler.pkl                # Fitted StandardScaler
├── synthetic_dataset.csv      # Synthetic dataset used for training
├── requirements.txt
├── Procfile
├── templates/
│   ├── index.html             # Patient data input form
│   └── result.html             # Prediction result page
└── static/
    └── style.css                # Blue/white medical UI theme
```

## Running Locally

1. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Retrain the model:**

   `model.pkl` and `scaler.pkl` are already included, but you can regenerate
   them at any time:

   ```bash
   python train_model.py
   ```

4. **Run the app:**

   ```bash
   python app.py
   ```

   The app will be available at `http://127.0.0.1:5000`.

5. **Run with Gunicorn (production-style):**

   ```bash
   gunicorn app:app
   ```

## Deploying on Render

1. Push this project to a GitHub repository.
2. Log in to [Render](https://render.com) and click **New +** → **Web Service**.
3. Connect your GitHub repository.
4. Configure the service:
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
5. Click **Create Web Service**. Render will install dependencies and start
   the app using the `Procfile`/start command automatically.
6. Once deployed, Render will give you a public URL (e.g.
   `https://emr-flask-app.onrender.com`) where the app is live.

## Deploying on Heroku

1. Install the Heroku CLI and log in: `heroku login`
2. From the project folder:

   ```bash
   heroku create emr-flask-app
   git init
   git add .
   git commit -m "Initial commit"
   git push heroku main
   ```

3. Heroku will detect the `Procfile` and start the app with `gunicorn app:app`.

## Sample Input for Testing

### Example 1 — Likely "High Risk"

| Field          | Value |
|-----------------|-------|
| Age             | 58    |
| Glucose         | 165   |
| Blood Pressure  | 145   |
| BMI             | 33.5  |
| Insulin         | 190   |

### Example 2 — Likely "Low Risk"

| Field          | Value |
|-----------------|-------|
| Age             | 28    |
| Glucose         | 88    |
| Blood Pressure  | 72    |
| BMI             | 22.0  |
| Insulin         | 45    |

## Important Disclaimer

This application is a **demonstration / educational tool**. The model is
trained on **synthetic data** and the diagnosis suggestions are generated
using simple rule-based logic. It is **not** a certified medical device and
must **not** be used as a substitute for professional medical advice,
diagnosis, or treatment.
