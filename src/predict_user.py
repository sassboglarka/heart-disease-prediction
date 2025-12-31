"""

Interactive user prediction script.

Intent:
- Load the saved model (outputs/best_model.joblib) (best model)
- Ask the user to enter medical data
- Return a prediction and the probability of heart disease

"""

# Import necessary libraries
from pathlib import Path
import pandas as pd
import joblib


def read_int(prompt: str, allowed: list[int] | None = None) -> int:
    """Read an integer, optionally enforce allowed values."""
    while True:
        s = input(prompt).strip()
        try:
            x = int(s)
        except ValueError:
            print("Please enter an integer.")
            continue
        
        # Input validation: Print message if user enters numbers that are not permitted
        if allowed is not None and x not in allowed:
            print(f"Please enter one of: {allowed}")
            continue

        return x


def read_float(prompt: str) -> float:
    """Read a float number."""
    while True:
        s = input(prompt).strip().replace(",", ".")
        try:
            return float(s)
        # Return error if user enters non numeric value.
        # For stronger medical realism, we could add extra input validation (e.g.,
        # reject values that are not physiologically plausible). However, for 
        # the purpose of this exercise, I do not enforce detailed medical constraints
        # beyond basic type checks.
        except ValueError:
            print("Please enter a number (e.g., 1.4).")


def run_predict(outputs_dir: Path) -> None:
    """Collect user inputs and print a model prediction."""
    # Model path (created in train.py)
    model_path = outputs_dir / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python main.py train")

    # Load trained pipeline (includes preprocessing and model)
    model = joblib.load(model_path)

    # Ensure we always build the exact same feature columns as training expects
    expected_cols = [
        "Age", "Sex", "Chest pain type", "BP", "Cholesterol", "FBS over 120",
        "EKG results", "Max HR", "Exercise angina", "ST depression", "Slope of ST",
        "Number of vessels fluro", "Thallium"
    ]

    print("To predict your heart disease risk, please enter patient data.\n")

    # ------ Read user inputs ------
    # Make sure that only allowed values are entered by imposing a value restriction
    age = read_int("Age (years): ")
    sex = read_int("Sex (0=female, 1=male): ", allowed=[0, 1])
    cp = read_int("Chest pain type (1=typical, 2=atypical, 3=non-anginal, 4=asymptomatic): ", allowed=[1, 2, 3, 4])
    bp = read_int("BP = resting blood pressure (mmHg): ")
    chol = read_int("Cholesterol (mg/dL): ")
    fbs = read_int("FBS over 120 = fasting blood sugar > 120 mg/dL (0=no, 1=yes): ", allowed=[0, 1])
    ekg = read_int("EKG results (0=normal, 1=ST-T abnormality, 2=LV hypertrophy): ", allowed=[0, 1, 2])
    max_hr = read_int("Max HR = maximum heart rate achieved (bpm): ")
    ex_ang = read_int("Exercise angina (0=no, 1=yes): ", allowed=[0, 1])
    st_dep = read_float("ST depression (exercise-induced, relative to rest; e.g., 0.0 or 1.4): ")
    slope = read_int("Slope of ST at peak exercise (1=upsloping, 2=flat, 3=downsloping): ", allowed=[1, 2, 3])
    vessels = read_int("Number of vessels fluro (major vessels seen on fluoroscopy; 0-3): ", allowed=[0, 1, 2, 3])
    thal = read_int("Thallium stress test (3=normal, 6=fixed defect, 7=reversible defect): ", allowed=[3, 6, 7])

    # ------ Build one-row DataFrame of the entered values ------
    X_new = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "Chest pain type": cp,
        "BP": bp,
        "Cholesterol": chol,
        "FBS over 120": fbs,
        "EKG results": ekg,
        "Max HR": max_hr,
        "Exercise angina": ex_ang,
        "ST depression": st_dep,
        "Slope of ST": slope,
        "Number of vessels fluro": vessels,
        "Thallium": thal,
    }])

    # Safety check: make sure that columns are in the original DF
    if list(X_new.columns) != expected_cols:
        raise ValueError("Input columns do not match expected feature columns.")

    # ------ Predict ------
    # Predict probabilities for both classes, and take the second column of
    # the first row to get the probability of class 1 (Presence)
    proba = model.predict_proba(X_new)[0, 1]
    
    # Predict returns the predicted class label (0 or 1), [0] takes the first 
    # (and only) prediction.
    pred = model.predict(X_new)[0]

    # ------ Output ------
    # Prediction = 1 corresponds to Presence, 0 corresponds to Absence of heart disease
    label = "Presence (higher risk)" if pred == 1 else "Absence (lower risk)"
    print("\nPrediction:", label)
    print(f"Probability of Presence: {proba:.3f}")

    # ------ Personal message for the user based on his or her predicted risk ------
    if pred == 0:
        print("Nice! Looks like you do not have heart disease. But please continue living healthy!")
    else:
        print("Looks like you may have some kind of heart disease. Please go see a doctor.")

    # ------ Print caution message irrespective of the prediction outcome ------
    print("\nNote: Thank you for trying out this simple prediction program. However, keep in mind that it is only an educational demo and not a medical diagnosis.")