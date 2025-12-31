# -*- coding: utf-8 -*-
"""
@author: sassboglarka

Model training and evaluation.

Intent:
- Train 2 simple classifiers (baseline logistic regression and a nonlinear model).
- Evaluate the two models using Accuracy and ROC AUC.
- Save plots and results table
- Save best model for later user predictions
"""

# Import necessary libraries
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay


def run_train(df: pd.DataFrame, outputs_dir: Path) -> None:
    """
    Train and evaluate two classifiers (Logistic Regression and Random Forest) using a train/test split.

    Saves:
    - metrics CSV (Accuracy, ROC AUC): outputs/model_results.csv
    - evaluation plots: outputs/confusion_matrix_*.png, outputs/roc_curve_*.png
    - best model pipeline: outputs/best_model.joblib
    """
    
    # --- Target encoding ---
    # Convert Presence/Absence labels into numeric (1/0) for modeling
    y = df["Heart Disease"].map({"Presence": 1, "Absence": 0})
    
    # Raise an error if any target value wasn’t Presence/Absence
    if y.isna().any():
        raise ValueError("Unexpected values in 'Heart Disease'. Expected Presence/Absence.")

    # --- Feature selection ---
    # Define which columns are treated as numeric
    numeric_cols = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
    # Make sure column indeed exists in original data
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    # Everything that is not numeric and not the target is treated as categorical
    categorical_cols = [c for c in df.columns if c not in numeric_cols + ["Heart Disease"]]

    # Create the feature matrix X from numeric and categorical features
    X = df[numeric_cols + categorical_cols]

    # --- Train/test split ---
    # Splits dataset into: 75% train, 25% test (test_size=0.25)
    # Random_state=42 makes the split reproducible
    # stratify=y keeps the same class proportions in train and test (important for classification)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Preprocessing pipeline ---
    # Standardize numeric features and one-hot encode categories (turn them into dummy variables)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # --- Models ---
    # Create a dictionary of models to compare
    # Compare a simple baseline (logistic regression) to a nonlinear model (random forest).
    models = {
        "log_reg": LogisticRegression(max_iter=2000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    # Initialize a list to store model performance rows
    results = []
    
    # Initialize a dictionary to store each trained pipeline object by name
    trained_pipes = {}
    
    # Loop over the models
    for name, model in models.items():
        # create a pipeline to preprocess the data and fit the model
        pipe = Pipeline(steps=[
            ("prep", preprocessor),
            ("model", model),
        ])

        # Train on training data
        pipe.fit(X_train, y_train)

        # Predict labels on test data
        y_pred = pipe.predict(X_test)
        
        # Predict probability of class 1 (Presence) ([:, 1] returns the probability of class 1)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        # Compute accuracy: fraction of correct predictions
        acc = accuracy_score(y_test, y_pred)
        
        # Compute ROC AUC (shows how well the model separates classes using probabilities)
        auc = roc_auc_score(y_test, y_proba)

        # Fill in result list we initialized earlier
        results.append({"model": name, "accuracy": acc, "roc_auc": auc})
        
        # Store the trained pipeline, we will need it later to compare them
        trained_pipes[name] = pipe

        # Create and save a confusion matrix plot for the model
        plt.figure()
        disp_cm = ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Absence (0)", "Presence (1)"],
            colorbar=True,
        )
        disp_cm.ax_.set_title(f"Confusion Matrix: {name}\nAccuracy={acc:.3f} | ROC AUC={auc:.3f}")
        disp_cm.ax_.set_xlabel("Predicted label")
        disp_cm.ax_.set_ylabel("True label")
        plt.tight_layout()
        plt.savefig(outputs_dir / f"confusion_matrix_{name}.png")
        plt.close()

        # Create and save ROC curve plot for the model
        plt.figure()
        disp_roc = RocCurveDisplay.from_predictions(y_test, y_proba, name=name)
        disp_roc.ax_.set_title(f"ROC Curve: {name}\nROC AUC={auc:.3f} | Accuracy={acc:.3f}")
        disp_roc.ax_.set_xlabel("False Positive Rate (1 - Specificity)")
        disp_roc.ax_.set_ylabel("True Positive Rate (Sensitivity)")
        disp_roc.ax_.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(outputs_dir / f"roc_curve_{name}.png")
        plt.close()

    # Convert our result list to DataFrame and save it
    # Order them by ROC AUC (So that we can have the best model on top)
    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(outputs_dir / "model_results.csv", index=False)

    # Save best model (we have it in the top of the dataframe in the first row)
    best_name = results_df.iloc[0]["model"]
    best_pipe = trained_pipes[best_name]
    
    
    # We need to refit on all data for “final” usage
    best_pipe.fit(X, y)
    
    # Save the final trained pipeline, we will need this file later for user prediction script.
    joblib.dump(best_pipe, outputs_dir / "best_model.joblib")

    # Print training confirmation and inform user about the created files
    print("Training done. Saved:")
    print("- outputs/model_results.csv")
    print("- outputs/best_model.joblib")
    print("- outputs/confusion_matrix_*.png")
    print("- outputs/roc_curve_*.png")
    print("\nResults:")
    print(results_df.round(3))
    print("\nBest model:", best_name)