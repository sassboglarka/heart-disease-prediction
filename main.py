# -*- coding: utf-8 -*-
"""
main.py — Project entry point

Purpose:
- This file is the single entry point for the whole project.
- When the file is run normally in an IDE, it automatically:
    1) runs EDA (basic statistics and plots) and saves outputs to /outputs
    2) trains models, evaluates them, and saves the best model to /outputs
    3) asks whether the user wants to run the interactive prediction demo

How to run:
- Open main.py and press Run
- Alternative way to run in Terminal:
    python main.py eda
    python main.py train
    python main.py predict

Notes:
- All file paths are relative and portable
- The dataset must be located at: data/Heart_Disease_Prediction.csv
"""

import sys
from src.io_utils import load_csv, ensure_outputs_dir


def run_eda() -> None:
    """Run EDA and save outputs."""
    from src.eda import run_eda
    df = load_csv("Heart_Disease_Prediction.csv")
    out = ensure_outputs_dir()
    run_eda(df, out)


def run_train() -> None:
    """Train models and save best model."""
    from src.train import run_train
    df = load_csv("Heart_Disease_Prediction.csv")
    out = ensure_outputs_dir()
    run_train(df, out)


def run_predict() -> None:
    """Predicts the presence/absense of heart disease based on user input (requires a trained model)."""
    from src.predict_user import run_predict
    out = ensure_outputs_dir()
    run_predict(out)


def main() -> None:
    """
    Runs EDA and Train, then ask whether to run Predict.
    """
    if len(sys.argv) >= 2:
        cmd = sys.argv[1].lower()

        if cmd == "eda":
            run_eda()
        elif cmd == "train":
            run_train()
        elif cmd == "predict":
            run_predict()
        else:
            print("Unknown command. Use: eda, train, predict")
        return

    # 1) Run EDA and Train automatically
    print("Running full project pipeline: EDA and TRAIN\n")
    run_eda()
    run_train()

    # 2) Ask user if they want the interactive demo (repeat until valid input)
    print("\nEDA and TRAIN finished.")

    # While true insures that the user is asked again after he enteres invalid data
    while True:
        answer = input("Do you want to run the user prediction demo now? (yes/no): ").strip().lower()

        if answer in ["yes", "y"]:
            run_predict()
            break
        elif answer in ["no", "n"]:
            print("Okay. If you change your mind, you can run prediction later with: python main.py predict")
            break
        else:
            print("Invalid input. Please enter 'yes' or 'no'.")

if __name__ == "__main__":
    main()