# -*- coding: utf-8 -*-
"""
@author: sassboglarka

EDA (Exploratory Data Analysis).

Intent:
- Quickly get a feeling the dataset (basic stats, shape, missing values, target balance, etc).
- Produce simple plots/tables to better understand the data we work with.
"""

# Import necessary libraries
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Try to use IPython's display() for nicer tables, if not available, use print()
try:
    from IPython.display import display
except Exception:
    def display(x):  # type: ignore
        print(x)


def run_eda(df: pd.DataFrame, outputs_dir: Path) -> None:
    """Run basic statistics and visualizations and save results into outputs/."""
    # Make tables readable and format them with pandas
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

    # --- Basic overview tables ---
    
    # Look at the shape of the dataset (row and column number)
    display(pd.DataFrame({"rows": [df.shape[0]], "cols": [df.shape[1]]}))
    
    # See what columns are there in the dataset
    display(df.columns.to_frame(name="column").reset_index(drop=True))
    
    # See  if there are any missing values we have to deal with (luckily no missing values)
    missing = df.isna().sum().to_frame(name="missing_values").sort_values("missing_values", ascending=False)
    display(missing)
    missing.to_csv(outputs_dir / "missing_values.csv")

    # Counts how many rows are in each target class, make sure we have enough of each of them
    target_counts = df["Heart Disease"].value_counts().to_frame(name="count")
    display(target_counts)
    target_counts.to_csv(outputs_dir / "target_counts.csv")

    # Computes summary statistics for numeric columns: count, mean, std, min, quartiles, max.
    # .T transposes it so features are rows (easier to read)
    summary = df.describe().T.round(2)
    display(summary)
    summary.to_csv(outputs_dir / "summary_numeric.csv")

    # --- Plots: class balance ---
    
    # Create a bar chart showing target class balance (Absence vs Presence) and save it
    df["Heart Disease"].value_counts().plot(kind="bar")
    plt.title("Heart Disease: class counts")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outputs_dir / "class_counts.png")
    plt.close()

    # --- Plots: histograms for key numeric columns ---
    
    # Define numerich columns manually
    numeric_cols = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
    # Check if defined numeric column indeed exist in our dataset, only keep if exist
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    # Optional units for nicer axis labels in exported plots
    # (These follow the common UCI Heart Disease dataset conventions.)
    units = {
        "Age": "years",
        "BP": "mmHg",
        "Cholesterol": "mg/dL",
        "Max HR": "bpm",
        # Often called "oldpeak" in the original dataset; usually treated as unitless in practice
        "ST depression": "oldpeak (unitless)",
    }

    # Loop through the numeric columns and draw a histogram with 20 bins
    # Save histograms in the output folder and name the plots according to column name
    # Use _ instead of spaces in the histogram name to ensure computer readability
    for col in numeric_cols:
        df[col].hist(bins=20)
        unit = units.get(col)
        x_label = f"{col} ({unit})" if unit else col
        plt.title(f"Histogram: {x_label}")
        plt.xlabel(x_label)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(outputs_dir / f"hist_{col.replace(' ', '_')}.png")
        plt.close()

    # --- Simple table: mean numeric values by target ---
    
    # Group data by target (Absence vs Presence) and compute the mean of numeric features
    # to get a feeling of the possible statistical relationships. Save the summary table
    if numeric_cols:
        means = df.groupby("Heart Disease")[numeric_cols].mean().round(2)
        display(means)
        means.to_csv(outputs_dir / "means_by_target.csv")
        
    # Once finished with creating the plots and tables, print a completion message
    # and inform user where outputs were saved
    print(f"EDA done. Check: {outputs_dir} for detailed results")