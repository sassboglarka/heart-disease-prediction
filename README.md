# Heart Disease Prediction Coding Project

Author: Boglarka Sass
Submitted on: 31.12.2025

## 1) Overview of the project
This project uses the dataset `Heart_Disease_Prediction.csv` to:
1) perform basic Exploratory Data Analysis (EDA) and create tables and plots  
2) train simple machine learning models to predict **Heart Disease** (Presence vs Absence of heart disease)  
3) evaluate model performance and save results to the `outputs/` folder
4) interactive part: allow a user to enter medical data and receive a prediction

## 2) Data
- **Dataset**: `data/Heart_Disease_Prediction.csv` (downloaded from Kaggle on 10.12.2025)
- **Source**: [Kaggle dataset page](https://www.kaggle.com/datasets/neurocipher/heartdisease)
- **Rows**: each row represents one patient
- **Target variable**: `Heart Disease`
  - **`Presence`** = 1 (heart disease present)
  - **`Absence`** = 0 (heart disease absent)
- **Columns**: features used for prediction
  - `Age`
  - `Sex`
  - `Chest pain type`
  - `BP` (resting blood pressure)
  - `Cholesterol`
  - `FBS over 120` (fasting blood sugar)
  - `EKG results`
  - `Max HR` (maximum heart rate)
  - `Exercise angina`
  - `ST depression`
  - `Slope of ST`
  - `Number of vessels fluro`
  - `Thallium`

## 3) Project and file structure
heart_project/
    data/
        Heart_Disease_Prediction.csv
    outputs/                 (created automatically when you run the code)
    src/
        io_utils.py            (loading CSV and output folder helpers)
        eda.py                 (basic stats and plots)
        train.py               (train/evaluate models and save best model)
        predict_user.py        (user enters his or her data -> prediction)
    main.py                  (main entry point)
    requirements.txt         (packages to install)
    README.md                (this file)

## 4) Requirements
- Python 3.9+ recommended
- Installing packages listed in requirements.txt (first time only)

## 5) Installation of packages
### Step 1) Create and activate a virtual environment (recommended)

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2) Install dependencies (first time only)

```bash
pip install -r requirements.txt
```

## 6) How to run the project
### Option 1) Run manually (IDE “Run” button)
- Open `main.py` in your IDE
- Press **Run**

### Option 2) Run using commands (Terminal)
You can run the whole pipeline (EDA + training) by running:

```bash
python main.py
```

Or run each step individually:

```bash
python main.py eda
python main.py train
python main.py predict
```

Note: The program may prompt you for input in the terminal.
- When running the full pipeline, it will ask whether you want to run **Predict** (type `yes` or `no`).
- If you choose `yes` (or run `python main.py predict`), it will ask you to enter medical feature values.

Recommended workflow:
- Step 1: Run `main.py` once (this runs EDA and Train and creates all outputs and saves the model).
- Step 2 (optional): When asked, type `y` to run Predict and enter medical data.
  
## 7) Outputs
All generated files are saved into the outputs/ folder.

EDA outputs
- `class_counts.png` — target class distribution (Presence vs Absence of heart disease)
- `hist_*.png` — histograms for numeric features
- `missing_values.csv` — missing values per column
- `target_counts.csv` — counts of Presence vs Absence
- `summary_numeric.csv` — summary statistics
- `means_by_target.csv` — mean numeric values by target class

Training / evaluation outputs
- `model_results.csv` — Accuracy and ROC AUC for each model
- `confusion_matrix_log_reg.png`, `confusion_matrix_random_forest.png`
- `roc_curve_log_reg.png`, `roc_curve_random_forest.png`
- `best_model.joblib` — saved trained model (will be used by prediction script)

## 8) Short explanation of the statistical/ML methods used in the project
Preprocessing
- Numeric columns are scaled using `StandardScaler`
- Categorical columns are one-hot encoded using `OneHotEncoder`

Models
- Logistic Regression (baseline model)
- Random Forest (nonlinear model)

Metrics
- Accuracy
- ROC AUC
- Confusion matrix plots
- ROC curve plots

## 9) Interactive user prediction features
This prediction option loads the saved model (outputs/best_model.joblib), asks the user to enter values using the dataset’s codes, and prints:
- predicted class: Absence or Presence of heart disease
- probability of Presence of heart disease
- a personal message for the user

## 10) Troubleshooting and common issues
1. “FileNotFoundError: Missing file … Heart_Disease_Prediction.csv”
    Solution: Make sure the CSV is located here: data/Heart_Disease_Prediction.csv
2. “ModuleNotFoundError: No module named …”
    This means that the packages are not installed in the Python environment you are using.
    Solution: Run `pip install -r requirements.txt` (if the problem persists, you may need to restart your IDE)
3. “Model not found. Run: python main.py train”
    Solution: Run training first so the model is saved.
























