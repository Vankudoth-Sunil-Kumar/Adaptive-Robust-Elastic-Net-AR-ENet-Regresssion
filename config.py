"""
Central configuration for reproducible regression benchmarks.
IIT Patna - IMPACT Lab Guidelines Compliant.
"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Evaluation protocol settings
N_SEEDS = int(os.environ.get("N_SEEDS", 10))
SEEDS = list(range(N_SEEDS))
TEST_SIZE = 0.20          # 80% train / 20% test
CV_FOLDS = 5              # 5-fold cross-validation inside train split only
RANDOM_STATE = 42

# Primary evaluation metrics requested in assignment
METRIC_NAMES = ["MSE", "MAE", "RMSE", "R2", "Adj_R2"]

# Dataset configurations
DATASETS = {
    "diabetes": {
        "file": DATA_DIR / "diabetes_regression.csv",
        "target": "target",
        "description": "Diabetes Progression Dataset (Efron et al. 2004, 442 patients, 10 clinical features)",
        "unit": "Disease progression score",
    },
    "housing": {
        "file": DATA_DIR / "housing.csv",
        "target": "target",
        "description": "California Housing Dataset (Pace & Barry 1997, 20640 samples, 8 demographic & geographic features)",
        "unit": "Median House Value ($100k)",
    },
    "nonlinear_kinetics": {
        "file": DATA_DIR / "nonlinear_kinetics.csv",
        "target": "target",
        "description": "Nonlinear Biochemical Kinetics (1500 samples, 10 substrate/enzyme features, 4% heavy-tailed outliers)",
        "unit": "Reaction rate",
    },
    "concrete": {
        "file": DATA_DIR / "concrete.csv",
        "target": "csMPa",
        "description": "Concrete Compressive Strength (Yeh 1998, 1030 samples, 8 mixture ingredients & curing age)",
        "unit": "Compressive strength (MPa)",
    }
}
