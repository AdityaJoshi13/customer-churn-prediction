"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Telco-Customer-Churn.csv"
DB_PATH = DATA_DIR / "telco.db"
SQL_FEATURES = ROOT / "sql" / "features.sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

TARGET = "churn"
ID_COL = "customerID"

CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_bucket",
]
NUMERIC = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "num_addon_services", "num_protection_services", "avg_monthly_spend",
    "charge_increase", "is_auto_pay", "is_month_to_month", "has_family",
]
