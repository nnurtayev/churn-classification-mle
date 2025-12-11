# src/utils/mlflow_config.py
from pathlib import Path
import mlflow

# Go from src/utils/mlflow_config.py → src/utils → src → PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def setup_mlflow(experiment_name: str = "churn_classification"):
    """
    Configure MLflow to use a local mlruns directory under the project root.
    """
    tracking_dir = PROJECT_ROOT / "mlruns"
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(experiment_name)
