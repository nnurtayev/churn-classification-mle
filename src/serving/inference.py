# src/serving/inference.py

"""
Inference pipeline adapted to your project.

- Loads MLflow model from /app/model (Docker) or ./mlruns (local dev)
- Loads feature_columns.txt from the same artifacts directory
- Applies the SAME feature engineering as in training
"""

from pathlib import Path
import os
import glob

import pandas as pd
import mlflow

from src.features.build_features import _map_binary_series  # reuse training logic


# === MODEL LOADING CONFIGURATION ===

MODEL_DIR = Path("/app/model")  # expected in Docker
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

model = None
FEATURE_COLS = []
MODEL_SOURCE = None

# numeric columns for coercion
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def _load_model_and_artifacts():
    """
    Load MLflow model and feature columns.

    1. Try /app/model (for Docker/production)
    2. Fallback: latest ./mlruns/*/*/artifacts/model (local dev)
    3. Load feature_columns.txt from same artifacts directory
    """
    global model, FEATURE_COLS, MODEL_SOURCE

    # 1) Try /app/model only if it actually exists
    if MODEL_DIR.exists():
        try:
            model_candidate = mlflow.pyfunc.load_model(str(MODEL_DIR))
            print("Model loaded successfully from {}".format(MODEL_DIR))
            model = model_candidate
            MODEL_SOURCE = str(MODEL_DIR)
            artifacts_root = MODEL_DIR
        except Exception as e:
            print("Could not load model from /app/model: {}".format(e))
            artifacts_root = None
    else:
        print("/app/model does not exist; using local mlruns instead.")
        artifacts_root = None

    # 2) Local dev fallback
    if model is None:
        pattern = str(MLRUNS_DIR / "*" / "*" / "artifacts" / "model")
        candidates = glob.glob(pattern)
        if not candidates:
            raise RuntimeError(
                "No MLflow model found under {}. "
                "Run the training pipeline first.".format(MLRUNS_DIR)
            )

        latest_model_dir = max(candidates, key=os.path.getmtime)
        print("Loading model from {}".format(latest_model_dir))
        model = mlflow.pyfunc.load_model(latest_model_dir)
        MODEL_SOURCE = latest_model_dir
        artifacts_root = Path(latest_model_dir).parent

    # 3) Load feature column order
    feature_file = artifacts_root / "feature_columns.txt"
    if not feature_file.exists():
        raise RuntimeError(
            "feature_columns.txt not found at {}. "
            "Make sure run_pipeline.py logged it via mlflow.log_text().".format(
                feature_file
            )
        )

    FEATURE_COLS[:] = [
        ln.strip() for ln in feature_file.read_text().splitlines() if ln.strip()
    ]
    print("Loaded {} feature columns from {}".format(len(FEATURE_COLS), feature_file))

    return model, FEATURE_COLS


# Load model + features once at import time
model, FEATURE_COLS = _load_model_and_artifacts()


def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the SAME feature transformations as in training:

    - strip column names
    - coerce numeric columns
    - binary encode 2-category object columns via _map_binary_series
    - one-hot encode multi-category columns (drop_first=True)
    - convert bools to int
    - reindex to FEATURE_COLS
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    # numeric coercion
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # categorical columns
    obj_cols = list(df.select_dtypes(include=["object"]).columns)
    binary_cols = [c for c in obj_cols if df[c].dropna().nunique() == 2]
    multi_cols = [c for c in obj_cols if df[c].dropna().nunique() > 2]

    # binary encoding
    for c in binary_cols:
        original_dtype = df[c].dtype
        df[c] = _map_binary_series(df[c].astype(str))
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].fillna(0).astype(int)
        print("[serve] {}: {} -> binary (0/1)".format(c, original_dtype))

    # bool -> int
    bool_cols = list(df.select_dtypes(include=["bool"]).columns)
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)

    # one-hot encode multi-category
    if multi_cols:
        df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

    # align with training feature schema
    df = df.reindex(columns=FEATURE_COLS, fill_value=0)

    return df


def predict(input_dict: dict) -> str:
    """
    Main prediction entry point used by FastAPI and Streamlit.
    """
    df = pd.DataFrame([input_dict])
    df_enc = _serve_transform(df)

    try:
        preds = model.predict(df_enc)
        if hasattr(preds, "tolist"):
            preds = preds.tolist()

        if isinstance(preds, (list, tuple)) and len(preds) == 1:
            result = preds[0]
        else:
            result = preds
    except Exception as e:
        raise RuntimeError("Model prediction failed: {}".format(e))

    return "Likely to churn" if int(result) == 1 else "Not likely to churn"
