#!/usr/bin/env python3
"""
Runs sequentially:
  load -> validate -> preprocess -> feature engineering -> tune -> train + log to MLflow
"""

import os
import sys
import time
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

# === Fix import path for local modules ===
# scripts/run_pipeline.py -> .. -> project root, where src/ is located
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

# Local modules - Core pipeline components
from src.data.load_data import load_raw_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.validate_data import validate_telco_data
from src.utils.mlflow_config import setup_mlflow
from src.models.tune import tune_model   # Optuna tuning


def main(args: argparse.Namespace) -> None:
    """
    Main training pipeline function that orchestrates the complete ML workflow.
    """

    # === MLflow Setup (local file-based store under PROJECT_ROOT/mlruns) ===
    setup_mlflow(experiment_name=args.experiment)

    with mlflow.start_run():
        # Log high-level config
        mlflow.log_param("model_family", "xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        # ===== 1. LOAD + VALIDATE =====
        print("Loading data...")
        df = load_raw_data()
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        print("Validating data quality...")
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))

        if not is_valid:
            mlflow.log_text(
                json.dumps(failed, indent=2),
                artifact_file="failed_expectations.json",
            )
            raise ValueError(f"Data quality check failed. Issues: {failed}")
        print("Data validation passed.")

        # ===== 2. PREPROCESS =====
        print("Preprocessing data...")
        df = preprocess_data(df, target_col=args.target)

        processed_path = PROJECT_ROOT / "data" / "processed" / "telco_churn_processed.csv"
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
        print(f"Processed dataset saved to {processed_path} | Shape: {df.shape}")

        # also log processed data into mlruns
        mlflow.log_artifact(str(processed_path), artifact_path="data")

        # ===== 3. FEATURE ENGINEERING =====
        print("Building features...")
        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")

        df_enc = build_features(df, target_col=target)

        # Make sure any bool columns are ints
        bool_cols = df_enc.select_dtypes(include=["bool"]).columns.tolist()
        if bool_cols:
            df_enc[bool_cols] = df_enc[bool_cols].astype(int)
        print(f"Feature engineering completed: {df_enc.shape[1]} features")

        # ===== 3.5. HYPERPARAMETER TUNING (OPTUNA) =====
        print("Tuning XGBoost hyperparameters with Optuna (3-fold CV, scoring=recall)...")
        X_full = df_enc.drop(columns=[target])
        y_full = df_enc[target]

        tune_start = time.time()
        best_params = tune_model(X_full, y_full)
        tuning_time = time.time() - tune_start
        mlflow.log_metric("tuning_time", tuning_time)

        print(f"Tuning completed in {tuning_time:.2f} seconds.")
        print(f"Best hyperparameters from Optuna: {best_params}")

        # log tuned params as MLflow params
        for k, v in best_params.items():
            mlflow.log_param(f"optuna_{k}", v)

        # ===== SAVE FEATURE / PREPROCESSING METADATA TO MLFLOW ARTIFACTS =====
        feature_cols = list(X_full.columns)

        # 1) feature_columns.txt (direct text artifact)
        mlflow.log_text("\n".join(feature_cols), artifact_file="feature_columns.txt")

        # 2) preprocessing.pkl (via temporary file, only ends up in mlruns)
        preprocessing_artifact = {
            "feature_columns": feature_cols,
            "target": target,
        }
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
            tmp_path = tmp.name
        joblib.dump(preprocessing_artifact, tmp_path)
        mlflow.log_artifact(tmp_path)
        os.remove(tmp_path)

        print(f"Saved {len(feature_cols)} feature columns and preprocessing.pkl into MLflow artifacts.")

        # ===== 4. TRAIN / TEST SPLIT =====
        print("Splitting data into train and test...")
        X_train, X_test, y_train, y_test = train_test_split(
            X_full,
            y_full,
            test_size=args.test_size,
            stratify=y_full,
            random_state=42,
        )
        print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

        # ===== 5. CLASS IMBALANCE HANDLING =====
        neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
        scale_pos_weight = neg / pos
        print(f"Class imbalance ratio (neg/pos): {neg}/{pos} = {scale_pos_weight:.2f}")

        # ===== 6. FINAL MODEL TRAINING WITH BEST PARAMS =====
        print("Training XGBoost model with tuned hyperparameters...")

        # best_params already includes the main xgboost hyperparameters
        model_params = best_params.copy()
        model_params["scale_pos_weight"] = scale_pos_weight

        model = XGBClassifier(**model_params)

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        mlflow.log_metric("train_time", train_time)
        print(f"Model trained in {train_time:.2f} seconds.")

        # ===== 7. EVALUATION =====
        print("Evaluating model performance...")
        t1 = time.time()
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric("pred_time", pred_time)

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba)

        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        print("Model Performance:")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall:    {recall:.3f}")
        print(f"  F1 Score:  {f1:.3f}")
        print(f"  ROC AUC:   {roc_auc:.3f}")
        print("\nDetailed classification report:")
        print(classification_report(y_test, y_pred, digits=3))

        # ===== 8. SAVE MODEL TO MLFLOW (UNDER THIS RUN) =====
        print("Saving model to MLflow artifacts (model/)...")
        mlflow.sklearn.log_model(model, artifact_path="model")
        print("Model logged under 'model/' in this MLflow run.")

        # Summary
        print("\nPerformance Summary:")
        print(f"  Tuning time:   {tuning_time:.2f}s")
        print(f"  Training time: {train_time:.2f}s")
        print(f"  Inference time:{pred_time:.4f}s")
        if pred_time > 0:
            print(f"  Samples per second: {len(X_test) / pred_time:.0f}")
        print("\nPipeline run completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run churn pipeline with XGBoost + Optuna + MLflow (artifacts only in mlruns)"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=False,
        default="data/raw/Telco-Customer-Churn.csv",
        help="path to CSV (currently ignored; load_raw_data() handles path)",
    )
    parser.add_argument("--target", type=str, default="Churn")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--experiment", type=str, default="Telco Churn")

    args = parser.parse_args()
    main(args)
