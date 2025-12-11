# src/utils/validate_data.py

from typing import Tuple, List
import pandas as pd


def validate_telco_data(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Data validation for Telco Customer Churn dataset using plain pandas.
    """
    print(" Starting data validation (pandas-based)...")

    failed: List[str] = []

    # === SCHEMA / REQUIRED COLUMNS ===
    required_cols = [
        "customerID",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "InternetService",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    print("    Checking required columns...")
    for col in required_cols:
        if col not in df.columns:
            failed.append(f"missing_column__{col}")

    if failed:
        print(" Missing required columns:", failed)
        return False, failed

    # === BASIC NOT-NULL CHECKS ===
    print("    Checking non-null constraints for key columns...")
    for col in ["customerID", "tenure", "MonthlyCharges"]:
        if df[col].isna().any():
            failed.append(f"null_values_in__{col}")

    # === CATEGORICAL VALUE SET CHECKS ===
    print("    Checking categorical values...")

    def _invalid_values(col: str, allowed: set) -> bool:
        values = set(df[col].dropna().astype(str).unique())
        return not values.issubset(allowed)

    if _invalid_values("gender", {"Male", "Female"}):
        failed.append("invalid_values__gender")

    for col in ["Partner", "Dependents", "PhoneService"]:
        if _invalid_values(col, {"Yes", "No"}):
            failed.append(f"invalid_values__{col}")

    if _invalid_values("Contract", {"Month-to-month", "One year", "Two year"}):
        failed.append("invalid_values__Contract")

    if _invalid_values("InternetService", {"DSL", "Fiber optic", "No"}):
        failed.append("invalid_values__InternetService")

    # === NUMERIC RANGE CHECKS ===
    print("    Checking numeric ranges...")

    def _to_numeric_series(col: str) -> pd.Series:
        """
        Safely cast a column to numeric, coercing bad values to NaN.
        """
        return pd.to_numeric(df[col], errors="coerce")

    def _check_min(col: str, min_value: float):
        s = _to_numeric_series(col)
        if s.dropna().empty:
            failed.append(f"numeric_all_nan__{col}")
            return
        if (s < min_value).any():
            failed.append(f"range_violation__{col}__min_{min_value}")

    def _check_between(col: str, min_value: float, max_value: float | None = None):
        s = _to_numeric_series(col)
        if s.dropna().empty:
            failed.append(f"numeric_all_nan__{col}")
            return
        if (s < min_value).any():
            failed.append(f"range_violation__{col}__min_{min_value}")
        if max_value is not None and (s > max_value).any():
            failed.append(f"range_violation__{col}__max_{max_value}")

    # tenure >= 0 and <= 120
    _check_between("tenure", min_value=0, max_value=120)

    # MonthlyCharges >= 0 and <= 200
    _check_between("MonthlyCharges", min_value=0, max_value=200)

    # TotalCharges >= 0
    _check_min("TotalCharges", min_value=0)

    # === CONSISTENCY: TotalCharges >= MonthlyCharges (mostly) ===
    print("    Checking consistency between TotalCharges and MonthlyCharges...")

    total = _to_numeric_series("TotalCharges")
    monthly = _to_numeric_series("MonthlyCharges")

    mask_valid = total.notna() & monthly.notna()
    inconsistent = (total[mask_valid] < monthly[mask_valid]).sum()
    total_rows = mask_valid.sum()

    if total_rows > 0:
        frac_inconsistent = inconsistent / total_rows
        if frac_inconsistent > 0.05:  # allow up to 5% weird cases
            failed.append("consistency_violation__TotalCharges_vs_MonthlyCharges")

    # === SUMMARY ===
    if not failed:
        print(" Data validation PASSED (all checks successful)")
        success = True
    else:
        print(f" Data validation FAILED with {len(failed)} issues:")
        for f in failed:
            print("   •", f)
        success = False

    return success, failed
