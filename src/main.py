"""
FASTAPI SERVING APPLICATION - Production-Ready ML Model Serving
================================================================

This application provides a REST API for the Telco Customer Churn model.

Architecture:
- FastAPI: High-performance REST API with automatic OpenAPI docs
- Pydantic: Data validation and automatic schema generation
"""

from fastapi import FastAPI
from pydantic import BaseModel

from src.serving.inference import predict  # Core ML inference logic

# Initialize FastAPI application
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="ML API for predicting customer churn in telecom industry",
    version="1.0.0",
)


# === HEALTH CHECK ENDPOINT ===
@app.get("/")
def root():
    """
    Health check endpoint for monitoring and load balancer health checks.
    """
    return {"status": "ok"}


# === REQUEST DATA SCHEMA ===
class CustomerData(BaseModel):
    """
    Customer data schema for churn prediction (18 features).
    Matches Telco Customer Churn dataset.
    """
    # Demographics
    gender: str                # "Male" or "Female"
    Partner: str               # "Yes" or "No"
    Dependents: str            # "Yes" or "No"

    # Phone services
    PhoneService: str          # "Yes" or "No"
    MultipleLines: str         # "Yes", "No", or "No phone service"

    # Internet services
    InternetService: str       # "DSL", "Fiber optic", or "No"
    OnlineSecurity: str        # "Yes", "No", or "No internet service"
    OnlineBackup: str          # "Yes", "No", or "No internet service"
    DeviceProtection: str      # "Yes", "No", or "No internet service"
    TechSupport: str           # "Yes", "No", or "No internet service"
    StreamingTV: str           # "Yes", "No", or "No internet service"
    StreamingMovies: str       # "Yes", "No", or "No internet service"

    # Account information
    Contract: str              # "Month-to-month", "One year", "Two year"
    PaperlessBilling: str      # "Yes" or "No"
    PaymentMethod: str         # e.g. "Electronic check", "Mailed check", etc.

    # Numeric features
    tenure: int
    MonthlyCharges: float
    TotalCharges: float


# === MAIN PREDICTION API ENDPOINT ===
@app.post("/predict")
def get_prediction(data: CustomerData):
    """
    Main prediction endpoint for customer churn prediction.

    Returns:
    - {"prediction": "Likely to churn"} or {"prediction": "Not likely to churn"}
    - {"error": "..."} if something goes wrong
    """
    try:
        result = predict(data.dict())
        return {"prediction": result}
    except Exception as e:
        return {"error": str(e)}
