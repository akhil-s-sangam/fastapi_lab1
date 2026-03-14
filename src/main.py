from fastapi import FastAPI, HTTPException
from data import WineData, WineResponse
from predict import run_prediction

# ── Create the FastAPI app instance ──────────────────────────
app = FastAPI(
    title="🍷 Wine Quality Classifier API",
    description=(
        "Predicts whether a red wine is **Low Quality (0)** or **High Quality (1)** "
        "based on its chemical properties. "
        "Trained on the UCI Red Wine Quality dataset using a Decision Tree."
    ),
    version="1.0.0",
)


# ── Endpoint 1: Root — simple health check ───────────────────
@app.get("/")
async def root():
    """Check that the API is running."""
    return {"message": "🍷 Wine Quality Classifier API is running!"}


# ── Endpoint 2: Health check ─────────────────────────────────
@app.get("/health")
async def health():
    """Returns the current status of the service."""
    return {"status": "ok"}


# ── Endpoint 3: Prediction ────────────────────────────────────
@app.post("/predict", response_model=WineResponse)
async def predict(data: WineData):
    """
    Predict the quality class of a red wine sample.

    **Input:** 11 chemical features of the wine (see schema below).

    **Output:**
    - `quality_class` : **0** = Low Quality, **1** = High Quality
    - `label`         : Human-readable class name
    - `confidence`    : Model confidence score (0.0 – 1.0)

    **Example input (Low Quality wine):**
    ```json
    {
      "fixed_acidity": 7.4,
      "volatile_acidity": 0.70,
      "citric_acid": 0.00,
      "residual_sugar": 1.9,
      "chlorides": 0.076,
      "free_sulfur_dioxide": 11.0,
      "total_sulfur_dioxide": 34.0,
      "density": 0.9978,
      "ph": 3.51,
      "sulphates": 0.56,
      "alcohol": 9.4
    }
    ```
    """
    try:
        # Pull all feature values from the request body in the correct order
        features = [
            data.fixed_acidity,
            data.volatile_acidity,
            data.citric_acid,
            data.residual_sugar,
            data.chlorides,
            data.free_sulfur_dioxide,
            data.total_sulfur_dioxide,
            data.density,
            data.ph,
            data.sulphates,
            data.alcohol,
        ]
        result = run_prediction(features)
        return WineResponse(**result)

    except Exception as e:
        # If anything goes wrong, return a clear error message
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")