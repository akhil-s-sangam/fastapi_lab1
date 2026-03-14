import os
import joblib
import numpy as np

# ── Load the model once when the app starts ───────────────────
# This avoids reloading the model on every single request (slow!)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "wine_model.pkl")
model = joblib.load(MODEL_PATH)

# Human-readable labels for each class
LABELS = {0: "Low Quality", 1: "High Quality"}


def run_prediction(features: list[float]) -> dict:
    """
    Takes a list of 11 wine feature values and returns a prediction.

    Parameters:
        features: list of 11 floats (chemical properties of the wine)

    Returns:
        dict with:
          - quality_class : 0 (Low) or 1 (High)
          - label         : 'Low Quality' or 'High Quality'
          - confidence    : probability score between 0.0 and 1.0
    """
    # Reshape to 2D array — sklearn models always expect shape (n_samples, n_features)
    arr = np.array(features).reshape(1, -1)

    # Get the predicted class (0 or 1)
    quality_class = int(model.predict(arr)[0])

    # Get the probability score for the predicted class
    confidence = float(model.predict_proba(arr)[0][quality_class])

    return {
        "quality_class": quality_class,
        "label":         LABELS[quality_class],
        "confidence":    round(confidence, 4),
    }