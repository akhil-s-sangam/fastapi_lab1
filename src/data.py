from pydantic import BaseModel


class WineData(BaseModel):
    """
    Input features for Wine Quality prediction.
    These are the chemical properties of the wine sample.
    All values should be floats (decimal numbers).
    """
    fixed_acidity: float          # e.g. 7.4
    volatile_acidity: float       # e.g. 0.70
    citric_acid: float            # e.g. 0.00
    residual_sugar: float         # e.g. 1.9
    chlorides: float              # e.g. 0.076
    free_sulfur_dioxide: float    # e.g. 11.0
    total_sulfur_dioxide: float   # e.g. 34.0
    density: float                # e.g. 0.9978
    ph: float                     # e.g. 3.51
    sulphates: float              # e.g. 0.56
    alcohol: float                # e.g. 9.4


class WineResponse(BaseModel):
    """
    Response returned by the API after a prediction.
    quality_class : 0 = Low Quality, 1 = High Quality
    label         : human-readable string
    confidence    : how confident the model is (0.0 to 1.0)
    """
    quality_class: int
    label: str
    confidence: float