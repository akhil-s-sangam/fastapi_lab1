# 🍷 FastAPI ML Lab — Wine Quality Classifier

**Student:** Akhil S Sangam
**Modification:** Replaced Iris dataset with UCI Red Wine Quality dataset

---

## Overview

This lab trains a Decision Tree Classifier on the **UCI Red Wine Quality dataset** and serves it as a REST API using **FastAPI** and **Uvicorn**. The model predicts whether a red wine is **Low Quality (0)** or **High Quality (1)** based on 11 chemical properties.

---

## Modifications from Original Lab

| | Original | This Lab |
|---|---|---|
| Dataset | Iris (sklearn built-in) | UCI Red Wine Quality (via URL) |
| Features | 4 | 11 chemical properties |
| Output | Class integer only | Class + Label + Confidence score |
| Extra Endpoints | None | `/health` added |

---

## Project Structure

```
fastapi_lab1/
├── model/
│   └── wine_model.pkl
├── src/
│   ├── __init__.py
│   ├── data.py        ← Pydantic request/response models
│   ├── train.py       ← Train and save the model
│   ├── predict.py     ← Load model and run predictions
│   └── main.py        ← FastAPI app and endpoints
└── requirements.txt
```

---

## Setup

```bash
# Create and activate virtual environment
python -m venv fastapi_lab1_env
source fastapi_lab1_env/bin/activate  # Windows: fastapi_lab1_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt:**
```
fastapi[all]
scikit-learn
numpy
joblib
pandas
```

---

## Running the Lab

```bash
cd src

# Step 1 — Train the model
python train.py

# Step 2 — Start the API
uvicorn main:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Service status |
| POST | `/predict` | Predict wine quality |

---

## Sample Test (Verified ✅)

**Request** → `POST http://127.0.0.1:8000/predict`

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

**Response `200 OK`:**
```json
{
  "quality_class": 0,
  "label": "Low Quality",
  "confidence": 0.8925
}
```

> 🟢 Correctly classified as **Low Quality** with **89.25% confidence**

---

## Model Details

| Property | Value |
|----------|-------|
| Algorithm | Decision Tree Classifier |
| Max Depth | 5 |
| Train/Test Split | 80% / 20% |
| Test Accuracy | ~74.7% |

---

## API Documentation

After starting the server, visit:
```
http://127.0.0.1:8000/docs
```

---

## References
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality)
- [scikit-learn Decision Tree](https://scikit-learn.org/stable/modules/tree.html)
