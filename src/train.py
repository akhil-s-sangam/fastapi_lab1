import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Step 1: Load the Wine Quality dataset from the web ────────
# This is the classic red wine dataset from UCI Machine Learning Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=";")

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"   Quality score range: {df['quality'].min()} – {df['quality'].max()}")

# ── Step 2: Convert quality score → binary label ─────────────
# Original scores go from 3 to 8.
# We simplify: scores 1-5 → Low Quality (0), scores 6-10 → High Quality (1)
df["quality_class"] = (df["quality"] >= 6).astype(int)
print(f"   Class distribution:\n{df['quality_class'].value_counts().to_string()}")

# ── Step 3: Separate features (X) and label (y) ──────────────
X = df.drop(columns=["quality", "quality_class"])  # all chemical features
y = df["quality_class"]                             # our new binary label

# ── Step 4: Split into training and testing sets ─────────────
# 80% of data is used for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Step 5: Train a Decision Tree Classifier ─────────────────
# max_depth=5 keeps the tree simple and avoids overfitting
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# ── Step 6: Evaluate the model on unseen test data ───────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model trained successfully!")
print(f"   Test accuracy: {acc:.4f}  ({acc*100:.1f}%)")

# ── Step 7: Save the trained model to disk ───────────────────
model_dir  = os.path.join(os.path.dirname(__file__), "..", "model")
model_path = os.path.join(model_dir, "wine_model.pkl")
os.makedirs(model_dir, exist_ok=True)

joblib.dump(model, model_path)
print(f"   Model saved to: {model_path}")