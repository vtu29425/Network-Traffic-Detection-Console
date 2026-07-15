"""
train_model.py
Cleans, scales, and trains the Network Intrusion Detection model on nsl_kdd_dataset.csv.

Pipeline steps:
  1. Load data, drop exact duplicate rows, confirm no missing values.
  2. Split into features (X) and the correct target column (y = 'label').
  3. Scale features with StandardScaler (zero mean, unit variance).
  4. Train a RandomForestClassifier on the scaled features.
  5. Save model + scaler + feature metadata as one bundle (model.pkl).

NOTE ON A PREVIOUS BUG: an earlier version of this model had its `classes_`
full of raw decimal values instead of real labels (DoS/Probe/R2L/U2R/normal).
That happens when a continuous feature column is accidentally passed as `y`
instead of the real target column. This script explicitly uses df['label'].
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

DATA_PATH = "nsl_kdd_dataset.csv"
MODEL_PATH = "model.pkl"


def main():
    df = pd.read_csv(DATA_PATH)

    # --- Cleaning ---
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"Removed {removed} duplicate row(s). Missing values: {df.isnull().sum().sum()}")

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Scaling + model, as one pipeline so app.py can just call .predict() ---
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=30, max_depth=12, random_state=42, n_jobs=-1
        )),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    print("Classes:", list(pipeline.named_steps["classifier"].classes_))

    # Raw (unscaled) stats per feature, used by the web form to build
    # sensible Low/Medium/High choices and validate input ranges.
    feature_stats = {
        col: {
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "mean": float(X[col].mean()),
            "q25": float(X[col].quantile(0.25)),
            "q50": float(X[col].quantile(0.50)),
            "q75": float(X[col].quantile(0.75)),
        }
        for col in X.columns
    }

    # Grab one real, correctly-classified example row per class. These are used
    # by the web app as one-click "Try an example" buttons, so a non-technical
    # user never has to guess at raw feature values themselves.
    preds_all = pipeline.predict(X)
    correct_mask = preds_all == y.values
    examples = {}
    for cls in pipeline.named_steps["classifier"].classes_:
        subset = X[(y.values == cls) & correct_mask]
        if len(subset) > 0:
            examples[cls] = {col: float(subset.iloc[0][col]) for col in X.columns}

    joblib.dump(
        {
            "model": pipeline,
            "feature_names": list(X.columns),
            "feature_stats": feature_stats,
            "classes": list(pipeline.named_steps["classifier"].classes_),
            "examples": examples,
        },
        MODEL_PATH,
    )
    print(f"Saved cleaned + scaled model to {MODEL_PATH} with {len(examples)} example rows")


if __name__ == "__main__":
    main()
