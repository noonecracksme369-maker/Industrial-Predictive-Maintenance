"""Train a compact demo model; optionally train from official UCI AI4I CSV."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model.joblib"
FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
NUMERIC = FEATURES[1:]
TARGET = "Machine failure"

def make_demo_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300.0, 2.0, n).clip(295, 305)
    process = (air + rng.normal(10.0, 1.5, n)).clip(305, 315)
    rpm = rng.normal(1500, 250, n).clip(800, 3000)
    torque = (40000 / np.maximum(rpm, 400) + rng.normal(18, 8, n)).clip(3, 80)
    wear = rng.uniform(0, 250, n)
    type_bias = np.where(types == "H", 0.15, np.where(types == "M", 0.06, 0.0))
    # Artificial benchmark label rule with stochastic overlap. Not official UCI labels.
    logit = (-3.8 + 0.045 * (torque - 40) + 0.018 * (wear - 120)
             + 0.012 * (process - 310) + 0.0014 * (1500 - rpm)
             + 0.5 * type_bias + rng.normal(0, 0.9, n))
    p = 1 / (1 + np.exp(-logit))
    failure = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"Type": types, "Air temperature [K]": air,
                        "Process temperature [K]": process, "Rotational speed [rpm]": rpm,
                        "Torque [Nm]": torque, "Tool wear [min]": wear,
                        TARGET: failure})

def train(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        # If UCI repository's original file uses target columns, exclude leakage columns.
        df = df.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"], errors="ignore")
        if TARGET not in df:
            raise ValueError(f"CSV must contain target column: {TARGET}")
        df = df.dropna(subset=[TARGET])
        df[TARGET] = df[TARGET].astype(int)
        data_source = "user-provided AI4I CSV"
    else:
        df = make_demo_data()
        data_source = "generated educational benchmark (not official UCI labels)"
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["Type"])
    ])
    model = Pipeline([("prep", prep), ("rf", RandomForestClassifier(n_estimators=160, max_depth=12, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    metrics = {"accuracy": round(float(accuracy_score(y_test, pred)), 4),
               "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
               "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
               "f1_score": round(float(f1_score(y_test, pred, zero_division=0)), 4),
               "confusion_matrix": cm, "test_rows": int(len(y_test)),
               "data_source": data_source}
    artifact = {"model": model, "metrics": metrics, "data_source": data_source, "features": FEATURES}
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
    print(metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Optional AI4I CSV to train on")
    args = parser.parse_args()
    train(args.csv)
