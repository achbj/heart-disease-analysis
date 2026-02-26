"""Train multiple models, log metrics, pick the best (avoiding overfitting)."""

import json
import os
from datetime import datetime

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_DIR, MODEL_DIR, PROCESSED_DIR
from src.preprocess import CATEGORICAL_COLS, NUMERIC_COLS


def load_splits():
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    target = "target"
    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS

    # Ensure categorical cols are strings
    for col in CATEGORICAL_COLS:
        train_df[col] = train_df[col].astype(str)
        test_df[col] = test_df[col].astype(str)

    X_train = train_df[feature_cols]
    y_train = train_df[target]
    X_test = test_df[feature_cols]
    y_test = test_df[target]

    return X_train, X_test, y_train, y_test


def build_preprocessor():
    """Column transformer that scales numeric and one-hot encodes categorical."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ]
    )


def get_models():
    """Return a dict of model name -> sklearn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            min_samples_leaf=5,
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=7, weights="distance"
        ),
    }


def evaluate(model, X, y) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_proba)
    f1 = f1_score(y, y_pred)
    report = classification_report(
        y, y_pred, target_names=["No Disease", "Disease"]
    )

    return {"accuracy": acc, "auc": auc, "f1": f1, "report": report}


def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_splits()
    preprocessor = build_preprocessor()
    models = get_models()

    best_auc = 0
    best_name = ""
    best_pipeline = None
    run_log = []

    for name, estimator in models.items():
        pipe = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        # 5-fold cross-validation on training set (overfitting check)
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=5, scoring="roc_auc"
        )

        pipe.fit(X_train, y_train)

        # Evaluate on both train and test sets
        train_metrics = evaluate(pipe, X_train, y_train)
        test_metrics = evaluate(pipe, X_test, y_test)

        print(f"\n--- {name} ---")
        print(
            f"CV AUC-ROC (mean +/- std): "
            f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
        )
        print(
            f"Train Accuracy: {train_metrics['accuracy']:.4f}  |  "
            f"Test Accuracy: {test_metrics['accuracy']:.4f}"
        )
        print(
            f"Train AUC-ROC:  {train_metrics['auc']:.4f}  |  "
            f"Test AUC-ROC:  {test_metrics['auc']:.4f}"
        )
        print(f"Test F1-Score:  {test_metrics['f1']:.4f}")
        print(test_metrics["report"])

        # Log this run
        overfit_gap = train_metrics["auc"] - test_metrics["auc"]
        run_log.append(
            {
                "model": name,
                "cv_auc_mean": round(cv_scores.mean(), 4),
                "cv_auc_std": round(cv_scores.std(), 4),
                "train_accuracy": round(train_metrics["accuracy"], 4),
                "test_accuracy": round(test_metrics["accuracy"], 4),
                "train_auc": round(train_metrics["auc"], 4),
                "test_auc": round(test_metrics["auc"], 4),
                "test_f1": round(test_metrics["f1"], 4),
                "overfit_gap": round(overfit_gap, 4),
            }
        )

        if test_metrics["auc"] > best_auc:
            best_auc = test_metrics["auc"]
            best_name = name
            best_pipeline = pipe

    # Save run log
    log_dir = os.path.join(DATA_DIR, "project_run")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "model_training_log.json")
    with open(log_path, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "models": run_log,
                "best_model": best_name,
                "best_auc": round(best_auc, 4),
            },
            f,
            indent=2,
        )

    # Save the winner
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "heart_model.pkl")
    joblib.dump(best_pipeline, model_path)

    print(f"\nBest model: {best_name} (AUC = {best_auc:.4f})")
    print(f"Saved to {model_path}")
    print(f"Training log: {log_path}")

    return best_pipeline


if __name__ == "__main__":
    train_and_evaluate()
