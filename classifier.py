"""Train, evaluate, and export the Spam Guard classification models.

Expected input: spam.csv in the same folder as this script, with columns
v1 (ham/spam label) and v2 (message text), as in the SMS Spam Collection.

New model artifacts are written to ./models/ and do not overwrite the older
root-level .pkl files used by the previous version of the application.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from preprocessing import clean_text
from settings import SPAM_DECISION_LEVEL

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_FEATURES = 5000

# The decision policy is imported from settings.py so training and inference share it.


def load_dataset(dataset_path: Path) -> tuple[pd.Series, pd.Series]:
    """Load and validate the SMS Spam Collection CSV."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Place the SMS Spam Collection file named 'spam.csv' next to classifier.py."
        )

    dataframe = pd.read_csv(dataset_path, encoding="latin-1")
    required_columns = {"v1", "v2"}
    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            "The dataset must contain columns 'v1' (label) and 'v2' (message). "
            f"Found columns: {list(dataframe.columns)}"
        )

    dataframe = dataframe[["v1", "v2"]].dropna().copy()
    dataframe["v1"] = dataframe["v1"].astype(str).str.strip().str.lower()
    dataframe["v2"] = dataframe["v2"].astype(str)
    dataframe = dataframe[dataframe["v1"].isin(["ham", "spam"])].copy()

    if dataframe.empty:
        raise ValueError("No usable ham/spam rows were found in spam.csv.")

    labels = dataframe["v1"].map({"ham": 0, "spam": 1}).astype(int)
    messages = dataframe["v2"].apply(clean_text)

    if labels.nunique() != 2:
        raise ValueError("The dataset must contain both ham and spam examples.")

    return messages, labels


def predict_at_spam_threshold(model, features, threshold: float = SPAM_DECISION_LEVEL):
    """Classify spam when the model's class-1 probability reaches threshold.

    This keeps held-out evaluation aligned with the decision rule used by the
    Streamlit dashboard. It also avoids relying on the estimator's default
    ``predict`` cut-off, which may not match the application's operating point.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The spam decision threshold must be between 0 and 1.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected model does not support predict_proba().")

    class_labels = list(model.classes_)
    if 1 not in class_labels:
        raise ValueError("The trained model does not contain the spam class (label 1).")

    spam_index = class_labels.index(1)
    spam_probabilities = model.predict_proba(features)[:, spam_index]
    return (spam_probabilities >= threshold).astype(int)


def calculate_metrics(y_true: pd.Series, predictions) -> dict:
    """Return common binary-classification metrics for the spam class (1)."""
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "spam_precision": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "spam_recall": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "spam_f1": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "actual_ham_predicted_ham": int(matrix[0, 0]),
            "actual_ham_predicted_spam": int(matrix[0, 1]),
            "actual_spam_predicted_ham": int(matrix[1, 0]),
            "actual_spam_predicted_spam": int(matrix[1, 1]),
        },
    }


def print_model_report(name: str, y_test: pd.Series, predictions) -> dict:
    metrics = calculate_metrics(y_test, predictions)
    matrix = metrics["confusion_matrix"]

    print("\n" + "=" * 72)
    print(name.upper())
    print("=" * 72)
    print(f"Accuracy          : {metrics['accuracy'] * 100:.2f}%")
    print(f"Spam precision    : {metrics['spam_precision']:.4f}")
    print(f"Spam recall       : {metrics['spam_recall']:.4f}")
    print(f"Spam F1-score     : {metrics['spam_f1']:.4f}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print("                 Predicted ham  Predicted spam")
    print(
        "Actual ham      "
        f"{matrix['actual_ham_predicted_ham']:>13}  "
        f"{matrix['actual_ham_predicted_spam']:>14}"
    )
    print(
        "Actual spam     "
        f"{matrix['actual_spam_predicted_ham']:>13}  "
        f"{matrix['actual_spam_predicted_spam']:>14}"
    )
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=[0, 1], target_names=["Ham", "Spam"], zero_division=0))
    return metrics


def export_artifacts(vectorizer, trained_models: dict, metrics: dict) -> None:
    """Write a complete new artifact set without touching legacy .pkl files."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".training-", dir=MODELS_DIR))

    try:
        joblib.dump(vectorizer, staging_dir / "vectorizer.joblib")
        for model_key, model in trained_models.items():
            joblib.dump(model, staging_dir / f"{model_key}.joblib")

        with (staging_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)

        # Files are promoted only after every model and the vectorizer are saved.
        for artifact in staging_dir.iterdir():
            os.replace(artifact, MODELS_DIR / artifact.name)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def main() -> None:
    print("SPAM GUARD — MODEL TRAINING AND EVALUATION")
    print("Loading dataset...")
    messages, labels = load_dataset(DATASET_PATH)

    total_count = len(labels)
    ham_count = int((labels == 0).sum())
    spam_count = int((labels == 1).sum())
    print(f"Total messages : {total_count}")
    print(f"Ham messages   : {ham_count} ({ham_count / total_count * 100:.1f}%)")
    print(f"Spam messages  : {spam_count} ({spam_count / total_count * 100:.1f}%)")

    # Split the cleaned text BEFORE fitting TF-IDF. This prevents information
    # from the test set from influencing the vocabulary or IDF values.
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=MAX_FEATURES,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print(f"\nTraining messages : {X_train.shape[0]}")
    print(f"Testing messages  : {X_test.shape[0]}")
    print(f"TF-IDF features   : {X_train.shape[1]}")
    print("\nTraining models...")
    print("Evaluation decision rule: spam when estimated spam probability meets the configured operating level.")

    models = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=128,
            learning_rate_init=0.001,
            max_iter=60,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=6,
            random_state=RANDOM_STATE,
        ),
    }

    # MLPClassifier in scikit-learn 1.7+ accepts sample_weight. Balanced
    # weights reduce the effect of the ham/spam class-count imbalance.
    mlp_sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    from datetime import date

    metrics = {
        "report_source": "Generated locally by classifier.py",
        "evaluation_date": date.today().isoformat(),
        "dataset_rows": total_count,
        "ham_messages": ham_count,
        "spam_messages": spam_count,
        "training_rows": int(len(y_train)),
        "testing_rows": int(len(y_test)),
        "test_ham": int((y_test == 0).sum()),
        "test_spam": int((y_test == 1).sum()),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "tfidf_max_features": MAX_FEATURES,
        # Evaluation predictions use the same application decision setting.
        "spam_decision_level": SPAM_DECISION_LEVEL,
        "decision_rule": "Classify as spam when estimated probability for class 1 is >= spam_decision_level.",
        "threshold_note": (
            "The lower decision setting is used to increase sensitivity to the minority "
            "spam class. It may increase false positives and is not a substitute for "
            "training-time class balancing or threshold-optimization experiments."
        ),
        "tfidf_configuration": {
            "stop_words": "english",
            "max_features": MAX_FEATURES,
            "ngram_range": [1, 1],
            "norm": "l2",
            "use_idf": True,
            "smooth_idf": True,
        },
        "training_parameters": {
            "naive_bayes": {"alpha": 1.0, "fit_prior": True, "class_prior": None},
            "logistic_regression": {"class_weight": "balanced", "max_iter": 1000, "solver": "lbfgs", "C": 1.0, "random_state": RANDOM_STATE},
            "mlp": {"hidden_layer_sizes": [32], "activation": "relu", "solver": "adam", "alpha": 0.0001, "batch_size": 128, "learning_rate_init": 0.001, "max_iter": 60, "early_stopping": True, "validation_fraction": 0.10, "n_iter_no_change": 6, "random_state": RANDOM_STATE, "sample_weight": "balanced"},
        },
        "mlp_configuration": {
            "hidden_layer_sizes": [32],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "batch_size": 128,
            "learning_rate_init": 0.001,
            "max_iter": 60,
            "early_stopping": True,
            "validation_fraction": 0.10,
            "n_iter_no_change": 6,
            "random_state": RANDOM_STATE,
            "sample_weight": "balanced",
        },
        "models": {},
    }

    for model_key, model in models.items():
        print(f"\nTraining {model_key.replace('_', ' ').title()}...")
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            if model_key == "mlp":
                model.fit(X_train, y_train, sample_weight=mlp_sample_weights)
            else:
                model.fit(X_train, y_train)

        convergence_messages = [
            str(item.message)
            for item in caught_warnings
            if issubclass(item.category, ConvergenceWarning)
        ]
        if convergence_messages:
            print("Note: the estimator reached its iteration limit before full convergence.")
            for message in convergence_messages:
                print(f"  {message}")

        # Evaluate using the same spam-probability decision setting as the app.
        predictions = predict_at_spam_threshold(model, X_test, SPAM_DECISION_LEVEL)
        model_metrics = print_model_report(model_key.replace("_", " "), y_test, predictions)
        if model_key == "mlp":
            model_metrics["training_iterations"] = int(model.n_iter_)
            model_metrics["best_validation_score"] = (
                float(model.best_validation_score_)
                if model.best_validation_score_ is not None
                else None
            )
        metrics["models"][model_key] = model_metrics

    print("\nSaving the new models into the 'models' folder...")
    export_artifacts(vectorizer, models, metrics)

    print("\nTRAINING COMPLETE")
    print(f"New artifacts saved to: {MODELS_DIR}")
    print("The older root-level .pkl files were not modified.")
    print("Evaluation metrics saved to: models/evaluation_metrics.json")
    print("Evaluation predictions use the same internal decision setting as the dashboard.")
    print("To use the new models, restart the Streamlit application.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}")
        raise
