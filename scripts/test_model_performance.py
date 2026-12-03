# tests/test_model_performance.py
# Checks that the registered model still performs well on the holdout (test) data.

import os
import json
import pickle

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, f1_score, recall_score

# Same server and model as the pipeline (set the MLFLOW_TRACKING_URI environment variable to override)
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/')
MODEL_NAME = 'yt_chrome_plugin_model'
MODEL_ALIAS = 'staging'

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
HOLDOUT_DATA_PATH = os.path.join(ROOT_DIR, 'data', 'interim', 'test_processed.csv')

# Minimum scores the model must reach. These are safety floors, not targets: set them a little below
# the scores in reports/metrics.json, so a real drop in quality fails the test but normal variation does not.
MIN_ACCURACY = 0.70
MIN_MACRO_F1 = 0.70
MIN_CLASS_RECALL = 0.60     # every single class (negative, neutral, positive) must be found at least this often


def get_artifact(version, artifact_path: str, local_path: str) -> str:
    """Download a file from the MLflow run that produced this model version (local file as the fallback)."""
    try:
        return mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path=artifact_path)
    except Exception:
        return os.path.join(ROOT_DIR, local_path)


def test_model_performance():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Load the model with the 'staging' alias, and the vectorizer and label map of the same run
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model = mlflow.sklearn.load_model(f'models:/{MODEL_NAME}@{MODEL_ALIAS}')

    with open(get_artifact(version, 'vectorizer/vectorizer.pkl', 'models/vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    with open(get_artifact(version, 'label_map.json', 'models/label_map.json')) as f:
        label_info = json.load(f)
    label_map = {int(original): model_label for original, model_label in label_info['label_map'].items()}   # -1, 0, 1 -> 2, 0, 1
    class_names = {int(label): name for label, name in label_info['class_names'].items()}

    # Load the holdout data (needs the DVC data: run `dvc pull` or `dvc repro` first)
    assert os.path.exists(HOLDOUT_DATA_PATH), f"{HOLDOUT_DATA_PATH} not found: run `dvc pull` or `dvc repro` first"
    holdout = pd.read_csv(HOLDOUT_DATA_PATH)
    X_holdout_raw = holdout['clean_comment'].fillna('')
    y_holdout = holdout['category'].map(label_map)
    assert not y_holdout.isna().any(), "Found labels that are not in the label map"

    # Vectorize and predict (the model takes the sparse matrix directly)
    y_pred = model.predict(vectorizer.transform(X_holdout_raw))

    # Scores
    accuracy = accuracy_score(y_holdout, y_pred)
    macro_f1 = f1_score(y_holdout, y_pred, average='macro')
    labels = sorted(class_names)
    recalls = dict(zip(labels, recall_score(y_holdout, y_pred, labels=labels, average=None, zero_division=0)))

    print(f"Model '{MODEL_NAME}' version {version.version} on {len(holdout)} holdout comments:")
    print(f"  accuracy {accuracy:.4f} | macro F1 {macro_f1:.4f}")
    for label in labels:
        print(f"  recall {class_names[label]}: {recalls[label]:.4f}")

    # The model must meet the minimum scores
    assert accuracy >= MIN_ACCURACY, f"Accuracy should be at least {MIN_ACCURACY}, got {accuracy:.4f}"
    assert macro_f1 >= MIN_MACRO_F1, f"Macro F1 should be at least {MIN_MACRO_F1}, got {macro_f1:.4f}"
    for label in labels:
        assert recalls[label] >= MIN_CLASS_RECALL, \
            f"Recall of '{class_names[label]}' should be at least {MIN_CLASS_RECALL}, got {recalls[label]:.4f}"
