# tests/test_model_loading.py
# Checks that the registered model can be loaded from the MLflow Model Registry.

import os

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import pytest
from mlflow.tracking import MlflowClient

# Same server as the pipeline (set the MLFLOW_TRACKING_URI environment variable to override)
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/'))

# Models are marked with an alias (e.g. "staging") by register_model.py; stages no longer exist in recent MLflow versions
@pytest.mark.parametrize("model_name, alias", [
    ("yt_chrome_plugin_model", "staging"),
])
def test_load_model_with_alias(model_name, alias):
    client = MlflowClient()

    # Get the model version that has this alias (fails with a clear error if there is none)
    version = client.get_model_version_by_alias(model_name, alias)
    assert version is not None, f"No model found with the '{alias}' alias for '{model_name}'"

    model_uri = f"models:/{model_name}@{alias}"

    # 1) Generic MLflow format (this is what MLflow's own serving uses)
    model = mlflow.pyfunc.load_model(model_uri)
    assert model is not None, "Model failed to load with mlflow.pyfunc"

    # 2) Scikit-learn format (this is what the Flask app uses)
    sk_model = mlflow.sklearn.load_model(model_uri)
    assert hasattr(sk_model, "predict"), "Loaded model has no predict method"

    print(f"Model '{model_name}' version {version.version} loaded successfully with alias '{alias}'.")
