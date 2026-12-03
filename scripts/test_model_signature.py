# tests/test_model_signature.py
# Checks the model's schema (signature): which input shape it expects and which output it gives.

import os
import json
import pickle

import mlflow
import mlflow.artifacts
import mlflow.pyfunc
import mlflow.sklearn
import pytest
from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient

# Same server and model as the pipeline (set the MLFLOW_TRACKING_URI environment variable to override)
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/')
MODEL_NAME = 'yt_chrome_plugin_model'
MODEL_ALIAS = 'staging'
MODEL_URI = f'models:/{MODEL_NAME}@{MODEL_ALIAS}'

# Used only if the vectorizer / label map cannot be downloaded from the MLflow run
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


@pytest.fixture(scope='module')
def registered_model():
    """The model with the 'staging' alias, with the vectorizer and label map of the same run."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)

    try:
        vectorizer_path = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path='vectorizer/vectorizer.pkl')
        label_map_path = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path='label_map.json')
    except Exception:
        vectorizer_path = os.path.join(ROOT_DIR, 'models', 'vectorizer.pkl')
        label_map_path = os.path.join(ROOT_DIR, 'models', 'label_map.json')

    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    with open(label_map_path) as f:
        class_names = {int(label): name for label, name in json.load(f)['class_names'].items()}

    return {
        'version': version.version,
        'vectorizer': vectorizer,
        'class_names': class_names,
        'signature': get_model_info(MODEL_URI).signature,
    }


def test_signature_exists(registered_model):
    """The registered version must have an input/output schema."""
    signature = registered_model['signature']
    assert signature is not None, "The model has no signature: run the pipeline again so a new version is registered"
    assert signature.inputs is not None, "The signature has no input schema"
    assert signature.outputs is not None, "The signature has no output schema"


def test_input_shape_matches_vectorizer(registered_model):
    """The model expects as many features as the vectorizer produces (e.g. (-1, 4000))."""
    expected_features = registered_model['signature'].inputs.inputs[0].shape[-1]
    vectorizer_features = len(registered_model['vectorizer'].vocabulary_)
    assert expected_features == vectorizer_features, \
        f"Model expects {expected_features} features but the vectorizer produces {vectorizer_features}"


def test_output_is_one_label_per_comment(registered_model):
    """The output schema is one label per input row, and the real predictions are valid labels."""
    output_shape = registered_model['signature'].outputs.inputs[0].shape
    assert output_shape == (-1,), f"Expected one value per comment (-1,), got {output_shape}"

    comments = ["hi how are you", "I love this video, it is amazing!", "this is terrible and I hate it"]
    features = registered_model['vectorizer'].transform(comments)          # sparse matrix, as the model expects

    # The generic MLflow loader checks the input against the signature before predicting
    predictions = mlflow.pyfunc.load_model(MODEL_URI).predict(features)

    assert len(predictions) == len(comments), "Output row count does not match the input"
    assert set(predictions) <= set(registered_model['class_names']), \
        f"Unexpected labels {set(predictions)}, expected only {sorted(registered_model['class_names'])}"
    print(f"Model version {registered_model['version']} predicted: {list(predictions)}")
