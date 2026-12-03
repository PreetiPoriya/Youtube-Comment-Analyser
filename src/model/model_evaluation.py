# src/model/model_evaluation.py

import numpy as np
import os
import sys
import json
import yaml
import pickle
import logging
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import matplotlib
matplotlib.use('Agg')                       # no screen needed: save the plot to a file
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# logging configuration
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_evaluation_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

# MLflow settings (set the MLFLOW_TRACKING_URI environment variable to override the default server)
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/')
MLFLOW_EXPERIMENT = 'dvc-pipeline-runs'


def get_root_directory() -> str:
    """Get the root directory (two levels up from this script's location)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, '../../'))


def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters loaded from %s', params_path)
        return params
    except Exception as e:
        logger.error('Error loading parameters from %s: %s', params_path, e)
        raise


def load_model(model_path: str):
    """Load the trained model."""
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        logger.debug('Model loaded from %s', model_path)
        return model
    except FileNotFoundError:
        logger.error('Model file not found: %s', model_path)
        raise
    except Exception as e:
        logger.error('Error loading model: %s', e)
        raise


def load_features(root_dir: str, split: str) -> tuple:
    """Load the features and labels of 'train' or 'test'."""
    try:
        X = sparse.load_npz(os.path.join(root_dir, f'data/processed/X_{split}.npz'))
        y = np.load(os.path.join(root_dir, f'data/processed/y_{split}.npy'))
        logger.debug('%s data loaded: X %s, y %s', split, X.shape, y.shape)
        return X, y
    except Exception as e:
        logger.error('Error while loading the %s data: %s', split, e)
        raise


def load_class_names(root_dir: str) -> dict:
    """Class names by model label, e.g. {2: 'negative', 0: 'neutral', 1: 'positive'}."""
    try:
        with open(os.path.join(root_dir, 'models/label_map.json')) as f:
            info = json.load(f)
        return {int(label): name for label, name in info['class_names'].items()}
    except Exception as e:
        logger.error('Error while loading the label map: %s', e)
        raise


def evaluate_model(model, X, y: np.ndarray, class_names: dict, dataset_name: str) -> tuple:
    """Evaluate the model, print the classification report and return the metrics."""
    try:
        labels = sorted(class_names)
        names = [class_names[label] for label in labels]

        y_pred = model.predict(X)
        report_text = classification_report(y, y_pred, labels=labels, target_names=names, digits=4)
        logger.debug(f"Classification report for {dataset_name}:\n{report_text}")
        print(f"Classification report for {dataset_name}:\n{report_text}")

        report = classification_report(y, y_pred, labels=labels, target_names=names, output_dict=True)
        metrics = {'accuracy': accuracy_score(y, y_pred), 'macro_f1': f1_score(y, y_pred, average='macro')}
        for name in names:
            metrics[f'{name}_precision'] = report[name]['precision']
            metrics[f'{name}_recall'] = report[name]['recall']
            metrics[f'{name}_f1'] = report[name]['f1-score']
        return metrics, y_pred
    except Exception as e:
        logger.error(f'Error during model evaluation for {dataset_name}: {e}')
        raise


def save_metrics(metrics: dict, file_path: str) -> None:
    """Save the metrics as JSON (DVC reads this file with `dvc metrics show`)."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.debug('Metrics saved to %s', file_path)
    except Exception as e:
        logger.error('Error while saving the metrics: %s', e)
        raise


def save_confusion_matrix(y_true, y_pred, class_names: dict, file_path: str) -> None:
    """Save the test-set confusion matrix as an image."""
    try:
        labels = sorted(class_names)
        names = [class_names[label] for label in labels]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(confusion_matrix(y_true, y_pred, labels=labels), annot=True, fmt='d', cmap='Blues',
                    xticklabels=names, yticklabels=names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix (test set)')
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        fig.savefig(file_path, bbox_inches='tight')
        plt.close(fig)
        logger.debug('Confusion matrix saved to %s', file_path)
    except Exception as e:
        logger.error('Error while saving the confusion matrix: %s', e)
        raise


def save_model_info(run_id: str, model_uri: str, file_path: str) -> None:
    """Save the MLflow run ID and the logged model's URI (read later by register_model.py)."""
    try:
        with open(file_path, 'w') as f:
            json.dump({'run_id': run_id, 'model_uri': model_uri}, f, indent=4)
        logger.debug('Model info saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the model info: %s', e)
        raise


def flatten_params(params: dict, prefix: str = '') -> dict:
    """Turn nested params.yaml sections into flat keys like 'model_building.n_estimators'."""
    flat = {}
    for key, value in params.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(flatten_params(value, prefix=f'{name}.'))
        else:
            flat[name] = value
    return flat


def log_to_mlflow(model, params: dict, train_metrics: dict, test_metrics: dict, root_dir: str, X_sample) -> str:
    """Log parameters, metrics, plots and the model to the active MLflow run. Returns the logged model's URI.
    X_sample: a few rows of the model's input features, used to record the model's input/output schema."""
    try:
        # Parameters from params.yaml
        mlflow.log_params(flatten_params(params))

        # Parameters of the model itself (only simple values, nested estimators are skipped)
        if hasattr(model, 'get_params'):
            model_params = {f'model_{k}': v for k, v in model.get_params().items()
                            if v is None or isinstance(v, (int, float, str, bool))}
            mlflow.log_params(model_params)

        # Metrics for train and test, e.g. test_macro_f1, train_accuracy
        mlflow.log_metrics({f'train_{k}': v for k, v in train_metrics.items()})
        mlflow.log_metrics({f'test_{k}': v for k, v in test_metrics.items()})

        # Files: confusion matrix, metrics.json (as DVC sees it), the label map and the vectorizer
        mlflow.log_artifact(os.path.join(root_dir, 'reports/confusion_matrix.png'))
        mlflow.log_artifact(os.path.join(root_dir, 'reports/metrics.json'))
        mlflow.log_artifact(os.path.join(root_dir, 'models/label_map.json'))

        # The fitted vectorizer (needed to turn new comments into features, e.g. in the plugin)
        mlflow.log_artifact(os.path.join(root_dir, 'models/vectorizer.pkl'), artifact_path='vectorizer')

        # Schema (signature): the shape and type of the model's input and output
        signature = infer_signature(X_sample, model.predict(X_sample))
        logger.debug('Model signature: %s', signature)

        # The model (cloudpickle: the default skops format rejects LightGBM / XGBoost models)
        model_info = mlflow.sklearn.log_model(model, name='model', signature=signature,
                                              serialization_format='cloudpickle')

        # Tags
        mlflow.set_tag('model_type', type(model).__name__)
        mlflow.set_tag('task', 'Sentiment Analysis')
        mlflow.set_tag('dataset', 'YouTube Comments')

        logger.debug('Everything logged to MLflow')
        return model_info.model_uri
    except Exception as e:
        logger.error('Error while logging to MLflow: %s', e)
        raise


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run() as run:
        try:
            root_dir = get_root_directory()

            # Load the parameters, the model and the class names
            params = load_params(os.path.join(root_dir, 'params.yaml'))
            model = load_model(os.path.join(root_dir, 'models/model.pkl'))
            class_names = load_class_names(root_dir)

            # Load the training and test features
            X_train, y_train = load_features(root_dir, 'train')
            X_test, y_test = load_features(root_dir, 'test')

            # Evaluate on training data (to spot overfitting) and on test data
            train_metrics, _ = evaluate_model(model, X_train, y_train, class_names, 'Training Data')
            test_metrics, test_pred = evaluate_model(model, X_test, y_test, class_names, 'Test Data')

            # Save the metrics and the confusion matrix
            save_metrics({'train': train_metrics, 'test': test_metrics}, os.path.join(root_dir, 'reports/metrics.json'))
            save_confusion_matrix(y_test, test_pred, class_names, os.path.join(root_dir, 'reports/confusion_matrix.png'))

            # Log everything to MLflow (the first 5 test rows are enough to record the input/output schema)
            model_uri = log_to_mlflow(model, params, train_metrics, test_metrics, root_dir, X_test[:5])

            # Save the run ID and model URI so that register_model.py knows which model to register
            save_model_info(run.info.run_id, model_uri, os.path.join(root_dir, 'experiment_info.json'))

        except Exception as e:
            logger.error(f"Failed to complete model evaluation: {e}")
            print(f"Error: {e}")
            sys.exit(1)          # a non-zero exit code tells DVC that the stage failed


if __name__ == '__main__':
    main()
