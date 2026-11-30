# src/model/register_model.py

import json
import os
import sys
import logging
import mlflow
from mlflow.tracking import MlflowClient

# MLflow settings (set the MLFLOW_TRACKING_URI environment variable to override the default server)
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-60-172-111.eu-north-1.compute.amazonaws.com:5000/')
MODEL_NAME = 'yt_chrome_plugin_model'
MODEL_ALIAS = 'staging'      # aliases replace the old "Staging" stage in recent MLflow versions

# logging configuration
logger = logging.getLogger('model_registration')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_registration_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def get_root_directory() -> str:
    """Get the root directory (two levels up from this script's location)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, '../../'))


def load_model_info(file_path: str) -> dict:
    """Load the model info (run ID and model URI) saved by model_evaluation.py."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logger.debug('Model info loaded from %s', file_path)
        return model_info
    except FileNotFoundError:
        logger.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the model info: %s', e)
        raise


def register_model(model_name: str, model_info: dict, alias: str):
    """Register the model in the MLflow Model Registry and mark this version with an alias."""
    try:
        # Register the model: a new version is created each time this runs
        model_version = mlflow.register_model(model_info['model_uri'], model_name)

        # Point the alias (e.g. "staging") to the new version
        client = MlflowClient()
        client.set_registered_model_alias(model_name, alias, model_version.version)

        logger.debug(f'Model {model_name} version {model_version.version} registered with alias "{alias}".')
    except Exception as e:
        logger.error('Error during model registration: %s', e)
        raise


def main():
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        model_info = load_model_info(os.path.join(get_root_directory(), 'experiment_info.json'))
        register_model(MODEL_NAME, model_info, MODEL_ALIAS)

    except Exception as e:
        logger.error('Failed to complete the model registration process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)          # a non-zero exit code tells DVC that the stage failed


if __name__ == '__main__':
    main()
