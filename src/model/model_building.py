# src/model/model_building.py

import numpy as np
import os
import sys
import pickle
import yaml
import logging
from scipy import sparse
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

# logging configuration
logger = logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_building_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)



def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise


def get_root_directory() -> str:
    """Get the root directory (two levels up from this script's location)."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, '../../'))


def load_training_data(root_dir: str) -> tuple:
    """Load the training features and labels created by feature_engineering."""
    try:
        X_train = sparse.load_npz(os.path.join(root_dir, 'data/processed/X_train.npz'))
        y_train = np.load(os.path.join(root_dir, 'data/processed/y_train.npy'))
        logger.debug('Training data loaded: X_train %s, y_train %s', X_train.shape, y_train.shape)
        return X_train, y_train
    except Exception as e:
        logger.error('Error while loading the training data: %s', e)
        raise


def build_lightgbm(lgbm_params: dict, random_state: int, **extra) -> LGBMClassifier:
    """LightGBM with the best parameters of Exp 7."""
    return LGBMClassifier(**lgbm_params, random_state=random_state, verbosity=-1, n_jobs=-1, **extra)


def build_xgboost(xgb_params: dict, random_state: int) -> XGBClassifier:
    """XGBoost with the best parameters of Exp 10."""
    return XGBClassifier(**xgb_params, random_state=random_state, n_jobs=-1)


def build_meta_model(meta_params: dict, random_state: int):
    """The master of the stack."""
    meta_type = meta_params['type']
    if meta_type == 'svm':
        return SVC(C=meta_params['C'], kernel=meta_params['kernel'], random_state=random_state)
    if meta_type == 'logreg':
        return LogisticRegression(C=meta_params['C'], max_iter=1000, random_state=random_state)
    raise ValueError(f"Unknown meta model type: {meta_type} (use 'svm' or 'logreg')")


def build_model(params: dict):
    """Create the (untrained) model chosen by model_type in params.yaml."""
    try:
        model_type = params['model_type']
        random_state = params['random_state']

        if model_type == 'lightgbm':
            # Single tuned LightGBM (Exp 7), balanced with class_weight
            return build_lightgbm(params['lgbm'], random_state, class_weight='balanced')

        if model_type == 'stacking':
            # Stack (Exp 10): XGBoost + LightGBM -> master. All three are balanced through sample_weight in fit().
            estimators = [('xgb', build_xgboost(params['xgb'], random_state)),
                          ('lgbm', build_lightgbm(params['lgbm'], random_state))]
            meta_model = build_meta_model(params['meta'], random_state)
            return StackingClassifier(estimators=estimators, final_estimator=meta_model, cv=params['stacking_cv'])

        raise ValueError(f"Unknown model_type: {model_type} (use 'stacking' or 'lightgbm')")
    except Exception as e:
        logger.error('Error while building the model: %s', e)
        raise


def train_model(model, X_train, y_train: np.ndarray, model_type: str):
    """Train the model."""
    try:
        if model_type == 'stacking':
            sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
        logger.debug('%s model training completed', model_type)
        return model
    except Exception as e:
        logger.error('Error during model training: %s', e)
        raise


def save_model(model, file_path: str) -> None:
    """Save the trained model to a file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
        logger.debug('Model saved to %s', file_path)
    except Exception as e:
        logger.error('Error occurred while saving the model: %s', e)
        raise


def main():
    try:
        root_dir = get_root_directory()

        # Load parameters from the root directory
        params = load_params(os.path.join(root_dir, 'params.yaml'))['model_building']

        # Load the training features and labels
        X_train, y_train = load_training_data(root_dir)

        # Build and train the model chosen in params.yaml
        model = build_model(params)
        model = train_model(model, X_train, y_train, params['model_type'])

        # Save the trained model
        save_model(model, os.path.join(root_dir, 'models', 'model.pkl'))

    except Exception as e:
        logger.error('Failed to complete the model building process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)          # a non-zero exit code tells DVC that the stage failed


if __name__ == '__main__':
    main()
