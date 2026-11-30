# src/features/feature_engineering.py

import numpy as np
import pandas as pd
import os
import sys
import json
import pickle
import yaml
import logging
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

# logging configuration
logger = logging.getLogger('feature_engineering')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('feature_engineering_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


# Names of the ORIGINAL labels in the dataset
ORIGINAL_CLASS_NAMES = {-1: 'negative', 0: 'neutral', 1: 'positive'}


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


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        df.fillna('', inplace=True)  # Fill any NaN values
        logger.debug('Data loaded and NaNs filled from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise


def encode_labels(df: pd.DataFrame, label_map: dict) -> np.ndarray:
    """Map the original labels (-1, 0, 1) to the model labels (2, 0, 1)."""
    try:
        encoded = df['category'].map(label_map)
        if encoded.isna().any():
            raise ValueError('Found labels that are not in label_map: %s' % sorted(df['category'].unique()))
        return encoded.astype(int).values
    except Exception as e:
        logger.error('Error while encoding the labels: %s', e)
        raise


def apply_bow(train_df: pd.DataFrame, test_df: pd.DataFrame, max_features: int, ngram_range: tuple) -> tuple:
    """Bag of Words features. The vectorizer is fitted on the TRAIN comments only."""
    try:
        vectorizer = CountVectorizer(max_features=max_features, ngram_range=ngram_range,
                                     binary=False, dtype=np.float32)

        X_train = vectorizer.fit_transform(train_df['clean_comment'].values)
        X_test = vectorizer.transform(test_df['clean_comment'].values)

        logger.debug('BoW transformation complete. Train shape: %s, test shape: %s', X_train.shape, X_test.shape)
        return X_train, X_test, vectorizer
    except Exception as e:
        logger.error('Error during the BoW transformation: %s', e)
        raise


def save_artifacts(root_dir: str, X_train, y_train, X_test, y_test, vectorizer, label_map: dict) -> None:
    """Save the features, the labels, the fitted vectorizer and the label map."""
    try:
        processed_dir = os.path.join(root_dir, 'data', 'processed')
        models_dir = os.path.join(root_dir, 'models')
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        sparse.save_npz(os.path.join(processed_dir, 'X_train.npz'), X_train)
        sparse.save_npz(os.path.join(processed_dir, 'X_test.npz'), X_test)
        np.save(os.path.join(processed_dir, 'y_train.npy'), y_train)
        np.save(os.path.join(processed_dir, 'y_test.npy'), y_test)

        with open(os.path.join(models_dir, 'vectorizer.pkl'), 'wb') as f:
            pickle.dump(vectorizer, f)

        # Needed later (evaluation, the backend of the Chrome plugin) to turn model labels back into names
        class_names = {str(label_map[orig]): name for orig, name in ORIGINAL_CLASS_NAMES.items()}
        with open(os.path.join(models_dir, 'label_map.json'), 'w') as f:
            json.dump({'label_map': {str(k): v for k, v in label_map.items()}, 'class_names': class_names}, f, indent=2)

        logger.debug('Features, labels, vectorizer and label map saved')
    except Exception as e:
        logger.error('Error while saving the feature engineering outputs: %s', e)
        raise


def main():
    try:
        root_dir = get_root_directory()

        # Load parameters from the root directory
        params = load_params(os.path.join(root_dir, 'params.yaml'))['feature_engineering']
        max_features = params['max_features']
        ngram_range = tuple(params['ngram_range'])
        label_map = params['label_map']

        # Load the preprocessed data from the interim directory
        train_data = load_data(os.path.join(root_dir, 'data/interim/train_processed.csv'))
        test_data = load_data(os.path.join(root_dir, 'data/interim/test_processed.csv'))

        # Features and labels
        X_train, X_test, vectorizer = apply_bow(train_data, test_data, max_features, ngram_range)
        y_train = encode_labels(train_data, label_map)
        y_test = encode_labels(test_data, label_map)

        save_artifacts(root_dir, X_train, y_train, X_test, y_test, vectorizer, label_map)

    except Exception as e:
        logger.error('Failed to complete the feature engineering process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)          # a non-zero exit code tells DVC that the stage failed


if __name__ == '__main__':
    main()
