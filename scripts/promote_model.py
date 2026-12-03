# # src/model/promote_model.py
# # Promote the model version that has the "staging" alias to "production".
# # Run it by hand once you are happy with the staging model:  python src/model/promote_model.py

# import os
# import sys
# import logging
# import mlflow
# from mlflow.tracking import MlflowClient

# # MLflow settings (set the MLFLOW_TRACKING_URI environment variable to override the default server)
# MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/')
# MODEL_NAME = 'yt_chrome_plugin_model'
# STAGING_ALIAS = 'staging'
# PRODUCTION_ALIAS = 'production'

# # logging configuration
# logger = logging.getLogger('model_promotion')
# logger.setLevel('DEBUG')

# console_handler = logging.StreamHandler()
# console_handler.setLevel('DEBUG')

# file_handler = logging.FileHandler('model_promotion_errors.log')
# file_handler.setLevel('ERROR')

# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# console_handler.setFormatter(formatter)
# file_handler.setFormatter(formatter)

# logger.addHandler(console_handler)
# logger.addHandler(file_handler)


# def get_version_by_alias(client: MlflowClient, model_name: str, alias: str):
#     """Return the model version that has this alias, or None if the alias is not set."""
#     try:
#         return client.get_model_version_by_alias(model_name, alias)
#     except mlflow.exceptions.MlflowException:
#         return None


# def promote_model(client: MlflowClient, model_name: str) -> None:
#     """Move the 'production' alias to the version that currently has the 'staging' alias."""
#     try:
#         staging = get_version_by_alias(client, model_name, STAGING_ALIAS)
#         if staging is None:
#             raise ValueError(f"No version of '{model_name}' has the '{STAGING_ALIAS}' alias. Run register_model.py first.")

#         production = get_version_by_alias(client, model_name, PRODUCTION_ALIAS)
#         if production is not None and production.version == staging.version:
#             logger.debug('Version %s is already in production, nothing to do.', staging.version)
#             return

#         # An alias points to one version only, so setting it moves it away from the old version
#         # (the old version stays in the registry and can be restored by pointing the alias back to it)
#         client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, staging.version)

#         if production is not None:
#             logger.debug('Version %s replaced version %s in production.', staging.version, production.version)
#         else:
#             logger.debug('Version %s promoted to production.', staging.version)
#     except Exception as e:
#         logger.error('Error during model promotion: %s', e)
#         raise


# def main():
#     try:
#         mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
#         promote_model(MlflowClient(), MODEL_NAME)
#     except Exception as e:
#         logger.error('Failed to complete the model promotion process: %s', e)
#         print(f"Error: {e}")
#         sys.exit(1)


# if __name__ == '__main__':
#     main()


# src/model/promote_model.py
# Promote the model version that has the "staging" alias to "production".
# The version that was in production until now is archived.
# Run it by hand once you are happy with the staging model:  python src/model/promote_model.py

import os
import sys
import logging
import mlflow
from mlflow.tracking import MlflowClient

# MLflow settings (set the MLFLOW_TRACKING_URI environment variable to override the default server)
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://ec2-13-61-21-228.eu-north-1.compute.amazonaws.com:5000/')
MODEL_NAME = 'yt_chrome_plugin_model'
STAGING_ALIAS = 'staging'
PRODUCTION_ALIAS = 'production'
ARCHIVED_ALIAS = 'archived'      # always points to the version archived most recently (handy for a quick rollback)

# logging configuration
logger = logging.getLogger('model_promotion')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_promotion_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def get_version_by_alias(client: MlflowClient, model_name: str, alias: str):
    """Return the model version that has this alias, or None if the alias is not set."""
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except mlflow.exceptions.MlflowException:
        return None


def archive_version(client: MlflowClient, model_name: str, version: str) -> None:
    """Archive a model version.
    An alias points to one version only, so the 'archived' alias always marks the latest archived version.
    The 'status' tag is set on every archived version, so the full history stays visible in the registry."""
    client.set_registered_model_alias(model_name, ARCHIVED_ALIAS, version)
    client.set_model_version_tag(model_name, version, 'status', 'archived')


def promote_model(client: MlflowClient, model_name: str) -> None:
    """Staging -> production, and the old production -> archived."""
    try:
        staging = get_version_by_alias(client, model_name, STAGING_ALIAS)
        if staging is None:
            raise ValueError(f"No version of '{model_name}' has the '{STAGING_ALIAS}' alias. Run register_model.py first.")

        production = get_version_by_alias(client, model_name, PRODUCTION_ALIAS)
        if production is not None and production.version == staging.version:
            logger.debug('Version %s is already in production, nothing to do.', staging.version)
            return

        # 1) The model that is in production now (if there is one) is archived
        if production is not None:
            archive_version(client, model_name, production.version)
            logger.debug('Version %s archived.', production.version)

        # 2) The staging model goes to production
        client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, staging.version)
        client.set_model_version_tag(model_name, staging.version, 'status', 'production')
        logger.debug('Version %s promoted to production.', staging.version)
    except Exception as e:
        logger.error('Error during model promotion: %s', e)
        raise


def main():
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        promote_model(MlflowClient(), MODEL_NAME)
    except Exception as e:
        logger.error('Failed to complete the model promotion process: %s', e)
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
