import pickle 
import json
from src.utils.logger import get_logger

logger = get_logger(__name__)

def save_artifacts(model, features, metrics: dict,threshold: float, config:dict):
    """
    
    Saves trained model and metrics to disk

    Args:
        model: model used 
        metrics: Dictionary of evaluation metrics
        threshold: threshold cutoff
        config: Artifacts path from config.yaml

    """

    # save the model

    model_path = config["model_path"]
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved at {model_path}")

    # save features columns
    features_path = config["features_path"]
    with open(features_path, "w") as f:
        json.dump(features, f)
    logger.info(f"Features saved at {features_path}")

    # save metrics

    metrics_path = config["metrics_path"]
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Metrics saved at {metrics_path}")

    # save chosen threshold
    threshold_path = config["threshold_path"]                                                                                                                      
    with open(threshold_path, "w") as f:                                                                                                                           
        json.dump({"chosen_threshold": threshold}, f, indent=4)                                                                                                    
    logger.info(f"Threshold saved at {threshold_path}")