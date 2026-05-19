# It orchestrates ("manages") the entire traning process

"""
calls:

step1 - load_data.py "Gets the raw data"
step2 - preprocess.py "Clean and prepare it"
step3 - train.py "Train the model"
step4 - evaluate.py "Check how good it is"
step5 - save_artifacts.py "Save the model and results"

"""

import yaml                                                                                                                                                    
from sklearn.model_selection import train_test_split                             
from src.data.load_data import load_data                                                                                                                       
from src.data.preprocess import preprocess
from src.data.feature_engineering import feature_engineer                                                                                                      
from src.models.pipeline import build_and_train_pipeline                         
from src.models.evaluate import evaluate                                                                                                                       
from src.models.tune import tune_threshold                                       
from src.utils.save_artifacts import save_artifacts
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_training_pipeline():
    """
    Orchestrates the full training process.
    Calls each step in order and passes data between them.


    """

    logger.info("Starting training pipeline...")

    # step 1 - load config

    with open("src/config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    logger.info("Config loaded")

    # step 2 - load data

    df = load_data(config["data"]["raw_data_path"])

    # step 3 - Preprocess

    df_clean = preprocess(df)

    # step 4 - feature engineering

    X,y = feature_engineer(df_clean, config["data"]["churn_window_days"])

    # step 5 - train test split 

    X_train, X_test, y_train, y_test = train_test_split(                             
      X, y,                                                                                                                                                      
      test_size=config["data"]["test_size"],                                       
      random_state=config["data"]["random_state"],                                                                                                               
      stratify=y                                                                                                                                                 
    )                                                                                                                                                              
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # step 6 — build & train pipeline                                                                                                                              
    model_params = {                 
      "n_estimators": config["model"]["n_estimators"],                                                                                                           
      "random_state": config["model"]["random_state"],                             
      "class_weight": config["model"]["class_weight"],                                                                                                           
    }                                                                                
                                                                                                                                                                 
    pipeline = build_and_train_pipeline(X_train, y_train, model_params)

    # step 7 - evaluate the metrics

    metrics = evaluate(pipeline, X_test, y_test)

    # step 8 - threshold tuning

    logger.info("Running threshold tuning...")
    chosen_threshold, tuned_metrics = tune_threshold(             
      pipeline, X_test, y_test, config["threshold_tuning"]["target_recall"]                                                                                      
    )

    # step 9 — merge tuned into metrics dict                      
    metrics["tuned"] = tuned_metrics    

    artifacts_config = {                                                                                                                                           
      "model_path": config["artifacts"]["model_path"],
      "features_path": config["artifacts"]["features_path"],                                                                                                     
      "metrics_path": config["artifacts"]["metrics_path"],      
      "threshold_path": config["artifacts"]["threshold_path"],                                                                                                   
    }                                                                                                                           
                                                                                    
    # step 10 — save (passes both metrics + threshold)                                                                                                             
    save_artifacts(pipeline, X.columns.to_list(), metrics, chosen_threshold, artifacts_config)

    logger.info("Training pipeline complete!")