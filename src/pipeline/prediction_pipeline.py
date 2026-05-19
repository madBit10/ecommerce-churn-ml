"""
Step 1: Load config                                                                                                                                            
Step 2: Load input CSV (path from args.predict)           
Step 3: Preprocess (clean transactions — reuse training's preprocess())                                                                                        
Step 4: Feature engineering (predict mode — new function feature_engineer_predict())
Step 5: Load features.json → align column order                                                                                                                
Step 6: Load model.pkl → y_proba = model.predict_proba(X)[:, 1]                                                                                                
Step 7: Load threshold → y_pred = (y_proba >= threshold).astype(int)                                                                                           
Step 8: Save predictions to CSV — artifacts/predictions/predictions.csv                                                                                        
        Columns: Customer ID, churn_probability, churn_prediction
        Also log a summary line ("Saved 5,281 predictions to ...")
"""

import yaml
import pickle
import json
import pandas as pd
# from src.data.load_data import load_data
from src.data.preprocess import preprocess                                                                                                                     
from src.data.feature_engineering import feature_engineer_predict
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_prediction_pipeline(input_path: str):
    """
    loads saved model and scaler, preprocess input data and returns predictions.

    Args:
        input_path: Path of the csv file with new data to predict on
    """

    logger.info("Starting prediction pipeline...")

    # step 1 - load config

    with open("src/config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    logger.info("Config loaded")

    # step 2 - load input data

    df = pd.read_csv(input_path)
    logger.info(f"Input data loaded. Shape: {df.shape}")

    # step 3 - preprocess the input data

    clean_df = preprocess(df)

    # step 4 - feature engineering of the cleaned data

    X, customer_ids = feature_engineer_predict(clean_df)

    # step 5 - load features.json

    with open(config["artifacts"]["features_path"], "r") as f:
        feature_columns = json.load(f)
    logger.info("Features column loaded")

    X = X[feature_columns] # to check the alignment of the features columns

    # step 6 - load model 

    with open(config["artifacts"]["model_path"], "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded")

    y_proba = model.predict_proba(X)[:,1]

    # step 7 - loading the threshold

    with open(config["artifacts"]["threshold_path"], "r") as f:
        chosen_threshold = json.load(f)["chosen_threshold"]
    logger.info("Threshold loaded")

    y_pred = (y_proba >= chosen_threshold).astype(int)

    # step 8 - adding the predictions to the csv file, logging the predictions                                                       
    output = pd.DataFrame({                                                                                                                                        
      "Customer ID": customer_ids.reset_index(drop=True),                                                                                                        
      "churn_probability": y_proba.round(3),                
      "churn_prediction": y_pred                                                                                                                                 
    })                            
    output.to_csv(config["artifacts"]["predictions_path"], index=False)                                                                                            
    logger.info(f"Saved {len(output)} predictions to {config['artifacts']['predictions_path']}")
    logger.info("Prediction pipeline complete!") 


