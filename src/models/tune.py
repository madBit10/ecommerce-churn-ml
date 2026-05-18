import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve
from src.utils.logger import get_logger

logger = get_logger(__name__)

def tune_threshold(model, X_test, y_test, target_recall: float) -> tuple[float, dict]:

    # probablities 
    y_proba_pos = model.predict_proba(X_test)[:,1]

    # pr curve arrays
    prec, rec, pr_thresholds = precision_recall_curve(y_test, y_proba_pos)

    # boolean mask

    mask = rec[:-1] >= target_recall

    # get all tghe incices
    valid_indices = np.where(mask)[0]

    # taking the last index

    if len(valid_indices) == 0:
        logger.warning(f"No threshold achieves recall >= {target_recall}. Falling back to 0.5.")
        return 0.5, {}                                                                                                                                             
    last_idx = valid_indices[-1]

    # reading chosen + achieved

    chosen_threshold = pr_thresholds[last_idx]
    achieved_recall = rec[last_idx]
    achieved_precision = prec[last_idx]

    # recompute tuned predictions and metrics

    y_pred_tuned = (y_proba_pos >= chosen_threshold).astype(int)
    cm_tuned = confusion_matrix(y_test, y_pred_tuned).tolist()

    tuned_report = classification_report(y_test, y_pred_tuned, output_dict=True)

    # build the dict of metrics

    tuned_metrics = {                                                                                                                                              
      "chosen_threshold": float(chosen_threshold),
      "target_recall": target_recall,                                                                                                                            
      "achieved_recall": float(achieved_recall),                                                                                                                 
      "achieved_precision": float(achieved_precision),
      "classification_report": tuned_report,                                                                                                                     
      "confusion_matrix": cm_tuned,                                                
    }

    # logging the results
    logger.info(f"The chosen threshold is: {chosen_threshold}")
    logger.info(f"The achieved recall is: {achieved_recall}")
    logger.info(f"The achieved precision is: {achieved_precision}")

    return float(chosen_threshold), tuned_metrics