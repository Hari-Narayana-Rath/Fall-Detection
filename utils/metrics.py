"""
Evaluation metrics for fall detection.

This module provides functions to compute standard classification metrics
and convert model outputs (logits) into predictions.
"""

from typing import Dict, Any

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(y_true, y_pred, pos_label: int = 1) -> Dict[str, Any]:
    """
    Calculate comprehensive classification metrics.
    
    This function computes accuracy, precision, recall, F1-score, confusion matrix,
    and a detailed classification report. These metrics help us understand how
    well our model is performing, especially for the critical fall detection task.
    
    Args:
        y_true: True labels (0 = no fall, 1 = fall)
        y_pred: Predicted labels (0 or 1)
        pos_label: Which label represents the positive class (fall = 1)
    
    Returns:
        Dictionary containing all computed metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    confusion = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=["no_fall", "fall"], digits=4, zero_division=0
    )
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion,
        "report": report,
    }


def thresholds_from_logits(logits: torch.Tensor, threshold: float = 0.5):
    """
    Convert raw model outputs (logits) into binary predictions.
    
    The model outputs raw scores (logits). We apply a sigmoid function to
    convert them to probabilities between 0 and 1, then threshold them to
    get final predictions (0 = no fall, 1 = fall).
    
    Args:
        logits: Raw model outputs (tensor)
        threshold: Probability threshold for classification (default 0.5)
    
    Returns:
        Tuple of (predictions, probabilities)
        - predictions: Binary predictions (0 or 1)
        - probabilities: Probability values after sigmoid
    """
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).long()
    return predictions, probabilities


