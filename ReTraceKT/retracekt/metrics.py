"""
Evaluation metrics for the ReTraceKT model.

All functions take 1-D CPU tensors (or array-likes) of ground-truth labels
and predicted probabilities, and return Python floats.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


def compute_auc(target, output):
    """Area under the ROC curve."""
    return roc_auc_score(target, output)


def compute_accuracy(target, pred):
    """
    Binary classification accuracy (threshold = 0.5).

    Args:
        target : ground-truth labels (torch tensor on CPU)
        pred   : predicted probabilities (torch tensor on CPU)
    """
    binary_predictions = np.where(pred > 0.5, 1, 0)
    target = target.numpy()
    return np.mean(binary_predictions == target)


def compute_rmse(target, output):
    """Root mean square error."""
    target = target.float().cpu().detach()
    output = output.float().cpu().detach()
    mse = nn.MSELoss()(output, target)
    return torch.sqrt(mse).item()


def compute_mae(target, output):
    """Mean absolute error."""
    target = target.float().cpu().detach()
    output = output.float().cpu().detach()
    return nn.L1Loss()(output, target).item()


def evaluate_all(target, output):
    """
    Compute all evaluation metrics at once.

    Args:
        target : concatenated ground-truth labels (CPU tensor)
        output : concatenated predicted probabilities (CPU tensor)

    Returns:
        dict with keys "auc", "acc", "rmse", "mae"
    """
    return {
        "auc": compute_auc(target, output),
        "acc": compute_accuracy(target, output),
        "rmse": compute_rmse(target, output),
        "mae": compute_mae(target, output),
    }
