"""
AUC-ROC metric for frame-level Video Anomaly Detection.
Standard metric used on UCF-Crime, UBnormal, and MSAD.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auc(
    scores: np.ndarray,
    labels: np.ndarray,
    return_curve: bool = False,
) -> float | tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute frame-level AUC-ROC.

    Parameters
    ----------
    scores : np.ndarray
        Frame-level anomaly scores (continuous, higher = more anomalous).
    labels : np.ndarray
        Frame-level binary ground truth labels (0 = normal, 1 = anomalous).
    return_curve : bool
        If True, also return (fpr, tpr, thresholds).

    Returns
    -------
    float or tuple[float, tuple]
        AUC-ROC score. If return_curve, also returns the ROC curve arrays.
    """
    assert len(scores) == len(labels), (
        f"Score and label length mismatch: {len(scores)} vs {len(labels)}"
    )

    auc = roc_auc_score(labels, scores)

    if return_curve:
        fpr, tpr, thresholds = roc_curve(labels, scores)
        return auc, (fpr, tpr, thresholds)

    return auc
