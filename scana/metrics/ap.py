"""
Average Precision metric for frame-level Video Anomaly Detection.
Primary metric for XD-Violence dataset.
"""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def compute_ap(
    scores: np.ndarray,
    labels: np.ndarray,
    return_curve: bool = False,
) -> float | tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute frame-level Average Precision (AP).

    Parameters
    ----------
    scores : np.ndarray
        Frame-level anomaly scores (continuous, higher = more anomalous).
    labels : np.ndarray
        Frame-level binary ground truth labels (0 = normal, 1 = anomalous).
    return_curve : bool
        If True, also return (precision, recall, thresholds).

    Returns
    -------
    float or tuple[float, tuple]
        AP score. If return_curve, also returns the PR curve arrays.
    """
    assert len(scores) == len(labels), (
        f"Score and label length mismatch: {len(scores)} vs {len(labels)}"
    )

    ap = average_precision_score(labels, scores)

    if return_curve:
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        return ap, (precision, recall, thresholds)

    return ap
