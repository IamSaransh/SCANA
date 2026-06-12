import numpy as np
from sklearn.metrics import auc

def _binary_clf_curve(y_true, y_score):
    """Calculate true and false positives per binary classification threshold.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        True targets of binary classification.

    y_score : ndarray of shape (n_samples,)
        Estimated probabilities or output of a decision function.

    Returns
    -------
    fps : ndarray of shape (n_thresholds,)
        A count of false positives, at index i being the number of negative
        samples assigned a score >= thresholds[i]. The total number of
        negative samples is equal to fps[-1] (thus true negatives are given by
        fps[-1] - fps).

    tps : ndarray of shape (n_thresholds,)
        An increasing count of true positives, at index i being the number
        of positive samples assigned a score >= thresholds[i]. The total
        number of positive samples is equal to tps[-1] (thus false negatives
        are given by tps[-1] - tps).

    thresholds : ndarray of shape (n_thresholds,)
        Decreasing score values.
    """
    # sort scores and corresponding truth values
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]
    weight = 1.0

    # y_score typically has many tied values. Here we extract
    # the indices associated with the distinct values. We also
    # concatenate a value for the end of the curve.
    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    # accumulate the true positives with decreasing threshold
    tps = np.cumsum(y_true * weight)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    return fps, tps, y_score[threshold_idxs]


def pn_curve(y_true, y_score):
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)

    if len(fps) > 2:
        optimal_idxs = np.where(
            np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True]
        )[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    # Add an extra threshold position
    # to make sure that the curve starts at (0, 0)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    # get dtype of `y_score` even if it is an array-like
    thresholds = np.r_[np.inf, thresholds]
    return fps, tps, thresholds


def roc_curve(y_true, y_score):
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)

    if len(fps) > 2:
        optimal_idxs = np.where(
            np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True]
        )[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    # Add an extra threshold position
    # to make sure that the curve starts at (0, 0)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    tpr = tps / tps[-1]
    fpr = fps / fps[-1]
    # get dtype of `y_score` even if it is an array-like
    thresholds = np.r_[np.inf, thresholds]
    return fpr, tpr, thresholds


def pr_curve(y_true, y_score):
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)

    if len(fps) > 2:
        optimal_idxs = np.where(
            np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True]
        )[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    precision = tps / (tps + fps)
    recall = tps / tps[-1]

    # reverse the outputs so recall is decreasing
    sl = slice(None, None, -1)
    # NOTE: different from sklearn, here the last precision is not 1 but is the precision under the lowest recall.
    # In most cases, it is equal to what sklearn does. But when model performance is poor, it may be different.
    # When using probabilistic AP, the point of (0, 1) is not reasonable.
    last_precision = precision[0]
    return np.hstack((precision[sl], last_precision)), np.hstack((recall[sl], 0)), thresholds[sl]


def prob_roc_auc_score(y_true, y_score):
    """
    Compute Area Under the Receiver Operating Characteristic Curve (ROC AUC) 
    for probabilistic labels.
    
    This implementation follows the ARatio method which extends the traditional
    ROC AUC to handle probabilistic (soft) labels by normalizing the score
    between best and worst possible cases.

    References: 
    Rachakonda, Aditya Ramana and Ayush Bhatnagar. “ARatio: Extending area under the ROC curve for probabilistic labels.” Pattern Recognit. Lett. 150 (2021): 265-271.
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels probabilities, where each value is in [0, 1].
        
    y_score : array-like of shape (n_samples,)
        
    Returns
    -------
    prob_auc : float
        Probability ROC AUC score normalized to [0, 1] range.
        - 1.0 indicates perfect prediction
        - 0.0 indicates worst possible prediction
        - 0.5 indicates random prediction
    """
    # Calculate P-N curve for the given scores
    fps, tps, _ = pn_curve(y_true, y_score)
    
    # Calculate best possible P-N curve
    best_fps, best_tps, _ = pn_curve(y_true, y_true)
    
    # Calculate worst possible P-N curve (inverted true labels as scores)
    worst_fps, worst_tps, _ = pn_curve(y_true, 1 - y_true)
    
    # Normalize AUC between worst and best cases
    prob_auc = (auc(fps, tps) - auc(worst_fps, worst_tps)) / (auc(best_fps, best_tps) - auc(worst_fps, worst_tps))
    
    return prob_auc


def prob_average_precision_score(y_true, y_score):
    """
    Compute Average Precision (AP) Score for probabilistic labels.
    
    This implementation extends the traditional AP score to handle probabilistic
    (soft) labels by normalizing the score between the best possible case and 0.

    References: 
    Rachakonda, Aditya Ramana and Ayush Bhatnagar. “ARatio: Extending area under the ROC curve for probabilistic labels.” Pattern Recognit. Lett. 150 (2021): 265-271.
    
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels probabilities, where each value is in [0, 1].
        
    y_score : array-like of shape (n_samples,)
        
    Returns
    -------
    prob_ap : float
        Probability Average Precision score normalized to [0, 1] range.
        - 1.0 indicates perfect prediction
        - 0.0 indicates worst possible prediction
    """
    # Calculate PR curve for the given scores
    precision, recall, _ = pr_curve(y_true, y_score)
    
    # Calculate best possible PR curve (true labels as scores)
    best_precision, best_recall, _ = pr_curve(y_true, y_true)

    # Calculate worst possible PR curve (inverted true labels as scores)
    worst_precision, worst_recall, _ = pr_curve(y_true, 1 - y_true)
    
    # Compute area under the PR curve
    area = -np.sum(np.diff(recall) * np.array(precision)[:-1])
    
    # Compute area under the best possible PR curve
    best_area = -np.sum(np.diff(best_recall) * np.array(best_precision)[:-1])

    # Compute area under the worst possible PR curve
    worst_area = -np.sum(np.diff(worst_recall) * np.array(worst_precision)[:-1])
    
    # Normalize AP between worst and best cases
    prob_ap = (area - worst_area) / (best_area - worst_area)
    
    return prob_ap

