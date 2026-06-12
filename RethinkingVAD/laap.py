import numpy as np

from typing import Optional, Callable


def _binary_clf_curve(y_true, y_score):
    """Calculate true and false positives per binary classification threshold.
    obtained from sklearn.metrics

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


def _find_first_last_positions(arr):
    # Get indices of all True values
    indices = np.flatnonzero(arr)
    if indices.size == 0:
        return None, None
    return indices[0], indices[-1]

# The score function used
# 1. Linear
def _linear_f(delta):
    return 1 - delta

# 2. Sigmoid
def _sigmoid_f(delta, k=7):
    denominator = 1 + np.exp(-k * (2 * delta - 1))
    return 1 - 1 / denominator

# 3. Polynomial
def _polynomial_f(delta, k=3):
    return 1 - delta ** k


def cal_lar_given_thres(
        gt_spans, 
        preds, 
        threshold, 
        func: Callable, 
        func_params=(), 
        min_win_size=30, 
        max_win_size=30*60,
        interval=4,
        multi_point_decay_weights: np.ndarray = None,
    ):
    """
    Calculate the LAR (LaRecall, latency-aware recall) given a threshold.

    Parameters:
    gt_spans (list): List of ground truth spans.
    preds (list): List of prediction arrays.
    threshold (float): Threshold for classifying predictions as positive.
    func (Callable): Function used to calculate scores.
    func_params (tuple): Additional parameters for the scoring function.
    min_win_size (int): Minimum window size.
    max_win_size (int): Maximum window size.
    interval (int): Interval for scoring points.
    multi_point_decay_weights (np.ndarray): Weights for multi-point decay.

    Returns:
    float: Mean LAR value for the given threshold.
    """
    # Calculate LAR for the given threshold
    lars = []
    for i in range(len(gt_spans)):
        # Determine window
        start, end = gt_spans[i]
        if start is None or end is None:
            continue
        # Limit window size
        win_size = max(min(end - start, max_win_size), min_win_size)
        end = start + win_size

        # Calculate LAR for the current instance
        indices = np.flatnonzero(preds[i][start: end+1] > threshold)  # Predictions exceeding threshold within the window
        if indices.size == 0:  # No predictions at this threshold
            lars.append(0)
        else:
            # Get indices for scoring points
            scored_indices = [indices[0]]
            for j in range(1, len(indices)):
                if indices[j] - scored_indices[-1] >= interval:
                    scored_indices.append(indices[j])
            normed_scored_indices = np.array(scored_indices) / win_size  # Normalize
            scores = func(normed_scored_indices, *func_params)  # Get scores
            # Get best scores
            best_normed_scored_indices = np.arange(0, win_size, interval) / win_size
            best_scores = func(best_normed_scored_indices, *func_params)
            weights = multi_point_decay_weights[: len(best_scores)]
            best_weighted_scores = np.sum(best_scores * weights)
            # Weighted sum 1, 1/2, 1/4, ...
            weights = multi_point_decay_weights[: len(scores)]
            weighted_scores = np.sum(scores * weights) / best_weighted_scores
            lars.append(weighted_scores)
    return np.array(lars).mean()

def get_la_score(
    gts: list[np.ndarray],
    preds: list[np.ndarray],
    thresholds: Optional[np.ndarray] = None,
    auto_threshold_samples = 500,
    min_win_size=30, 
    max_win_size=30*60,
    interval=4,
    sigmoid_k=7,
    weight_base=2,
):
    """
    Calculate the LA score (Localization Accuracy).

    Parameters:
    gts (list): List of ground truth arrays.
    preds (list): List of prediction arrays.
    thresholds (Optional[np.ndarray]): Array of thresholds.
    auto_threshold_samples (int): Number of samples for automatic threshold selection.
    min_win_size (int): Minimum window size.
    max_win_size (int): Maximum window size.
    interval (int): Interval for scoring points.
    sigmoid_k (int): Parameter k for the sigmoid function.
    weight_base (float): Base for the exponential weight decay.

    Returns:
    tuple: A tuple containing the LA score, LAR values, and precision values.
    """
    # Get start and end positions of GT
    gt_spans = [_find_first_last_positions(i) for i in gts]

    # Use sklearn's API to calculate precision for different thresholds
    fps, tps, prec_thresholds = _binary_clf_curve(np.concatenate(gts), np.concatenate(preds))
    precision = np.zeros_like(tps)
    np.divide(tps, tps + fps, out=precision, where=(tps + fps != 0))

    # Get thresholds for plotting curves
    if thresholds is not None:  # If thresholds are provided, use them
        thresholds = np.sort(np.unique(thresholds))[::-1]
        assert thresholds.min() >= 0 and thresholds.max() <= 1, "Thresholds must be in [0, 1]"
    elif len(prec_thresholds) > auto_threshold_samples:  # If too many thresholds, downsample
        thresholds = prec_thresholds[np.linspace(0, len(prec_thresholds)-1, auto_threshold_samples, dtype=int)]
        # Map precision to downsampled thresholds
        precision_list = []
        _search_idx = 0  # Search right until finding the first threshold >= t
        for t in thresholds:
            while _search_idx < len(prec_thresholds) and prec_thresholds[_search_idx] >= t:
                _search_idx += 1
            precision_list.append(precision[_search_idx-1])
        precision = np.array(precision_list)
    elif len(prec_thresholds) == 1:  # If only one threshold
        precision = np.array([precision[0], 1.0])
        thresholds = np.array([prec_thresholds[0], 1.0])
    else:  # Otherwise, use original thresholds
        thresholds = prec_thresholds

    # Iterate over thresholds to calculate LA-Recall
    lar_list = []
    weights = np.array([1 / (weight_base ** i) for i in range(max_win_size // interval + 1)])
    for t in thresholds:
        lar_list.append(cal_lar_given_thres(
            gt_spans, preds, t,
            func=_sigmoid_f,
            func_params=(sigmoid_k,),
            min_win_size=min_win_size,
            max_win_size=max_win_size,
            interval=interval,
            multi_point_decay_weights=weights,
        ))
    lar = np.array(lar_list)

    # Sort
    sort_indices = np.argsort(lar)
    lar = lar[sort_indices]
    prec = precision[sort_indices]
    score = np.sum(np.diff(lar) * prec[:-1])
    return score, lar, prec


if __name__ == '__main__':
    # Example usage of get_la_score function
    gts = [np.array([True, False, True])]
    preds = [np.array([0.9, 0.1, 0.8])]
    score, lar, prec = get_la_score(gts, preds)
    print(f"LaAP Score: {score}")
    print(f"LaRecall: {lar}")
    print(f"Precision: {prec}")