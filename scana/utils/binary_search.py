"""
Binary Search Utilities
=======================
Helper functions for binary-search-style temporal boundary refinement (M4).
"""

import numpy as np


def binary_search_boundary(
    scores: np.ndarray,
    low: int,
    high: int,
    threshold: float = 0.5,
    side: str = "onset",
) -> int:
    """
    Binary search for the transition point in a score curve.

    For onset: find the first frame >= threshold.
    For offset: find the last frame >= threshold.

    This is used as a fast initial estimate before LLM-based refinement.

    Parameters
    ----------
    scores : np.ndarray
        Frame-level anomaly scores.
    low : int
        Lower bound of search range.
    high : int
        Upper bound of search range.
    threshold : float
        Score threshold to consider a frame anomalous.
    side : str
        'onset' to find earliest above-threshold frame,
        'offset' to find latest above-threshold frame.

    Returns
    -------
    int
        Estimated boundary frame index.
    """
    low = max(0, low)
    high = min(len(scores) - 1, high)

    if side == "onset":
        # Find first frame above threshold
        for i in range(low, high + 1):
            if scores[i] >= threshold:
                return i
        return high
    elif side == "offset":
        # Find last frame above threshold
        for i in range(high, low - 1, -1):
            if scores[i] >= threshold:
                return i
        return low
    else:
        raise ValueError(f"Unknown side: {side}")


def adaptive_window(
    center: int,
    delta: int,
    total_length: int,
    iteration: int = 0,
    shrink_factor: float = 0.5,
) -> tuple[int, int]:
    """
    Compute an adaptive search window around a center point,
    shrinking by a factor each iteration (binary search style).

    Parameters
    ----------
    center : int
        Center frame index.
    delta : int
        Initial window radius.
    total_length : int
        Total number of frames (to clamp bounds).
    iteration : int
        Current iteration (0-based). Larger = smaller window.
    shrink_factor : float
        Multiplicative factor to shrink delta per iteration.

    Returns
    -------
    tuple[int, int]
        (low, high) frame indices for the search window.
    """
    effective_delta = max(1, int(delta * (shrink_factor ** iteration)))
    low = max(0, center - effective_delta)
    high = min(total_length - 1, center + effective_delta)
    return low, high


def merge_overlapping_windows(
    windows: list[tuple[int, int]],
    gap: int = 0,
) -> list[tuple[int, int]]:
    """
    Merge overlapping or adjacent anomaly windows.

    Parameters
    ----------
    windows : list[tuple[int, int]]
        List of (onset, offset) pairs, not necessarily sorted.
    gap : int
        Maximum gap between windows to still merge them.

    Returns
    -------
    list[tuple[int, int]]
        Merged list of non-overlapping windows.
    """
    if not windows:
        return []

    sorted_windows = sorted(windows, key=lambda w: w[0])
    merged: list[tuple[int, int]] = [sorted_windows[0]]

    for onset, offset in sorted_windows[1:]:
        prev_onset, prev_offset = merged[-1]
        if onset <= prev_offset + gap:
            # Merge
            merged[-1] = (prev_onset, max(prev_offset, offset))
        else:
            merged.append((onset, offset))

    return merged
