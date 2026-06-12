"""
LaAP: Latency-aware Average Precision
======================================
Official implementation from arXiv 2505.19022 (Kamino666/RethinkingVAD)
GitHub: https://github.com/Kamino666/RethinkingVAD

This module wraps the official ``get_la_score`` function from the RethinkingVAD
repo as the canonical LaAP implementation for SCANA. Our own code delegates to
the official implementation to ensure numbers are directly comparable to those
reported in the LaAP paper.

Key properties of the official implementation:
  - Uses sigmoid decay scoring (not linear)
  - Sliding-window LaRecall: min_win_size=30 frames, max_win_size=30*60 frames
  - Exponential detection-point weights (base=2)
  - Interval=4 frames between scored detection points

Usage (SCANA evaluate.py):
    from scana.metrics.laap import compute_laap_official, compute_laap_from_segments

Public API (maintained for backward compatibility with scana/evaluate.py):
    compute_laap(scores, gt_segments)            → float
    compute_laap_from_segments(scores, pred_segs, gt_segs) → float
    compute_laap_official(gts, preds)            → float  ← preferred
"""

import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Locate and import the official RethinkingVAD implementation
# ---------------------------------------------------------------------------

_REPO_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "RethinkingVAD",          # Anamoly_detection/RethinkingVAD
    Path("/home/svashistha/Anamoly_detection/RethinkingVAD"),
]

_official_get_la_score = None
for _candidate in _REPO_CANDIDATES:
    if (_candidate / "laap.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        try:
            from laap import get_la_score as _official_get_la_score  # noqa: E402
            break
        except ImportError:
            pass

if _official_get_la_score is None:
    import warnings
    warnings.warn(
        "Official RethinkingVAD laap.py not found. "
        "Falling back to our linear-decay implementation. "
        "Clone https://github.com/Kamino666/RethinkingVAD into Anamoly_detection/ "
        "to use the paper-exact metric.",
        stacklevel=2,
    )


# ---------------------------------------------------------------------------
# Public API: Official LaAP (preferred)
# ---------------------------------------------------------------------------

def compute_laap_official(
    gts: "list[np.ndarray]",
    preds: "list[np.ndarray]",
    **kwargs,
) -> float:
    """
    Compute LaAP using the official RethinkingVAD implementation.

    Parameters
    ----------
    gts : list of np.ndarray of bool
        Per-video binary ground-truth arrays (True = anomalous frame).
    preds : list of np.ndarray of float
        Per-video frame-level anomaly score arrays.
    **kwargs :
        Forwarded to ``get_la_score`` (e.g. min_win_size, max_win_size,
        interval, sigmoid_k, weight_base).

    Returns
    -------
    float
        LaAP scalar in [0, 1].
    """
    if _official_get_la_score is None:
        raise RuntimeError(
            "Official RethinkingVAD repo not found. "
            "Clone https://github.com/Kamino666/RethinkingVAD into Anamoly_detection/."
        )
    score, _, _ = _official_get_la_score(gts, preds, **kwargs)
    return float(score)


# ---------------------------------------------------------------------------
# Segment → array converter (used by evaluate.py M4 path)
# ---------------------------------------------------------------------------

def compute_laap_from_segments(
    scores: np.ndarray,
    pred_segments: "list[tuple[int, int]]",
    gt_segments: "list[tuple[int, int]]",
    **kwargs,
) -> float:
    """
    Compute LaAP when M4 provides refined predicted segments.

    Converts segments to binary arrays, then delegates to the official
    ``get_la_score`` function.

    Parameters
    ----------
    scores : np.ndarray
        Original frame-level anomaly scores (used for length only).
    pred_segments : list of (onset, offset) tuples from M4.
    gt_segments : list of (onset, offset) ground-truth tuples.
    **kwargs : forwarded to ``compute_laap_official``.

    Returns
    -------
    float
    """
    T = len(scores)

    # Build GT binary array
    gt = np.zeros(T, dtype=bool)
    for onset, offset in gt_segments:
        gt[max(0, onset): min(T, offset)] = True

    # Build refined score curve: keep original scores inside pred segments
    refined_scores = np.zeros(T, dtype=np.float64)
    for onset, offset in pred_segments:
        onset = max(0, int(onset))
        offset = min(T, int(offset))
        refined_scores[onset:offset] = scores[onset:offset]

    if gt.sum() == 0:
        return 0.0

    return compute_laap_official([gt], [refined_scores], **kwargs)


# ---------------------------------------------------------------------------
# Backward-compatible wrapper: compute_laap(scores, gt_segments)
# ---------------------------------------------------------------------------

def compute_laap(
    scores: np.ndarray,
    gt_segments: "list[tuple[int, int]]",
    **kwargs,
) -> float:
    """
    Compute LaAP from raw score curve + GT segment list.

    Thin wrapper over ``compute_laap_official`` that converts segment tuples
    to a binary array. This maintains backward compatibility with
    ``scana/evaluate.py`` which calls ``compute_laap(scores, gt_segs)``.

    Parameters
    ----------
    scores : np.ndarray
        Frame-level anomaly scores.
    gt_segments : list of (onset, offset) tuples (onset inclusive, offset exclusive).
    **kwargs : forwarded to ``compute_laap_official``.

    Returns
    -------
    float
    """
    T = len(scores)
    gt = np.zeros(T, dtype=bool)
    for onset, offset in gt_segments:
        gt[max(0, int(onset)): min(T, int(offset))] = True

    if gt.sum() == 0:
        return 0.0

    return compute_laap_official([gt], [scores], **kwargs)
