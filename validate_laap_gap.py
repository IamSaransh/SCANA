"""
validate_laap_gap.py
====================
Compute LaAP on LAVAD's pre-computed JSON score files.

Reads:
  - LAVAD refined score JSONs: {video_name}.json → {frame_idx: float_score}
  - UCF-Crime temporal annotation file (LAVAD format)

Outputs:
  - Per-video LaAP
  - Mean LaAP across all anomalous videos
  - ROC-AUC for cross-check (should match ~80.34%)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "lavad" / "lavad"))


# ---------------------------------------------------------------------------
# LaAP (inline — no module dependency)
# ---------------------------------------------------------------------------

def _latency_weights(seg_len, decay="linear"):
    if seg_len <= 1:
        return np.ones(max(seg_len, 1))
    if decay == "linear":
        return np.linspace(1.0, 0.0, seg_len, endpoint=False)
    tau = seg_len / 3.0
    return np.exp(-np.arange(seg_len, dtype=np.float64) / tau)


def compute_laap(scores, gt_segments, decay="linear", n_thresholds=200):
    if not gt_segments or len(scores) == 0:
        return 0.0

    T = len(scores)
    gt_mask = np.zeros(T, dtype=bool)
    latency_weights = np.zeros(T, dtype=np.float64)

    for onset, offset in gt_segments:
        onset = max(0, int(onset))
        offset = min(T, int(offset))
        if offset <= onset:
            continue
        gt_mask[onset:offset] = True
        w = _latency_weights(offset - onset, decay)
        latency_weights[onset:offset] = w

    wsum = latency_weights.sum()
    if wsum == 0:
        return 0.0
    latency_weights /= wsum

    thresholds = np.linspace(float(scores.max()), float(scores.min()), n_thresholds)
    precisions, recalls = [], []

    for thresh in thresholds:
        pred = scores >= thresh
        tp_mask = pred & gt_mask
        tp_w = (latency_weights * tp_mask).sum()
        fp = int(pred.sum()) - int(tp_mask.sum())

        recall = tp_w
        n_pred = int(pred.sum())
        if n_pred > 0:
            precision = tp_w / (tp_w + fp / T)
        else:
            precision = 1.0

        precisions.append(precision)
        recalls.append(recall)

    recalls = np.array(recalls)
    precisions = np.array(precisions)
    idx = np.argsort(recalls)
    recalls = recalls[idx]
    precisions = precisions[idx]

    laap = float(np.trapz(precisions, recalls))
    return max(laap, 0.0)


# ---------------------------------------------------------------------------
# Annotation parsing (UCF-Crime LAVAD format)
# ---------------------------------------------------------------------------

def parse_temporal_annotations(annotation_path):
    """
    Parse Temporal_Anomaly_Annotation_for_Testing_Videos.txt
    Format: video_name.mp4  num_segs  start1 end1 start2 end2 ... -1 -1
    """
    annotations = {}
    with open(annotation_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            video_name = Path(parts[0]).stem  # strip .mp4 → video stem
            nums = [int(x) for x in parts[2:]]
            segments = []
            for i in range(0, len(nums) - 1, 2):
                if nums[i] == -1:
                    break
                segments.append((nums[i], nums[i + 1]))
            if segments:
                annotations[video_name] = segments
    return annotations


def parse_annotationfile(annotationfile_path, root_path):
    """Parse test.txt → list of (video_name, start_frame, end_frame, label)."""
    records = []
    with open(annotationfile_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            video_name = Path(parts[0]).name
            start_frame = int(parts[1])
            end_frame = int(parts[2])
            label = int(parts[3].split(",")[0])
            records.append((video_name, start_frame, end_frame, label))
    return records


# ---------------------------------------------------------------------------
# Score loading (LAVAD JSON format)
# ---------------------------------------------------------------------------

def load_lavad_scores(scores_dir, video_name, num_frames, frame_interval=16, num_neighbors=10):
    """Load LAVAD refined score JSON and convert to dense frame array."""
    score_path = Path(scores_dir) / f"{video_name}.json"
    if not score_path.exists():
        return None

    with open(score_path) as f:
        scores_dict = json.load(f)

    # LAVAD stores scores as {frame_idx: {nn_idx: score}} after refinement
    # or {frame_idx: score} for raw scores
    sorted_keys = sorted(scores_dict.keys(), key=int)
    vals = []
    for k in sorted_keys:
        v = scores_dict[k]
        if isinstance(v, dict):
            # Refined scores: simple mean over neighbors
            v = float(np.mean(list(v.values())))
        vals.append(float(v))

    arr = np.array(vals, dtype=np.float64)
    dense = np.repeat(arr, frame_interval)
    dense = dense[:num_frames]
    if len(dense) < num_frames:
        dense = np.pad(dense, (0, num_frames - len(dense)), mode="edge")
    return dense


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute LaAP on LAVAD scores")
    parser.add_argument("--scores_dir", type=str, required=True,
                        help="Dir of LAVAD per-video .json score files")
    parser.add_argument("--annotationfile_path", type=str, required=True,
                        help="LAVAD test.txt annotation file")
    parser.add_argument("--annotation_file", type=str, required=True,
                        help="Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
    parser.add_argument("--root_path", type=str, default="",
                        help="Root path to frames (used for num_frames if needed)")
    parser.add_argument("--frame_interval", type=int, default=16)
    parser.add_argument("--num_neighbors", type=int, default=10)
    parser.add_argument("--normal_label", type=int, default=0)
    parser.add_argument("--decay", type=str, default="linear")
    args = parser.parse_args()

    # Load annotations
    temporal_anns = parse_temporal_annotations(args.annotation_file)
    video_records = parse_annotationfile(args.annotationfile_path, args.root_path)

    all_scores_flat = []
    all_labels_flat = []
    laaps = []
    missing = 0

    print(f"\nComputing LaAP on {len(video_records)} videos...")
    print(f"Scores dir: {args.scores_dir}\n")

    for video_name, start_frame, end_frame, label in video_records:
        num_frames = end_frame - start_frame + 1
        stem = Path(video_name).stem

        scores = load_lavad_scores(
            args.scores_dir, video_name,
            num_frames, args.frame_interval, args.num_neighbors
        )
        if scores is None:
            missing += 1
            continue

        # Build GT labels
        gt_segs_temporal = temporal_anns.get(stem, [])

        # Convert absolute frame numbers → relative to video start
        gt_segs_relative = [
            (max(0, s - start_frame), min(num_frames, e - start_frame))
            for s, e in gt_segs_temporal
        ]

        # Binary label for ROC-AUC
        gt_mask = np.zeros(num_frames, dtype=int)
        for s, e in gt_segs_relative:
            gt_mask[s:e] = 1

        all_scores_flat.extend(scores.tolist())
        all_labels_flat.extend(gt_mask.tolist())

        # LaAP only on anomalous videos
        if gt_segs_relative:
            laap = compute_laap(scores, gt_segs_relative, args.decay)
            laaps.append(laap)

    all_scores_flat = np.array(all_scores_flat)
    all_labels_flat = np.array(all_labels_flat)

    # ROC-AUC (sanity check — should match ~80.34%)
    roc_auc = roc_auc_score(all_labels_flat, all_scores_flat)
    mean_laap = float(np.mean(laaps)) if laaps else 0.0

    print("=" * 55)
    print("LAVAD BASELINE — UCF-Crime")
    print("=" * 55)
    print(f"  Videos evaluated : {len(video_records) - missing}")
    print(f"  Missing score files: {missing}")
    print(f"  Anomalous videos for LaAP: {len(laaps)}")
    print()
    print(f"  ROC-AUC  : {roc_auc:.4f}  (expect ~0.8034)")
    print(f"  LaAP     : {mean_laap:.4f}  ← Gap 2 baseline")
    print()
    print(f"  Gap 2 delta (AUC - LaAP): {roc_auc - mean_laap:.4f}")
    print("=" * 55)

    # Save
    out = {
        "roc_auc": roc_auc,
        "laap": mean_laap,
        "n_videos": len(video_records) - missing,
        "n_anomalous": len(laaps),
    }
    out_path = "outputs/lavad_baseline/ucf_crime/laap_result.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
