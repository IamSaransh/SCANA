"""
SCANA Evaluation
=================
Computes AUC-ROC, AP, and LaAP metrics.

Reuses LAVAD's ground-truth loading logic (``temporal_testing_annotations``,
``get_video_labels``) for consistency, then adds LaAP on top.

Usage:
    python -m scana.evaluate \
        --root_path     data/ucf_crime/frames \
        --annotationfile_path data/ucf_crime/annotations/test.txt \
        --temporal_annotation_file data/ucf_crime/annotations/Temporal_Anomaly_Annotation.txt \
        --scores_dir    outputs/scores/ucf_crime/ \
        --refined_segments_dir outputs/refined_segments/ucf_crime/ \
        --frame_interval 16 \
        --normal_label   0 \
        --metrics auc laap
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lavad" / "lavad"))

from src.data.video_record import VideoRecord

from scana.metrics.laap import compute_laap, compute_laap_from_segments


# ---------------------------------------------------------------------------
# Ground-truth loading  (ported from LAVAD's src/eval.py)
# ---------------------------------------------------------------------------

def temporal_testing_annotations(filepath):
    """Parse LAVAD-format temporal annotation file."""
    annotations = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            video_name = str(Path(parts[0]).stem)
            annotations[video_name] = parts[2:]
    return annotations


def get_video_labels(video, annotations, normal_label):
    """Build frame-level label array for one video (from LAVAD eval.py)."""
    video_name = Path(video.path).name
    ann = [x for x in annotations.get(video_name, []) if x != "-1"]
    starts = ann[::2]
    stops = ann[1::2]

    labels = []
    for fi in range(video.num_frames):
        label = normal_label
        if len(video.label) == 1:
            for s, e, lb in zip(starts, stops, video.label * len(starts)):
                if int(s) <= fi + video.start_frame <= int(e):
                    label = lb
        else:
            vlabels = list(video.label)
            if len(vlabels) < len(starts):
                vlabels.extend([video.label[-1]] * (len(starts) - len(vlabels)))
            for s, e, lb in zip(starts, stops, vlabels):
                if int(s) <= fi + video.start_frame <= int(e):
                    label = lb
        labels.append(label)
    return labels


def get_gt_segments(video, annotations):
    """Extract (onset, offset) segment tuples relative to start_frame."""
    video_name = Path(video.path).name
    ann = [x for x in annotations.get(video_name, []) if x != "-1"]
    starts = ann[::2]
    stops = ann[1::2]
    return [
        (int(s) - video.start_frame, int(e) - video.start_frame)
        for s, e in zip(starts, stops)
    ]


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(
    root_path, annotationfile_path, temporal_annotation_file,
    scores_dir, frame_interval, normal_label,
    refined_segments_dir=None, metrics=None,
):
    if metrics is None:
        metrics = ["auc"]

    scores_dir = Path(scores_dir)
    video_list = [
        VideoRecord(x.strip().split(), root_path) for x in open(annotationfile_path)
    ]

    annotations = {}
    if temporal_annotation_file and os.path.isfile(temporal_annotation_file):
        annotations = temporal_testing_annotations(temporal_annotation_file)

    all_scores = []
    all_labels = []
    per_video_laap = []

    for video in video_list:
        video_name = Path(video.path).name

        # Load scores — try .npy first (SCANA), then .json (LAVAD)
        npy_path = scores_dir / f"{video_name}.npy"
        json_path = scores_dir / f"{video_name}.json"

        if npy_path.exists():
            video_scores = np.load(npy_path)
        elif json_path.exists():
            with open(json_path) as f:
                sd = json.load(f)
            vals = [sd[k] for k in sorted(sd.keys(), key=int)]
            video_scores = np.repeat(vals, frame_interval)
        else:
            continue

        video_scores = video_scores[: video.num_frames]

        # Labels
        if annotations:
            video_labels = get_video_labels(video, annotations, normal_label)
            min_len = min(len(video_scores), len(video_labels))
            all_scores.append(video_scores[:min_len])
            all_labels.append(np.array(video_labels[:min_len]))

        # LaAP per-video
        if "laap" in metrics and annotations:
            gt_segs = get_gt_segments(video, annotations)
            if gt_segs:
                if refined_segments_dir:
                    seg_path = Path(refined_segments_dir) / f"{video_name}.json"
                    if seg_path.exists():
                        with open(seg_path) as f:
                            seg_data = json.load(f)
                        pred_segs = [
                            (s["onset"], s["offset"])
                            for s in seg_data.get("segments", [])
                        ]
                        laap = compute_laap_from_segments(video_scores, pred_segs, gt_segs)
                    else:
                        laap = compute_laap(video_scores, gt_segs)
                else:
                    laap = compute_laap(video_scores, gt_segs)
                per_video_laap.append(laap)

    # Compute aggregate metrics
    results = {}

    if all_scores and all_labels:
        flat_scores = np.concatenate(all_scores)
        flat_labels = np.concatenate(all_labels)
        flat_binary = (flat_labels != normal_label).astype(int)

        if "auc" in metrics:
            fpr, tpr, _ = roc_curve(flat_binary, flat_scores)
            roc_auc = sk_auc(fpr, tpr)
            results["AUC-ROC"] = roc_auc
            print(f"  AUC-ROC: {roc_auc:.4f}")

        if "ap" in metrics:
            ap = average_precision_score(flat_binary, flat_scores)
            results["AP"] = ap
            print(f"  AP:      {ap:.4f}")

    if "laap" in metrics and per_video_laap:
        mean_laap = float(np.mean(per_video_laap))
        results["LaAP"] = mean_laap
        print(f"  LaAP:    {mean_laap:.4f}  ({len(per_video_laap)} anomalous videos)")

    # Save results
    out_dir = scores_dir.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = scores_dir.name
    results_path = out_dir / f"{dataset_name}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[EVAL] Results saved to {results_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SCANA Evaluation")
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--annotationfile_path", type=str, required=True)
    parser.add_argument("--temporal_annotation_file", type=str, default=None)
    parser.add_argument("--scores_dir", type=str, required=True)
    parser.add_argument("--refined_segments_dir", type=str, default=None)
    parser.add_argument("--frame_interval", type=int, default=16)
    parser.add_argument("--normal_label", type=int, default=0)
    parser.add_argument("--metrics", nargs="+", default=["auc"],
                        choices=["auc", "ap", "laap"])
    args = parser.parse_args()

    evaluate(
        args.root_path, args.annotationfile_path,
        args.temporal_annotation_file, args.scores_dir,
        args.frame_interval, args.normal_label,
        args.refined_segments_dir, args.metrics,
    )


if __name__ == "__main__":
    main()
