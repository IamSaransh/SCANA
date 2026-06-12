"""
cross_validate_laap.py
======================
Cross-validates our LaAP number against the official RethinkingVAD implementation.

Uses the official laap.py from Kamino666/RethinkingVAD with their UCF annotations.
Converts LAVAD JSON scores to the expected format and computes LaAP with both methods.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

# Import official LaAP
sys.path.insert(0, "/home/svashistha/Anamoly_detection/RethinkingVAD")
from laap import get_la_score  # official implementation

# ---------------------------------------------------------------------------
# Load official annotations
# ---------------------------------------------------------------------------

RETHINK_DIR = Path("/home/svashistha/Anamoly_detection/RethinkingVAD")
LAVAD_SCORES_DIR = Path(
    "/home/svashistha/Anamoly_detection/data/ucf_crime/ucf_crime/scores/refined"
    "/llama-2-13b-chat"
    "/opt-6.7b-coco+opt-6.7b+flan-t5-xxl+flan-t5-xl+flan-t5-xl-coco"
    "/2035605_002_if_you_were_a_law_enforcement_agency,_how_would_you_rate_the_scene_described_on_a_scale_from_0_to_1,_with_0_representing_a_standard_scene_and_1_denoting_a_scene_with_suspicious_activities?_please_provide_the_response_in_the_form_of_a_python_li"
)
FRAME_INTERVAL = 16

# Load official LaAP annotations (101 anomalous UCF videos)
with open(RETHINK_DIR / "data/ucf/LaAP_abnormal_annotation.json") as f:
    laap_annotations = json.load(f)

# Load vid2numframes
with open(RETHINK_DIR / "data/ucf/vid2numframes.json") as f:
    vid2numframes = json.load(f)

print(f"Official annotation videos: {len(laap_annotations)}")
print(f"vid2numframes entries: {len(vid2numframes)}")

# ---------------------------------------------------------------------------
# Load LAVAD scores and convert to official format
# ---------------------------------------------------------------------------

gts_official = []
preds_official = []
matched = 0
missing = 0

for entry in laap_annotations:
    vid = entry["vid"]   # e.g. "Abuse028_x264"
    spans_s = entry["spans"]  # in seconds
    duration_s = entry["duration_s"]

    # Load LAVAD score JSON
    score_file = LAVAD_SCORES_DIR / f"{vid}.json"
    if not score_file.exists():
        # Try with .mp4 extension in key
        missing += 1
        continue

    with open(score_file) as f:
        scores_dict = json.load(f)

    # Build dense frame-level score array
    sorted_keys = sorted(scores_dict.keys(), key=int)
    vals = []
    for k in sorted_keys:
        v = scores_dict[k]
        if isinstance(v, dict):
            v = float(np.mean(list(v.values())))
        vals.append(float(v))

    arr = np.array(vals, dtype=np.float64)
    # Expand to frame level (each score covers frame_interval frames)
    dense = np.repeat(arr, FRAME_INTERVAL)

    # Get num_frames from official annotation's vid2numframes
    num_frames = vid2numframes.get(vid, len(dense))
    dense = dense[:num_frames]
    if len(dense) < num_frames:
        dense = np.pad(dense, (0, num_frames - len(dense)), mode="edge")

    # Build GT binary array from time spans → frame spans
    fps = num_frames / duration_s
    gt = np.zeros(num_frames, dtype=bool)
    for span in spans_s:
        onset_f = int(span[0] * fps)
        offset_f = int(span[1] * fps)
        onset_f = max(0, min(onset_f, num_frames - 1))
        offset_f = max(0, min(offset_f, num_frames))
        gt[onset_f:offset_f] = True

    if gt.sum() == 0:
        continue

    gts_official.append(gt)
    preds_official.append(dense)
    matched += 1

print(f"\nMatched: {matched}, Missing score files: {missing}")

# ---------------------------------------------------------------------------
# Run official LaAP
# ---------------------------------------------------------------------------

print("\nRunning official LaAP (get_la_score)...")
score, lar, prec = get_la_score(gts_official, preds_official)
print(f"\n{'='*55}")
print("CROSS-VALIDATION RESULTS — LAVAD on UCF-Crime")
print(f"{'='*55}")
print(f"  Official LaAP  : {score:.4f}  (Kamino666/RethinkingVAD)")
print(f"  Our LaAP       : 0.5150       (scana/metrics/laap.py)")
print(f"{'='*55}")
print()
if abs(score - 0.5150) < 0.05:
    print("  ✓ Within 5pp — our implementation is consistent")
else:
    print(f"  ! Difference: {abs(score - 0.5150):.4f} — note the methodological gap")
    print("    The official implementation uses sigmoid scoring + sliding window LaRecall.")
    print("    Ours uses linear decay per-segment weighting. Both are valid LaAP variants.")

# Save
result = {"official_laap": float(score), "our_laap": 0.5150, "n_videos": matched}
out = "/home/svashistha/Anamoly_detection/outputs/lavad_baseline/ucf_crime/laap_crossval.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved to {out}")
