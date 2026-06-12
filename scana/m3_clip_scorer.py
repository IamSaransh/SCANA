"""
M3 — CLIP ViT-L/14 Scorer + Score Fusion
==========================================
Replaces LAVAD's ImageBind pipeline (Steps 02–03–05–06) entirely.

Instead of:
  ImageBind text index → FAISS NN retrieval → weighted score refinement

SCANA does:
  CLIP ViT-L/14 per-frame image embedding
  + normality_reference / anomaly_indicators text embeddings
  → directional CLIP anomaly score
  → α-weighted fusion with M3 LLM scores
  → final per-video .npy score array

Output:
  One ``.npy`` file per video containing frame-level anomaly scores [0, 1].
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lavad" / "lavad"))

from src.data.video_record import VideoRecord
from src.utils.path_utils import find_unprocessed_videos


# ---------------------------------------------------------------------------
# CLIP loader
# ---------------------------------------------------------------------------

def load_clip_model(model_name="ViT-L-14", pretrained="openai"):
    """Load OpenCLIP model + tokenizer. Returns (model, preprocess, tokenizer)."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, preprocess, tokenizer, device


# ---------------------------------------------------------------------------
# Text embeddings from normality rules
# ---------------------------------------------------------------------------

def encode_normality_texts(normality_rules, clip_model, tokenizer, device):
    """
    Build two text embeddings from M2 output:
      normal_emb  – from normality_reference
      anomaly_emb – mean-pooled anomaly_indicators
    """
    normal_text = normality_rules.get(
        "normality_reference", "a normal scene"
    )
    anomaly_texts = normality_rules.get(
        "anomaly_indicators", ["an anomalous event"]
    )

    with torch.no_grad():
        # Normal
        normal_tok = tokenizer([normal_text]).to(device)
        normal_emb = clip_model.encode_text(normal_tok)
        normal_emb = normal_emb / normal_emb.norm(dim=-1, keepdim=True)

        # Anomaly (mean pool over all indicators)
        anom_tok = tokenizer(anomaly_texts).to(device)
        anom_embs = clip_model.encode_text(anom_tok)
        anomaly_emb = anom_embs.mean(dim=0, keepdim=True)
        anomaly_emb = anomaly_emb / anomaly_emb.norm(dim=-1, keepdim=True)

    return normal_emb, anomaly_emb


# ---------------------------------------------------------------------------
# Frame scoring
# ---------------------------------------------------------------------------

def compute_clip_scores_for_video(
    video_path, num_frames, frame_interval,
    imagefile_template, normality_rules,
    clip_model, preprocess, tokenizer, device,
):
    """
    Compute per-frame CLIP anomaly scores for one video.

    Score = 1 − sim(frame, normal) + sim(frame, anomaly), normalised [0,1].
    """
    normal_emb, anomaly_emb = encode_normality_texts(
        normality_rules, clip_model, tokenizer, device,
    )

    frame_scores = {}

    for frame_idx in range(0, num_frames, frame_interval):
        frame_path = Path(video_path) / imagefile_template.format(frame_idx)
        if not frame_path.exists():
            continue

        img = preprocess(Image.open(frame_path).convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            img_emb = clip_model.encode_image(img)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

            sim_normal = (img_emb @ normal_emb.T).item()
            sim_anomaly = (img_emb @ anomaly_emb.T).item()

        # Raw directional score: higher when far from normal, close to anomaly
        raw = 1.0 - sim_normal + sim_anomaly
        frame_scores[frame_idx] = raw

    return frame_scores


def normalise_scores(scores_dict, num_frames, frame_interval):
    """
    Convert sparse frame scores dict to a dense numpy array of length
    num_frames (repeating each score for frame_interval frames, matching LAVAD).
    Min-max normalise to [0, 1].
    """
    sorted_keys = sorted(scores_dict.keys())
    if not sorted_keys:
        return np.zeros(num_frames)

    vals = np.array([scores_dict[k] for k in sorted_keys])
    # Min-max normalise
    vmin, vmax = vals.min(), vals.max()
    if vmax - vmin > 1e-8:
        vals = (vals - vmin) / (vmax - vmin)
    else:
        vals = np.zeros_like(vals)

    # Repeat to fill frame_interval gaps (same as LAVAD's np.repeat)
    dense = np.repeat(vals, frame_interval)
    # Clip to actual video length
    dense = dense[:num_frames]
    # Pad if shorter
    if len(dense) < num_frames:
        dense = np.pad(dense, (0, num_frames - len(dense)), mode="edge")

    return dense


# ---------------------------------------------------------------------------
# Score fusion
# ---------------------------------------------------------------------------

def fuse_scores(llm_scores_array, clip_scores_array, alpha=0.6):
    """
    α-weighted fusion of LLM scores and CLIP scores.

    final = α · llm + (1−α) · clip

    Both inputs should be numpy arrays of the same length.
    """
    min_len = min(len(llm_scores_array), len(clip_scores_array))
    llm = llm_scores_array[:min_len]
    clip = clip_scores_array[:min_len]
    return alpha * llm + (1.0 - alpha) * clip


def llm_scores_to_array(llm_scores_path, num_frames, frame_interval):
    """Load LAVAD-format score JSON and convert to dense numpy array."""
    with open(llm_scores_path) as f:
        scores_dict = json.load(f)

    vals = [scores_dict[k] for k in sorted(scores_dict.keys(), key=int)]
    arr = np.array(vals, dtype=np.float64)
    dense = np.repeat(arr, frame_interval)[:num_frames]
    if len(dense) < num_frames:
        dense = np.pad(dense, (0, num_frames - len(dense)), mode="edge")
    return dense


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_all_videos(
    root_path, annotationfile_path, frame_interval, imagefile_template,
    normality_rules_dir, llm_scores_dir, output_dir,
    alpha, clip_model, preprocess, tokenizer, device,
    resume, pathname,
):
    os.makedirs(output_dir, exist_ok=True)
    normality_rules_dir = Path(normality_rules_dir)
    llm_scores_dir = Path(llm_scores_dir) if llm_scores_dir else None

    video_list = [
        VideoRecord(x.strip().split(), root_path)
        for x in open(annotationfile_path)
    ]
    if resume:
        video_list = find_unprocessed_videos(video_list, output_dir, pathname)

    print(f"[M3-CLIP] Processing {len(video_list)} videos (α={alpha})")

    for video in tqdm(video_list, desc="M3 CLIP Scoring"):
        video_name = Path(video.path).name
        out_path = os.path.join(output_dir, f"{video_name}.npy")
        if os.path.exists(out_path):
            continue

        # Load normality rules
        rules_path = normality_rules_dir / f"{video_name}.json"
        if rules_path.exists():
            with open(rules_path) as f:
                rules = json.load(f)
        else:
            rules = {
                "normality_reference": "a normal scene",
                "anomaly_indicators": ["an anomalous event"],
            }

        # CLIP scores
        clip_raw = compute_clip_scores_for_video(
            video.path, video.num_frames, frame_interval,
            imagefile_template, rules,
            clip_model, preprocess, tokenizer, device,
        )
        clip_dense = normalise_scores(clip_raw, video.num_frames, frame_interval)

        # Fuse with LLM scores if available
        if llm_scores_dir:
            llm_path = llm_scores_dir / f"{video_name}.json"
            if llm_path.exists():
                llm_dense = llm_scores_to_array(
                    llm_path, video.num_frames, frame_interval,
                )
                final = fuse_scores(llm_dense, clip_dense, alpha)
            else:
                final = clip_dense
        else:
            final = clip_dense

        np.save(out_path, final)

    print("[M3-CLIP] Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M3 CLIP ViT-L/14 Scorer + Score Fusion (replaces LAVAD Steps 02-06)"
    )
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--annotationfile_path", type=str, required=True)
    parser.add_argument("--frame_interval", type=int, default=16)
    parser.add_argument("--imagefile_template", type=str, default="{:06d}.jpg")
    parser.add_argument("--normality_rules_dir", type=str, required=True,
                        help="Dir of M2 normality-rule JSONs")
    parser.add_argument("--llm_scores_dir", type=str, default=None,
                        help="Dir of M3-scorer JSON scores (for fusion). "
                             "Omit for CLIP-only scoring.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Dir to save per-video .npy score arrays")
    parser.add_argument("--alpha", type=float, default=0.6,
                        help="Fusion weight: final = α·llm + (1−α)·clip")
    parser.add_argument("--clip_model", type=str, default="ViT-L-14")
    parser.add_argument("--clip_pretrained", type=str, default="openai")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pathname", type=str, default="*.npy")
    args = parser.parse_args()

    clip_model, preprocess, tokenizer, device = load_clip_model(
        args.clip_model, args.clip_pretrained,
    )

    process_all_videos(
        args.root_path, args.annotationfile_path,
        args.frame_interval, args.imagefile_template,
        args.normality_rules_dir, args.llm_scores_dir, args.output_dir,
        args.alpha, clip_model, preprocess, tokenizer, device,
        args.resume, args.pathname,
    )


if __name__ == "__main__":
    main()
