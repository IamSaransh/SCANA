"""
M4: Temporal Boundary Refinement
=================================
Frozen LLM (LLaMA-3-70B) applies chain-of-thought reasoning over dense caption
sequences to precisely locate onset and offset frames within coarse anomaly windows
detected by M3.

Integrates with LAVAD's data formats:
  - Reads .npy score arrays from M3-CLIP
  - Reads caption JSONs (LAVAD format: {frame_idx_str: caption_str})
  - Reads M2 normality rules
  - Outputs refined segment JSONs

Enables evaluation with LaAP (Latency-aware Average Precision).
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lavad" / "lavad"))

from src.data.video_record import VideoRecord


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

ONSET_PROMPT = (
    "You are analyzing a surveillance video of a {environment}.\n\n"
    "Expected normal behavior: {normality_reference}\n\n"
    "Below are frame-by-frame descriptions in chronological order.\n"
    "Frame numbers are provided. Analyze carefully.\n\n"
    "{caption_sequence}\n\n"
    "Think step by step:\n"
    "1. Read each frame description carefully in order.\n"
    "2. Find the FIRST frame where behavior deviates from: {normality_reference}\n"
    "3. Be precise — the onset is the frame where the anomaly BEGINS, not where it peaks.\n\n"
    "Respond with EXACTLY this format:\n"
    "ONSET: <frame_number>\n"
    "BEHAVIOR: <one sentence describing the anomalous behavior>\n"
    "CONFIDENCE: <high | medium | low>"
)

OFFSET_PROMPT = (
    "You are analyzing a surveillance video of a {environment}.\n\n"
    "Expected normal behavior: {normality_reference}\n\n"
    "Below are frame-by-frame descriptions in chronological order.\n\n"
    "{caption_sequence}\n\n"
    "Think step by step:\n"
    "1. Scan from the latest frame backward.\n"
    "2. Identify the last frame where anomalous behavior is still present.\n"
    "3. The frame AFTER this is where normal behavior resumes.\n\n"
    "Respond with EXACTLY this format:\n"
    "OFFSET: <frame_number>\n"
    "CONFIDENCE: <high | medium | low>"
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_boundary_response(response, side, valid_frames):
    """Parse LLM response for onset/offset frame number and confidence."""
    tag = "ONSET" if side == "onset" else "OFFSET"
    match = re.search(rf"{tag}:\s*(\d+)", response)
    if not match:
        return None, "low"

    frame = int(match.group(1))

    # Snap to nearest valid frame index
    if valid_frames and frame not in valid_frames:
        diffs = [abs(f - frame) for f in valid_frames]
        frame = valid_frames[int(np.argmin(diffs))]

    conf_match = re.search(r"CONFIDENCE:\s*(high|medium|low)", response, re.IGNORECASE)
    confidence = conf_match.group(1).lower() if conf_match else "low"

    return frame, confidence


# ---------------------------------------------------------------------------
# Window detection
# ---------------------------------------------------------------------------

def detect_anomaly_windows(scores, threshold=0.5, min_length=5):
    """
    Threshold a score curve into discrete anomaly windows.

    Returns list of (onset_frame, offset_frame) tuples.
    """
    above = (scores >= threshold).astype(int)
    windows = []
    start = None

    for i, val in enumerate(above):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            if (i - start) >= min_length:
                windows.append((start, i))
            start = None

    if start is not None and (len(above) - start) >= min_length:
        windows.append((start, len(above)))

    return windows


# ---------------------------------------------------------------------------
# Boundary refinement
# ---------------------------------------------------------------------------

def _refine_one_boundary(
    t_boundary, captions, normality_rules,
    llm_model, tokenizer, delta, max_iterations,
    side, device="cuda",
):
    """Iterative binary-search + CoT refinement for one boundary."""
    all_frame_indices = sorted(captions.keys())
    low = max(0, t_boundary - delta)
    high = t_boundary + delta
    estimate = t_boundary

    env = normality_rules.get("scene_descriptor", {}).get("environment", "unknown")
    nref = normality_rules.get("normality_reference", "normal activity")

    for _ in range(max_iterations):
        window_frames = [f for f in all_frame_indices if low <= f <= high]
        if not window_frames:
            break

        caption_seq = "\n".join(f"Frame {f}: {captions[f]}" for f in window_frames)
        template = ONSET_PROMPT if side == "onset" else OFFSET_PROMPT
        prompt = template.format(
            environment=env, normality_reference=nref,
            caption_sequence=caption_seq,
        )

        messages = [
            {"role": "system", "content": "You are a precise video analysis assistant."},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=4096
        ).to(device)
        with torch.no_grad():
            ids = llm_model.generate(
                **inputs, max_new_tokens=150,
                temperature=0.0, do_sample=False,
            )
        gen = ids[:, inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(gen[0], skip_special_tokens=True)

        parsed_frame, confidence = parse_boundary_response(response, side, window_frames)
        if parsed_frame is None:
            break

        estimate = parsed_frame
        if confidence == "high":
            break

        half = max(delta // 2, 1)
        if side == "onset":
            low, high = max(0, estimate - half), estimate + half
        else:
            low, high = estimate - half, estimate + half
        delta = half

    return estimate


def refine_boundary(
    candidate_window, captions, normality_rules,
    llm_model, tokenizer, delta=20, max_iterations=3, device="cuda",
):
    """Refine both onset and offset of a coarse anomaly window."""
    t_start, t_end = candidate_window

    onset = _refine_one_boundary(
        t_start, captions, normality_rules,
        llm_model, tokenizer, delta, max_iterations, "onset", device,
    )
    offset = _refine_one_boundary(
        t_end, captions, normality_rules,
        llm_model, tokenizer, delta, max_iterations, "offset", device,
    )

    if onset >= offset:
        onset, offset = t_start, t_end

    return onset, offset, {
        "original_window": [t_start, t_end],
        "refined_onset": onset,
        "refined_offset": offset,
    }


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_videos(
    root_path, annotationfile_path,
    scores_dir, captions_dir, normality_rules_dir, output_dir,
    llm_model, tokenizer,
    score_threshold=0.5, delta=20, max_iterations=3,
    min_window_length=5, device="cuda",
):
    os.makedirs(output_dir, exist_ok=True)
    scores_dir = Path(scores_dir)
    captions_dir = Path(captions_dir)
    rules_dir = Path(normality_rules_dir)

    video_list = [
        VideoRecord(x.strip().split(), root_path)
        for x in open(annotationfile_path)
    ]

    refined_count = 0
    for video in tqdm(video_list, desc="M4 Temporal Refine"):
        video_name = Path(video.path).name
        out_path = os.path.join(output_dir, f"{video_name}.json")
        if os.path.exists(out_path):
            continue

        # Load score curve (.npy from M3-CLIP)
        score_path = scores_dir / f"{video_name}.npy"
        if not score_path.exists():
            continue
        scores = np.load(score_path)

        # Detect coarse windows
        windows = detect_anomaly_windows(scores, score_threshold, min_window_length)
        if not windows:
            with open(out_path, "w") as f:
                json.dump({"video": video_name, "segments": []}, f, indent=2)
            continue

        # Load captions (LAVAD format: {frame_idx_str: caption_str})
        caption_path = captions_dir / f"{video_name}.json"
        if not caption_path.exists():
            continue
        with open(caption_path) as f:
            captions_raw = json.load(f)
        captions = {int(k): v for k, v in captions_raw.items()}

        # Load normality rules
        rules_path = rules_dir / f"{video_name}.json"
        if not rules_path.exists():
            continue
        with open(rules_path) as f:
            rules = json.load(f)

        # Refine each window
        segments = []
        for window in windows:
            onset, offset, meta = refine_boundary(
                window, captions, rules,
                llm_model, tokenizer, delta, max_iterations, device,
            )
            segments.append({
                "onset": onset, "offset": offset,
                "coarse_onset": window[0], "coarse_offset": window[1],
                "metadata": meta,
            })

        with open(out_path, "w") as f:
            json.dump({"video": video_name, "segments": segments}, f, indent=2)
        refined_count += 1

    print(f"[M4] Refined boundaries for {refined_count} videos")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M4: Temporal Boundary Refinement via LLM CoT"
    )
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--annotationfile_path", type=str, required=True)
    parser.add_argument("--scores_dir", type=str, required=True,
                        help="Dir of M3-CLIP .npy score files")
    parser.add_argument("--captions_dir", type=str, required=True,
                        help="Dir of caption JSONs")
    parser.add_argument("--normality_rules_dir", type=str, required=True,
                        help="Dir of M2 normality rule JSONs")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model", type=str,
                        default="meta-llama/Meta-Llama-3-70B-Instruct")
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--delta", type=int, default=20)
    parser.add_argument("--max_iterations", type=int, default=3)
    parser.add_argument("--min_window_length", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[M4] Loading LLM: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model.eval()

    process_videos(
        args.root_path, args.annotationfile_path,
        args.scores_dir, args.captions_dir, args.normality_rules_dir,
        args.output_dir, model, tokenizer,
        args.score_threshold, args.delta, args.max_iterations,
        args.min_window_length, args.device,
    )
    print("[M4] Done.")


if __name__ == "__main__":
    main()
