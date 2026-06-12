"""
M1: Scene Context Encoder
=========================
Frozen VLM (Qwen2.5-VL-7B) extracts scene descriptors from K sparse keyframes.
Runs once per video before captioning begins.

Supports two modes:
  1. Pre-extracted frames (LAVAD format): reads `{:06d}.jpg` from frame directories
  2. Raw video mode: extracts keyframes directly from video files via cv2

Output: JSON scene descriptor per video containing environment, time_of_day,
        lighting, density, typical_activities, notable_objects.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Allow importing from LAVAD source tree
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lavad" / "lavad"))

try:
    from src.data.video_record import VideoRecord
except ImportError:
    VideoRecord = None  # Graceful fallback if LAVAD not available


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

M1_PROMPT_DEFAULT = (
    "Analyze this surveillance video frame and answer the following questions.\n"
    "Respond ONLY as a valid JSON object. No explanation, no markdown, no code blocks.\n\n"
    "{\n"
    '  "environment": "<type of location, e.g. indoor parking, hospital corridor, '
    'street, school playground, shopping mall, office>",\n'
    '  "time_of_day": "<nighttime | daytime | dawn_dusk | unknown>",\n'
    '  "lighting": "<well-lit | poorly-lit | mixed>",\n'
    '  "density": "<sparse | moderate | crowded>",\n'
    '  "typical_activities": ["<activity 1>", "<activity 2>", "..."],\n'
    '  "notable_objects": ["<object 1>", "<object 2>", "..."]\n'
    "}"
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def load_prompt(prompt_path=None):
    """Load the M1 prompt template from disk or fall back to the default."""
    if prompt_path and os.path.isfile(prompt_path):
        with open(prompt_path, "r") as f:
            return f.read().strip()
    return M1_PROMPT_DEFAULT


def extract_json(text):
    """Extract the first JSON object from a string that may contain extra text."""
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                return text[start : i + 1]
    return text


def get_keyframe_indices_from_video(video_path, interval_sec=30, max_frames=10):
    """
    Get keyframe indices from a raw video file.

    Returns list of (frame_index, PIL.Image) tuples.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval_frames = int(fps * interval_sec)

    indices = list(range(0, total_frames, interval_frames))[:max_frames]
    if not indices:
        indices = [0]

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((idx, Image.fromarray(rgb)))
    cap.release()
    return frames


def get_keyframes_from_extracted(
    frame_dir, num_frames, imagefile_template="{:06d}.jpg",
    interval_sec=30, fps=30.0, max_frames=10
):
    """
    Get keyframes from LAVAD's pre-extracted frame directory.

    Parameters
    ----------
    frame_dir : str
        Path to directory containing extracted frames (e.g. frames/VideoName/).
    num_frames : int
        Total number of frames in the video.
    imagefile_template : str
        Frame filename template (LAVAD default: "{:06d}.jpg").
    interval_sec : int
        Seconds between keyframes.
    fps : float
        Video FPS.
    max_frames : int
        Maximum keyframes to return.

    Returns list of (frame_index, PIL.Image) tuples.
    """
    interval_frames = int(fps * interval_sec)
    indices = list(range(0, num_frames, interval_frames))[:max_frames]
    if not indices:
        indices = [0]

    frames = []
    for idx in indices:
        frame_path = os.path.join(frame_dir, imagefile_template.format(idx))
        if os.path.exists(frame_path):
            img = Image.open(frame_path).convert("RGB")
            frames.append((idx, img))
    return frames


def aggregate_descriptors(descriptors):
    """
    Aggregate multiple per-keyframe descriptors into a single scene descriptor.

    Strategy:
      - Categorical fields: majority vote
      - List fields: union, ordered by frequency
    """
    if not descriptors:
        return {}
    if len(descriptors) == 1:
        return descriptors[0]

    aggregated = {}

    # Categorical fields — majority vote
    for key in ("environment", "time_of_day", "lighting", "density"):
        values = [d.get(key, "unknown") for d in descriptors if key in d]
        if values:
            aggregated[key] = Counter(values).most_common(1)[0][0]
        else:
            aggregated[key] = "unknown"

    # List fields — union sorted by frequency
    for key in ("typical_activities", "notable_objects"):
        all_items = []
        for d in descriptors:
            items = d.get(key, [])
            if isinstance(items, list):
                all_items.extend(items)
        counter = Counter(all_items)
        aggregated[key] = [item for item, _ in counter.most_common()]

    return aggregated


# ---------------------------------------------------------------------------
# Core M1 inference
# ---------------------------------------------------------------------------

def query_vlm(pil_image, prompt, model, processor, device="cuda"):
    """Run a single VLM query on one frame. Returns parsed dict or None."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text_input],
        images=[pil_image],
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.0,
            do_sample=False,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    text_out = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    try:
        return json.loads(extract_json(text_out))
    except json.JSONDecodeError:
        return None


def run_m1_on_frames(keyframes, model, processor, prompt=None, device="cuda"):
    """
    Run M1 on a list of (frame_index, PIL.Image) keyframes.

    Returns aggregated scene descriptor dict.
    """
    if prompt is None:
        prompt = M1_PROMPT_DEFAULT

    responses = []
    for _idx, pil_img in keyframes:
        result = query_vlm(pil_img, prompt, model, processor, device)
        if result is not None:
            responses.append(result)

    return aggregate_descriptors(responses)


# ---------------------------------------------------------------------------
# Batch processing — LAVAD-aligned (uses VideoRecord + pre-extracted frames)
# ---------------------------------------------------------------------------

def process_with_video_records(
    root_path, annotationfile_path, output_dir,
    model, processor, prompt=None,
    imagefile_template="{:06d}.jpg", fps=30.0,
    keyframe_interval=30, max_frames=10, device="cuda",
):
    """
    Run M1 on all videos defined by LAVAD's annotation file.

    Uses pre-extracted frames from LAVAD Step 00.
    """
    os.makedirs(output_dir, exist_ok=True)

    with open(annotationfile_path) as f:
        video_list = [
            VideoRecord(line.strip().split(), root_path)
            for line in f
        ]

    print(f"[M1] Processing {len(video_list)} videos (pre-extracted frames)")

    for video in tqdm(video_list, desc="M1 Scene Context"):
        video_name = Path(video.path).name
        out_path = os.path.join(output_dir, f"{video_name}.json")

        if os.path.exists(out_path):
            continue

        try:
            keyframes = get_keyframes_from_extracted(
                video.path, video.num_frames, imagefile_template,
                keyframe_interval, fps, max_frames,
            )
            if not keyframes:
                print(f"[M1] No keyframes for {video_name}, skipping")
                continue

            descriptor = run_m1_on_frames(
                keyframes, model, processor, prompt, device
            )
            with open(out_path, "w") as f:
                json.dump(descriptor, f, indent=2)
        except Exception as e:
            print(f"[M1] Error processing {video_name}: {e}")
            continue


# ---------------------------------------------------------------------------
# Batch processing — raw video mode (no pre-extracted frames needed)
# ---------------------------------------------------------------------------

def process_raw_videos(
    video_dir, output_dir, model, processor, prompt=None,
    keyframe_interval=30, max_frames=10, device="cuda",
):
    """Run M1 on raw video files (no pre-extracted frames needed)."""
    os.makedirs(output_dir, exist_ok=True)
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}

    video_paths = sorted(
        str(p) for p in Path(video_dir).rglob("*")
        if p.suffix.lower() in video_extensions
    )

    print(f"[M1] Processing {len(video_paths)} raw videos")

    for vp in tqdm(video_paths, desc="M1 Scene Context"):
        video_name = Path(vp).stem
        out_path = os.path.join(output_dir, f"{video_name}.json")

        if os.path.exists(out_path):
            continue

        try:
            keyframes = get_keyframe_indices_from_video(
                vp, keyframe_interval, max_frames
            )
            descriptor = run_m1_on_frames(
                keyframes, model, processor, prompt, device
            )
            with open(out_path, "w") as f:
                json.dump(descriptor, f, indent=2)
        except Exception as e:
            print(f"[M1] Error processing {vp}: {e}")
            continue


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M1: Scene Context Encoder – extract scene descriptors"
    )
    # LAVAD-compatible arguments
    parser.add_argument("--root_path", type=str, default=None,
                        help="Root path to pre-extracted frames (LAVAD mode)")
    parser.add_argument("--annotationfile_path", type=str, default=None,
                        help="LAVAD annotation file path")
    parser.add_argument("--imagefile_template", type=str, default="{:06d}.jpg",
                        help="Frame filename template")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Video FPS (for keyframe spacing)")

    # Raw video mode arguments
    parser.add_argument("--video_dir", type=str, default=None,
                        help="Directory of raw videos (alternative to LAVAD mode)")

    # Common arguments
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for scene descriptor JSONs")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                        help="HuggingFace VLM model ID")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="Path to custom prompt template")
    parser.add_argument("--keyframe_interval", type=int, default=30,
                        help="Seconds between keyframes")
    parser.add_argument("--max_frames", type=int, default=10,
                        help="Maximum keyframes per video")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Validate mode
    lavad_mode = args.root_path is not None and args.annotationfile_path is not None
    raw_mode = args.video_dir is not None

    if not lavad_mode and not raw_mode:
        parser.error(
            "Provide either --root_path + --annotationfile_path (LAVAD mode) "
            "or --video_dir (raw video mode)"
        )

    # Load model
    if "qwen2.5-vl" in args.model.lower():
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model_class = Qwen2_5_VLForConditionalGeneration
    else:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        model_class = Qwen2VLForConditionalGeneration

    print(f"[M1] Loading VLM: {args.model}")
    model = model_class.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto"
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)

    prompt = load_prompt(args.prompt_file)

    if lavad_mode:
        process_with_video_records(
            root_path=args.root_path,
            annotationfile_path=args.annotationfile_path,
            output_dir=args.output_dir,
            model=model, processor=processor, prompt=prompt,
            imagefile_template=args.imagefile_template, fps=args.fps,
            keyframe_interval=args.keyframe_interval,
            max_frames=args.max_frames, device=args.device,
        )
    else:
        process_raw_videos(
            video_dir=args.video_dir,
            output_dir=args.output_dir,
            model=model, processor=processor, prompt=prompt,
            keyframe_interval=args.keyframe_interval,
            max_frames=args.max_frames, device=args.device,
        )

    print("[M1] Done.")


if __name__ == "__main__":
    main()
