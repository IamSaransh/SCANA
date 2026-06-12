"""
M3 — Conditioned Captioner
===========================
Drop-in replacement for LAVAD's ``image_captioner.py`` (Step 01).

LAVAD original: BLIP-2 generic captions with no scene context.
SCANA change:   Qwen2.5-VL-7B captions conditioned on M2 normality rules so the VLM
                explicitly flags deviations from scene-specific expected behaviour.

Mirrors LAVAD's interface:
  - Iterates over videos via ``VideoRecord`` + annotation file
  - Reads pre-extracted frames as ``{:06d}.jpg``
  - Outputs one JSON per video: ``{frame_idx_str: caption_str}``
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lavad" / "lavad"))

from src.data.video_record import VideoRecord
from src.utils.path_utils import find_unprocessed_videos


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

CONDITIONED_CAPTION_PROMPT = (
    "This is a {environment} at {time_of_day}.\n"
    "Normal behaviors here include: {normal_behaviors_str}.\n\n"
    "Describe what is happening in this frame in 2-3 sentences.\n"
    "If any of the following unusual behaviors are visible: {anomaly_indicators_str},\n"
    "explicitly name them. Only describe what is clearly visible. Do not fabricate."
)

GENERIC_CAPTION_PROMPT = (
    "Describe what is happening in this frame in 2-3 sentences. "
    "Note any unusual or anomalous behaviour."
)


def build_caption_prompt(normality_rules):
    """Build the conditioned caption prompt from M2 normality rules."""
    scene = normality_rules.get("scene_descriptor", {})
    return CONDITIONED_CAPTION_PROMPT.format(
        environment=scene.get("environment", "unknown location"),
        time_of_day=scene.get("time_of_day", "unknown"),
        normal_behaviors_str=", ".join(
            normality_rules.get("normal_behaviors", ["typical activity"])[:4]
        ),
        anomaly_indicators_str=", ".join(
            normality_rules.get("anomaly_indicators", ["unusual activity"])[:4]
        ),
    )


# ---------------------------------------------------------------------------
# Captioner class – mirrors LAVAD's ImageCaptioner interface
# ---------------------------------------------------------------------------

class ConditionedCaptioner:
    """
    Qwen2.5-VL captioner that injects M2 normality rules into every prompt.
    """

    def __init__(
        self,
        batch_size,
        frame_interval,
        imagefile_template,
        pretrained_model_name,
        output_dir,
        normality_rules_dir,
    ):
        self.batch_size = batch_size
        self.frame_interval = frame_interval
        self.imagefile_template = imagefile_template
        self.normality_rules_dir = Path(normality_rules_dir) if normality_rules_dir else None
        self.output_dir = Path(output_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Lazy-load model in _load_model() so CLI can parse args first
        self.pretrained_model_name = pretrained_model_name
        self.model = None
        self.processor = None

    def _load_model(self):
        if "qwen2.5-vl" in self.pretrained_model_name.lower():
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            model_class = Qwen2_5_VLForConditionalGeneration
        else:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
            model_class = Qwen2VLForConditionalGeneration

        print(f"[M3-Caption] Loading VLM: {self.pretrained_model_name}")
        self.model = model_class.from_pretrained(
            self.pretrained_model_name, torch_dtype="auto", device_map="auto"
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.pretrained_model_name)

    # ------------------------------------------------------------------

    def _load_normality_rules(self, video_name):
        """Load M2 rules for a video; return None if unavailable."""
        if self.normality_rules_dir is None:
            return None
        rules_path = self.normality_rules_dir / f"{video_name}.json"
        if rules_path.exists():
            with open(rules_path) as f:
                return json.load(f)
        return None

    def _caption_frame(self, pil_image, prompt):
        """Generate a caption for a single frame."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_input], images=[pil_image],
            return_tensors="pt", padding=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=200,
                temperature=0.0, do_sample=False,
            )
        gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    # ------------------------------------------------------------------

    def process_video(self, video):
        """Caption all sampled frames for one video (LAVAD-compatible flow)."""
        video_name = Path(video.path).name
        rules = self._load_normality_rules(video_name)
        prompt = build_caption_prompt(rules) if rules else GENERIC_CAPTION_PROMPT

        video_captions = {}

        for batch_start in tqdm(
            range(0, video.num_frames, self.batch_size * self.frame_interval),
            desc=f"Captioning {video_name}", unit="batch", leave=False,
        ):
            batch_end = min(
                batch_start + self.batch_size * self.frame_interval,
                video.num_frames,
            )
            batch_frame_idxs = range(batch_start, batch_end, self.frame_interval)

            for frame_idx in batch_frame_idxs:
                frame_path = Path(video.path) / self.imagefile_template.format(frame_idx)
                if not frame_path.exists():
                    continue
                try:
                    pil_img = Image.open(frame_path).convert("RGB")
                    caption = self._caption_frame(pil_img, prompt)
                    video_captions[str(frame_idx)] = caption
                except Exception as e:
                    print(f"  [M3-Caption] frame {frame_idx}: {e}")

        # Save — same JSON format as LAVAD
        output_path = self.output_dir / f"{video_name}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(video_captions, f, indent=4)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(
    root_path, annotationfile_path, batch_size, frame_interval,
    imagefile_template, pretrained_model_name, output_dir,
    normality_rules_dir, resume, pathname,
):
    captioner = ConditionedCaptioner(
        batch_size, frame_interval, imagefile_template,
        pretrained_model_name, output_dir, normality_rules_dir,
    )
    captioner._load_model()

    video_list = [
        VideoRecord(x.strip().split(), root_path)
        for x in open(annotationfile_path)
    ]
    if resume:
        video_list = find_unprocessed_videos(video_list, captioner.output_dir, pathname)

    print(f"[M3-Caption] {len(video_list)} videos to process")
    for video in tqdm(video_list, desc="M3 Conditioned Captioning"):
        captioner.process_video(video)

    print("[M3-Caption] Done.")


# ---------------------------------------------------------------------------
# CLI  (mirrors LAVAD's image_captioner.py CLI)
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M3 Conditioned Captioner – Qwen2.5-VL with normality rules"
    )
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--annotationfile_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--frame_interval", type=int, default=16)
    parser.add_argument("--imagefile_template", type=str, default="{:06d}.jpg")
    parser.add_argument("--pretrained_model_name", type=str,
                        default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--normality_rules_dir", type=str, default=None,
                        help="Dir of M2 normality-rule JSONs (omit for generic captioning)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pathname", type=str, default="*.json")
    args = parser.parse_args()

    run(
        args.root_path, args.annotationfile_path, args.batch_size,
        args.frame_interval, args.imagefile_template,
        args.pretrained_model_name, args.output_dir,
        args.normality_rules_dir, args.resume, args.pathname,
    )


if __name__ == "__main__":
    main()
