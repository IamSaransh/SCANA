"""
M3 — Normality-Aware LLM Scorer
=================================
Drop-in replacement for LAVAD's ``llm_anomaly_scorer.py`` (Step 04).

LAVAD original:  Generic prompt — "rate how suspicious this scene is".
SCANA change:    Prompt injects normality_reference + environment from M2.
                 Uses HuggingFace Transformers (LLaMA-3) instead of Meta Llama API.

Mirrors LAVAD's two-pass flow:
  Pass 1 — generate temporal summaries from per-frame captions.
  Pass 2 — score each temporal summary on a 0–1 anomaly scale.

Output format — same as LAVAD:
  Summaries: ``{frame_idx_str: summary_str}``
  Scores:    ``{frame_idx_str: float_score}``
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
from src.utils.path_utils import find_unprocessed_videos


# ---------------------------------------------------------------------------
# Prompt templates (normality-conditioned)
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = (
    "This is surveillance footage from a {environment}.\n"
    "Expected normal behavior: {normality_reference}\n\n"
    "Please summarize what happened in a few sentences based on the "
    "following temporal description of the scene. Explicitly note any "
    "activity that deviates from expected normal behaviour. Do not "
    "include unnecessary details.\n\n"
    "{captions}"
)

SCORING_PROMPT = (
    "You are reviewing surveillance footage of a {environment}.\n"
    "Expected normal behavior: {normality_reference}\n\n"
    "Scene summary:\n{summary}\n\n"
    "Rate the anomaly level of this scene from 0 to 1, with 0 representing "
    "completely normal activity for this specific scene and 1 representing "
    "clearly anomalous behaviour.\n\n"
    "Respond with ONLY a number in brackets, e.g. [0.3]. "
    "Choose from [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]."
)

# Fallbacks when no normality rules are available (LAVAD-compatible)
SUMMARY_PROMPT_GENERIC = (
    "Please summarize what happened in a few sentences, based on the "
    "following temporal description of a scene. Do not include any "
    "unnecessary details or descriptions.\n\n{captions}"
)

SCORING_PROMPT_GENERIC = (
    "If you were a law enforcement agency, how would you rate the scene "
    "described on a scale from 0 to 1, with 0 representing a standard "
    "scene and 1 denoting a scene with suspicious activities?\n\n"
    "{summary}\n\n"
    "Please provide the response in the form of a Python list and respond "
    "with only one number in the provided list below "
    "[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] without any "
    "textual explanation. It should begin with '[' and end with ']'."
)


# ---------------------------------------------------------------------------
# Scorer class
# ---------------------------------------------------------------------------

class NormalityAwareScorer:
    """LLaMA-3 based anomaly scorer conditioned on M2 normality rules."""

    def __init__(
        self,
        pretrained_model_name,
        frame_interval,
        captions_dir,
        normality_rules_dir,
        output_summary_dir,
        output_scores_dir,
    ):
        self.frame_interval = frame_interval
        self.captions_dir = Path(captions_dir)
        self.normality_rules_dir = (
            Path(normality_rules_dir) if normality_rules_dir else None
        )
        self.output_summary_dir = Path(output_summary_dir)
        self.output_scores_dir = Path(output_scores_dir)
        self.pretrained_model_name = pretrained_model_name

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None

    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[M3-Score] Loading LLM: {self.pretrained_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model_name)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.pretrained_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

        # Set pad token if missing (common for LLaMA)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    # ------------------------------------------------------------------

    def _load_normality_rules(self, video_name):
        if self.normality_rules_dir is None:
            return None
        p = self.normality_rules_dir / f"{video_name}.json"
        if p.exists():
            with open(p) as f:
                return json.load(f)
        return None

    def _generate(self, prompt, max_new_tokens=256):
        """Run a single LLM generation."""
        messages = [
            {"role": "system", "content": "You are a precise surveillance analyst."},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=4096
        ).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.0, do_sample=False,
            )
        gen = ids[:, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen[0], skip_special_tokens=True).strip()

    @staticmethod
    def _parse_score(response):
        """Extract a float score from an LLM response.  Expects [0.X] format."""
        match = re.search(r"\[(\d+(?:\.\d+)?)\]", response)
        return float(match.group(1)) if match else -1.0

    @staticmethod
    def _interpolate_scores(scores_dict):
        """Fill -1 holes by linear interpolation (same as LAVAD)."""
        keys = sorted(scores_dict.keys(), key=int)
        valid = [(int(k), v) for k, v in scores_dict.items() if v != -1]
        if not valid:
            return {k: 0.0 for k in keys}
        xs, ys = zip(*valid)
        interp = np.interp([int(k) for k in keys], xs, ys)
        return dict(zip(keys, interp.tolist()))

    # ------------------------------------------------------------------

    def process_video(self, video, pass_mode):
        """
        pass_mode = 'summary'  → generate temporal summaries from captions
        pass_mode = 'score'    → score previously generated summaries
        """
        video_name = Path(video.path).name
        rules = self._load_normality_rules(video_name)
        env = rules["scene_descriptor"]["environment"] if rules else "unknown location"
        nref = rules.get("normality_reference", "normal activity") if rules else "normal activity"

        if pass_mode == "summary":
            self._generate_summaries(video, video_name, env, nref, rules)
        else:
            self._score_summaries(video, video_name, env, nref, rules)

    def _generate_summaries(self, video, video_name, env, nref, rules):
        caption_path = self.captions_dir / f"{video_name}.json"
        if not caption_path.exists():
            print(f"  [M3-Score] No captions for {video_name}")
            return
        with open(caption_path) as f:
            captions = json.load(f)

        out_path = self.output_summary_dir / f"{video_name}.json"
        if out_path.exists():
            return

        summaries = {}
        sorted_keys = sorted(captions.keys(), key=int)

        for frame_key in tqdm(sorted_keys, desc=f"Summarising {video_name}", leave=False):
            caption_text = captions[frame_key]
            if rules:
                prompt = SUMMARY_PROMPT.format(
                    environment=env, normality_reference=nref,
                    captions=caption_text,
                )
            else:
                prompt = SUMMARY_PROMPT_GENERIC.format(captions=caption_text)

            summary = self._generate(prompt, max_new_tokens=200)
            summaries[frame_key] = summary

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summaries, f, indent=4)

    def _score_summaries(self, video, video_name, env, nref, rules):
        summary_path = self.output_summary_dir / f"{video_name}.json"
        if not summary_path.exists():
            print(f"  [M3-Score] No summaries for {video_name}")
            return
        with open(summary_path) as f:
            summaries = json.load(f)

        out_path = self.output_scores_dir / f"{video_name}.json"
        if out_path.exists():
            return

        scores = {}
        for frame_key in tqdm(
            sorted(summaries.keys(), key=int),
            desc=f"Scoring {video_name}", leave=False,
        ):
            if rules:
                prompt = SCORING_PROMPT.format(
                    environment=env, normality_reference=nref,
                    summary=summaries[frame_key],
                )
            else:
                prompt = SCORING_PROMPT_GENERIC.format(summary=summaries[frame_key])

            response = self._generate(prompt, max_new_tokens=30)
            scores[frame_key] = self._parse_score(response)

        scores = self._interpolate_scores(scores)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(scores, f, indent=4)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(
    root_path, annotationfile_path, pretrained_model_name,
    frame_interval, captions_dir, normality_rules_dir,
    output_summary_dir, output_scores_dir,
    resume, pathname, score_summary,
):
    scorer = NormalityAwareScorer(
        pretrained_model_name, frame_interval, captions_dir,
        normality_rules_dir, output_summary_dir, output_scores_dir,
    )
    scorer.load_model()

    video_list = [
        VideoRecord(x.strip().split(), root_path) for x in open(annotationfile_path)
    ]
    if resume:
        out_dir = output_scores_dir if score_summary else output_summary_dir
        video_list = find_unprocessed_videos(video_list, out_dir, pathname)

    pass_mode = "score" if score_summary else "summary"
    print(f"[M3-Score] {pass_mode} pass — {len(video_list)} videos")

    for video in tqdm(video_list, desc=f"M3 LLM {pass_mode}"):
        scorer.process_video(video, pass_mode)

    print(f"[M3-Score] {pass_mode} pass done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M3 Normality-Aware LLM Scorer (replaces LAVAD Step 04)"
    )
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--annotationfile_path", type=str, required=True)
    parser.add_argument("--pretrained_model_name", type=str,
                        default="meta-llama/Meta-Llama-3-70B-Instruct")
    parser.add_argument("--frame_interval", type=int, default=16)
    parser.add_argument("--captions_dir", type=str, required=True)
    parser.add_argument("--normality_rules_dir", type=str, default=None)
    parser.add_argument("--output_summary_dir", type=str, required=True)
    parser.add_argument("--output_scores_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pathname", type=str, default="*.json")
    parser.add_argument("--score_summary", action="store_true",
                        help="If set, score existing summaries. Otherwise, generate summaries.")
    args = parser.parse_args()

    if args.score_summary and not args.output_scores_dir:
        parser.error("--output_scores_dir is required when --score_summary is set")

    run(
        args.root_path, args.annotationfile_path,
        args.pretrained_model_name, args.frame_interval,
        args.captions_dir, args.normality_rules_dir,
        args.output_summary_dir, args.output_scores_dir or "",
        args.resume, args.pathname, args.score_summary,
    )


if __name__ == "__main__":
    main()
