"""
M2: Normality Definition Generator
===================================
Frozen LLM (LLaMA-3-70B via HuggingFace Transformers) generates scene-specific
normality rules from M1's scene descriptor. Runs once per video after M1.

Output: JSON containing normal_behaviors, anomaly_indicators, normality_reference,
        and the source scene_descriptor.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm

from scana.utils.json_validator import extract_json, validate_normality_rules


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

M2_PROMPT_DEFAULT = (
    "You are an expert behavioral analyst for video surveillance systems.\n\n"
    "Scene context:\n"
    "{scene_descriptor_json}\n\n"
    "Based ONLY on this specific scene type, generate the following.\n"
    "Respond ONLY as valid JSON. Be highly specific — generic answers like "
    '"unusual behavior" are not acceptable.\n\n'
    '{{\n'
    '  "normal_behaviors": [\n'
    '    "<8 specific behaviors expected in this exact scene, '
    'e.g. pedestrians walking at normal pace to/from vehicles>"\n'
    '  ],\n'
    '  "anomaly_indicators": [\n'
    '    "<8 behaviors that would be unusual or alarming specifically in this scene>"\n'
    '  ],\n'
    '  "normality_reference": "<single sentence: In a [scene], expected activity '
    'includes [specific behaviors]>"\n'
    '}}'
)


def load_prompt(prompt_path=None):
    """Load the M2 prompt template from disk or fall back to the default."""
    if prompt_path and os.path.isfile(prompt_path):
        with open(prompt_path, "r") as f:
            return f.read().strip()
    return M2_PROMPT_DEFAULT


# ---------------------------------------------------------------------------
# Core M2 runner
# ---------------------------------------------------------------------------

def run_m2(scene_descriptor, llm_model, tokenizer, prompt_template=None, device="cuda"):
    """
    Run Module 2 on a single scene descriptor to produce normality rules.

    Parameters
    ----------
    scene_descriptor : dict
        M1 output — environment, time_of_day, typical_activities, etc.
    llm_model : AutoModelForCausalLM
        Loaded and frozen LLaMA-3 model.
    tokenizer : AutoTokenizer
        Corresponding tokenizer.
    prompt_template : str or None
        Override for the prompt template.
    device : str
        CUDA device string.

    Returns
    -------
    dict
        Normality rules containing normal_behaviors, anomaly_indicators,
        normality_reference, and scene_descriptor.
    """
    if prompt_template is None:
        prompt_template = M2_PROMPT_DEFAULT

    prompt = prompt_template.format(
        scene_descriptor_json=json.dumps(scene_descriptor, indent=2)
    )

    # Build chat-style messages for instruct models
    messages = [
        {"role": "system", "content": "You are a helpful assistant that responds only in valid JSON."},
        {"role": "user", "content": prompt},
    ]

    if hasattr(tokenizer, "apply_chat_template"):
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted = prompt

    inputs = tokenizer(formatted, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = llm_model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.0,
            do_sample=False,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    text_out = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    normality_rules = json.loads(extract_json(text_out))

    # Validate output structure
    if not validate_normality_rules(normality_rules):
        raise ValueError(f"Generated normality rules failed validation: {normality_rules}")

    # Attach the scene descriptor for downstream modules (M3, M4)
    normality_rules["scene_descriptor"] = scene_descriptor

    return normality_rules


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_descriptors_directory(
    descriptors_dir, output_dir, llm_model, tokenizer,
    prompt_template=None, device="cuda",
):
    """Run M2 on all scene descriptors and save normality rules JSONs."""
    os.makedirs(output_dir, exist_ok=True)

    descriptor_files = sorted(Path(descriptors_dir).glob("*.json"))
    print(f"[M2] Found {len(descriptor_files)} scene descriptors")

    success_count = 0
    for dp in tqdm(descriptor_files, desc="M2 Normality Gen"):
        out_path = os.path.join(output_dir, dp.name)

        if os.path.exists(out_path):
            success_count += 1
            continue

        with open(dp, "r") as f:
            scene_descriptor = json.load(f)

        try:
            rules = run_m2(
                scene_descriptor, llm_model, tokenizer, prompt_template, device
            )
            with open(out_path, "w") as f:
                json.dump(rules, f, indent=2)
            success_count += 1
        except Exception as e:
            print(f"[M2] Error processing {dp.name}: {e}")
            continue

    print(f"[M2] Successfully processed {success_count}/{len(descriptor_files)} descriptors")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M2: Normality Definition Generator – produce scene-specific normality rules"
    )
    parser.add_argument("--descriptors_dir", type=str, required=True,
                        help="Directory of M1 scene descriptor JSONs")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save normality rule JSONs")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct",
                        help="HuggingFace LLM model ID")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="Path to custom prompt template file")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[M2] Loading LLM: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    prompt_template = load_prompt(args.prompt_file)

    process_descriptors_directory(
        descriptors_dir=args.descriptors_dir,
        output_dir=args.output_dir,
        llm_model=model,
        tokenizer=tokenizer,
        prompt_template=prompt_template,
        device=args.device,
    )
    print("[M2] Done.")


if __name__ == "__main__":
    main()
