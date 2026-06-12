"""
JSON Validator
==============
Utility to robustly extract and validate JSON from LLM outputs,
which often contain markdown code fences, explanatory text, or
malformed JSON around the actual payload.
"""

import json
import re


def extract_json(text: str) -> str:
    """
    Extract the first valid JSON object from a text string.

    Handles common LLM artifacts:
      - ```json ... ``` code fences
      - Leading/trailing explanation text
      - Nested braces

    Parameters
    ----------
    text : str
        Raw LLM output.

    Returns
    -------
    str
        The extracted JSON string (not yet parsed).
    """
    # First try: extract from markdown code fence
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Second try: find the outermost { ... }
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
                candidate = text[start : i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    # Keep looking
                    start = -1
                    continue

    # Fallback: return as-is
    return text.strip()


def parse_json_safe(text: str, default: dict | None = None) -> dict:
    """
    Safely extract and parse JSON from LLM output.

    Parameters
    ----------
    text : str
        Raw LLM output.
    default : dict | None
        Default value to return on failure.

    Returns
    -------
    dict
        Parsed JSON, or default if extraction/parsing fails.
    """
    if default is None:
        default = {}
    try:
        return json.loads(extract_json(text))
    except (json.JSONDecodeError, ValueError):
        return default


def validate_scene_descriptor(descriptor: dict) -> bool:
    """Validate that a scene descriptor has the required fields."""
    required_keys = {"environment", "time_of_day", "lighting", "density"}
    optional_list_keys = {"typical_activities", "notable_objects"}

    for key in required_keys:
        if key not in descriptor:
            return False
        if not isinstance(descriptor[key], str) or not descriptor[key].strip():
            return False

    for key in optional_list_keys:
        if key in descriptor and not isinstance(descriptor[key], list):
            return False

    return True


def validate_normality_rules(rules: dict) -> bool:
    """Validate that normality rules have the required fields."""
    required_keys = {"normal_behaviors", "anomaly_indicators", "normality_reference"}
    for key in required_keys:
        if key not in rules:
            return False

    if not isinstance(rules["normal_behaviors"], list) or len(rules["normal_behaviors"]) == 0:
        return False
    if not isinstance(rules["anomaly_indicators"], list) or len(rules["anomaly_indicators"]) == 0:
        return False
    if not isinstance(rules["normality_reference"], str) or not rules["normality_reference"].strip():
        return False

    return True
