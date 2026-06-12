#!/bin/bash
# =============================================================================
# SCANA Full Pipeline — UCF-Crime
# =============================================================================
# Runs all 6 steps: M1 → M2 → M3(caption) → M3(score) → M3(CLIP+fusion) → M4 → eval
#
# Prerequisites:
#   1. LAVAD Step 00 already run (frames extracted)
#   2. Conda env 'scana' activated
#   3. Models downloaded (Qwen2.5-VL-7B, LLaMA-3-70B, CLIP ViT-L/14)
#
# Usage:
#   bash scripts/run_scana_ucf.sh
# =============================================================================

set -euo pipefail

# ---- Paths (edit these) ----
DATASET_DIR="data/ucf_crime"
ROOT_PATH="${DATASET_DIR}/frames"
ANNOTATION_FILE="${DATASET_DIR}/annotations/test.txt"
TEMPORAL_ANNOTATION_FILE="${DATASET_DIR}/annotations/Temporal_Anomaly_Annotation.txt"

# ---- Models ----
VLM_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
LLM_MODEL="meta-llama/Meta-Llama-3-70B-Instruct"
# For fast debugging, use: LLM_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"

# ---- Pipeline params ----
FRAME_INTERVAL=16
ALPHA=0.6

# ---- Output dirs ----
SCENE_DESC_DIR="outputs/scene_descriptors/ucf_crime"
NORM_RULES_DIR="outputs/normality_rules/ucf_crime"
CAPTIONS_DIR="outputs/captions/ucf_crime"
LLM_SUMMARY_DIR="outputs/llm_summaries/ucf_crime"
LLM_SCORES_DIR="outputs/llm_scores/ucf_crime"
CLIP_SCORES_DIR="outputs/scores/ucf_crime"
REFINED_DIR="outputs/refined_segments/ucf_crime"

echo "=========================================="
echo "SCANA Pipeline — UCF-Crime"
echo "=========================================="

# --- Step 1: M1 — Scene Context Encoding ---
echo ""
echo "[Step 1/6] M1: Scene Context Encoding"
python -m scana.m1_scene_context \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --output_dir "$SCENE_DESC_DIR" \
    --model "$VLM_MODEL" \
    --keyframe_interval 30 \
    --max_frames 10

# --- Step 2: M2 — Normality Definition Generation ---
echo ""
echo "[Step 2/6] M2: Normality Definition Generation"
python -m scana.m2_normality_gen \
    --descriptors_dir "$SCENE_DESC_DIR" \
    --output_dir "$NORM_RULES_DIR" \
    --model "$LLM_MODEL"

# --- Step 3: M3 — Conditioned Captioning ---
echo ""
echo "[Step 3/6] M3: Conditioned Captioning (Qwen2.5-VL)"
python -m scana.m3_conditioned_captioner \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$VLM_MODEL" \
    --frame_interval "$FRAME_INTERVAL" \
    --output_dir "$CAPTIONS_DIR" \
    --normality_rules_dir "$NORM_RULES_DIR" \
    --resume

# --- Step 4: M3 — Normality-Aware LLM Scoring (two passes) ---
echo ""
echo "[Step 4/6] M3: LLM Scoring — summary pass"
python -m scana.m3_normality_scorer \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$LLM_MODEL" \
    --frame_interval "$FRAME_INTERVAL" \
    --captions_dir "$CAPTIONS_DIR" \
    --normality_rules_dir "$NORM_RULES_DIR" \
    --output_summary_dir "$LLM_SUMMARY_DIR" \
    --resume

echo ""
echo "[Step 4b/6] M3: LLM Scoring — scoring pass"
python -m scana.m3_normality_scorer \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$LLM_MODEL" \
    --frame_interval "$FRAME_INTERVAL" \
    --captions_dir "$CAPTIONS_DIR" \
    --normality_rules_dir "$NORM_RULES_DIR" \
    --output_summary_dir "$LLM_SUMMARY_DIR" \
    --output_scores_dir "$LLM_SCORES_DIR" \
    --score_summary \
    --resume

# --- Step 5: M3 — CLIP Scoring + Fusion ---
echo ""
echo "[Step 5/6] M3: CLIP ViT-L/14 Scoring + Fusion (α=$ALPHA)"
python -m scana.m3_clip_scorer \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --frame_interval "$FRAME_INTERVAL" \
    --normality_rules_dir "$NORM_RULES_DIR" \
    --llm_scores_dir "$LLM_SCORES_DIR" \
    --output_dir "$CLIP_SCORES_DIR" \
    --alpha "$ALPHA" \
    --resume

# --- Step 6: M4 — Temporal Boundary Refinement ---
echo ""
echo "[Step 6/6] M4: Temporal Boundary Refinement"
python -m scana.m4_temporal_refine \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --scores_dir "$CLIP_SCORES_DIR" \
    --captions_dir "$CAPTIONS_DIR" \
    --normality_rules_dir "$NORM_RULES_DIR" \
    --output_dir "$REFINED_DIR" \
    --model "$LLM_MODEL" \
    --score_threshold 0.5 \
    --delta 20 \
    --max_iterations 3

# --- Evaluation ---
echo ""
echo "=========================================="
echo "Evaluation"
echo "=========================================="
python -m scana.evaluate \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --temporal_annotation_file "$TEMPORAL_ANNOTATION_FILE" \
    --scores_dir "$CLIP_SCORES_DIR" \
    --refined_segments_dir "$REFINED_DIR" \
    --frame_interval "$FRAME_INTERVAL" \
    --normal_label 0 \
    --metrics auc laap

echo ""
echo "=========================================="
echo "SCANA Pipeline Complete — UCF-Crime"
echo "=========================================="
