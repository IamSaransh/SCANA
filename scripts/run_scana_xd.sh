#!/bin/bash
# =============================================================================
# SCANA Full Pipeline — XD-Violence
# =============================================================================

set -euo pipefail

DATASET_DIR="data/xd_violence"
ROOT_PATH="${DATASET_DIR}/frames"
ANNOTATION_FILE="${DATASET_DIR}/annotations/test.txt"
TEMPORAL_ANNOTATION_FILE="${DATASET_DIR}/annotations/temporal_annotations.txt"

VLM_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
LLM_MODEL="meta-llama/Meta-Llama-3-70B-Instruct"
FRAME_INTERVAL=16
ALPHA=0.6

SCENE_DESC_DIR="outputs/scene_descriptors/xd_violence"
NORM_RULES_DIR="outputs/normality_rules/xd_violence"
CAPTIONS_DIR="outputs/captions/xd_violence"
LLM_SUMMARY_DIR="outputs/llm_summaries/xd_violence"
LLM_SCORES_DIR="outputs/llm_scores/xd_violence"
CLIP_SCORES_DIR="outputs/scores/xd_violence"
REFINED_DIR="outputs/refined_segments/xd_violence"

echo "SCANA Pipeline — XD-Violence"

echo "[1/6] M1: Scene Context Encoding"
python -m scana.m1_scene_context \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --output_dir "$SCENE_DESC_DIR" --model "$VLM_MODEL" --keyframe_interval 30

echo "[2/6] M2: Normality Definition Generation"
python -m scana.m2_normality_gen \
    --descriptors_dir "$SCENE_DESC_DIR" --output_dir "$NORM_RULES_DIR" --model "$LLM_MODEL"

echo "[3/6] M3: Conditioned Captioning"
python -m scana.m3_conditioned_captioner \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$VLM_MODEL" --frame_interval "$FRAME_INTERVAL" \
    --output_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" --resume

echo "[4/6] M3: LLM Scoring"
python -m scana.m3_normality_scorer \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" \
    --captions_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" \
    --output_summary_dir "$LLM_SUMMARY_DIR" --resume

python -m scana.m3_normality_scorer \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" \
    --captions_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" \
    --output_summary_dir "$LLM_SUMMARY_DIR" --output_scores_dir "$LLM_SCORES_DIR" \
    --score_summary --resume

echo "[5/6] M3: CLIP Scoring + Fusion"
python -m scana.m3_clip_scorer \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --frame_interval "$FRAME_INTERVAL" --normality_rules_dir "$NORM_RULES_DIR" \
    --llm_scores_dir "$LLM_SCORES_DIR" --output_dir "$CLIP_SCORES_DIR" --alpha "$ALPHA" --resume

echo "[6/6] M4: Temporal Boundary Refinement"
python -m scana.m4_temporal_refine \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --scores_dir "$CLIP_SCORES_DIR" --captions_dir "$CAPTIONS_DIR" \
    --normality_rules_dir "$NORM_RULES_DIR" --output_dir "$REFINED_DIR" \
    --model "$LLM_MODEL"

echo "Evaluation"
python -m scana.evaluate \
    --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" \
    --temporal_annotation_file "$TEMPORAL_ANNOTATION_FILE" \
    --scores_dir "$CLIP_SCORES_DIR" --refined_segments_dir "$REFINED_DIR" \
    --frame_interval "$FRAME_INTERVAL" --normal_label 0 --metrics ap

echo "SCANA Pipeline Complete — XD-Violence"
