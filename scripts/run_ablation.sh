#!/bin/bash
# =============================================================================
# SCANA Ablation Studies — UCF-Crime
# =============================================================================
# Usage:
#   bash scripts/run_ablation.sh --ablation A1   # remove M1
#   bash scripts/run_ablation.sh --ablation A2   # remove M2
#   bash scripts/run_ablation.sh --ablation A3   # remove M4
#   bash scripts/run_ablation.sh --ablation A4   # alpha=0 (CLIP only)
#   bash scripts/run_ablation.sh --ablation A5   # alpha=1 (LLM only)
# =============================================================================

set -euo pipefail

ABLATION="${1:---ablation}"
ABLATION_ID="${2:-A1}"

if [ "$ABLATION" = "--ablation" ]; then
    ABLATION_ID="$2"
fi

DATASET_DIR="data/ucf_crime"
ROOT_PATH="${DATASET_DIR}/frames"
ANNOTATION_FILE="${DATASET_DIR}/annotations/test.txt"
TEMPORAL_ANNOTATION_FILE="${DATASET_DIR}/annotations/Temporal_Anomaly_Annotation.txt"

VLM_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
LLM_MODEL="meta-llama/Meta-Llama-3-70B-Instruct"
FRAME_INTERVAL=16

# Ablation-specific output directory
ABL_DIR="outputs/ablation/${ABLATION_ID}"
SCENE_DESC_DIR="${ABL_DIR}/scene_descriptors"
NORM_RULES_DIR="${ABL_DIR}/normality_rules"
CAPTIONS_DIR="${ABL_DIR}/captions"
LLM_SUMMARY_DIR="${ABL_DIR}/llm_summaries"
LLM_SCORES_DIR="${ABL_DIR}/llm_scores"
CLIP_SCORES_DIR="${ABL_DIR}/scores"
REFINED_DIR="${ABL_DIR}/refined_segments"

echo "=========================================="
echo "SCANA Ablation ${ABLATION_ID} — UCF-Crime"
echo "=========================================="

case "$ABLATION_ID" in
    A1)
        # Remove M1 — use a static generic scene description for all videos
        echo "[A1] Skipping M1 — using static scene descriptor"
        mkdir -p "$SCENE_DESC_DIR"
        # Create a generic descriptor for each video
        for f in outputs/scene_descriptors/ucf_crime/*.json; do
            name=$(basename "$f")
            echo '{"environment":"unknown","time_of_day":"unknown","lighting":"unknown","density":"unknown","typical_activities":["general activity"],"notable_objects":["none"]}' > "${SCENE_DESC_DIR}/${name}"
        done
        # Run M2 with static descriptors
        python -m scana.m2_normality_gen --descriptors_dir "$SCENE_DESC_DIR" --output_dir "$NORM_RULES_DIR" --model "$LLM_MODEL"
        # Then full M3+M4 pipeline
        python -m scana.m3_conditioned_captioner --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$VLM_MODEL" --frame_interval "$FRAME_INTERVAL" --output_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" --resume
        python -m scana.m3_normality_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" --captions_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" --output_summary_dir "$LLM_SUMMARY_DIR" --resume
        python -m scana.m3_normality_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" --captions_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" --output_summary_dir "$LLM_SUMMARY_DIR" --output_scores_dir "$LLM_SCORES_DIR" --score_summary --resume
        python -m scana.m3_clip_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --frame_interval "$FRAME_INTERVAL" --normality_rules_dir "$NORM_RULES_DIR" --llm_scores_dir "$LLM_SCORES_DIR" --output_dir "$CLIP_SCORES_DIR" --alpha 0.6 --resume
        python -m scana.m4_temporal_refine --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --scores_dir "$CLIP_SCORES_DIR" --captions_dir "$CAPTIONS_DIR" --normality_rules_dir "$NORM_RULES_DIR" --output_dir "$REFINED_DIR" --model "$LLM_MODEL"
        ;;

    A2)
        # Remove M2 — use generic "normal/anomalous" text in CLIP (no normality rules)
        echo "[A2] Skipping M1+M2 — using generic prompts"
        # Use SCANA captions (conditioned) but with no normality rules
        python -m scana.m3_conditioned_captioner --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$VLM_MODEL" --frame_interval "$FRAME_INTERVAL" --output_dir "$CAPTIONS_DIR" --resume
        python -m scana.m3_normality_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" --captions_dir "$CAPTIONS_DIR" --output_summary_dir "$LLM_SUMMARY_DIR" --resume
        python -m scana.m3_normality_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --pretrained_model_name "$LLM_MODEL" --frame_interval "$FRAME_INTERVAL" --captions_dir "$CAPTIONS_DIR" --output_summary_dir "$LLM_SUMMARY_DIR" --output_scores_dir "$LLM_SCORES_DIR" --score_summary --resume
        # CLIP with default "a normal scene" / "an anomalous event"
        mkdir -p "$(dirname "$NORM_RULES_DIR")"
        python -m scana.m3_clip_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --frame_interval "$FRAME_INTERVAL" --normality_rules_dir "outputs/normality_rules/ucf_crime" --llm_scores_dir "$LLM_SCORES_DIR" --output_dir "$CLIP_SCORES_DIR" --alpha 0.6 --resume
        ;;

    A3)
        # Remove M4 — use coarse M3 boundaries (no temporal refinement)
        echo "[A3] Skipping M4 — using coarse M3 score boundaries"
        # Reuse main pipeline scores
        CLIP_SCORES_DIR="outputs/scores/ucf_crime"
        REFINED_DIR=""  # no refinement
        ;;

    A4)
        # alpha=0 — CLIP only, no LLM scoring
        echo "[A4] CLIP-only scoring (α=0)"
        NORM_RULES_DIR="outputs/normality_rules/ucf_crime"
        python -m scana.m3_clip_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --frame_interval "$FRAME_INTERVAL" --normality_rules_dir "$NORM_RULES_DIR" --output_dir "$CLIP_SCORES_DIR" --alpha 0.0 --resume
        ;;

    A5)
        # alpha=1 — LLM only, no CLIP
        echo "[A5] LLM-only scoring (α=1)"
        NORM_RULES_DIR="outputs/normality_rules/ucf_crime"
        LLM_SCORES_DIR="outputs/llm_scores/ucf_crime"
        python -m scana.m3_clip_scorer --root_path "$ROOT_PATH" --annotationfile_path "$ANNOTATION_FILE" --frame_interval "$FRAME_INTERVAL" --normality_rules_dir "$NORM_RULES_DIR" --llm_scores_dir "$LLM_SCORES_DIR" --output_dir "$CLIP_SCORES_DIR" --alpha 1.0 --resume
        ;;

    *)
        echo "Unknown ablation: $ABLATION_ID"
        echo "Supported: A1, A2, A3, A4, A5"
        exit 1
        ;;
esac

# --- Evaluation ---
echo ""
echo "Evaluation for ablation ${ABLATION_ID}"
REFINED_ARG=""
if [ -n "${REFINED_DIR:-}" ]; then
    REFINED_ARG="--refined_segments_dir $REFINED_DIR"
fi

python -m scana.evaluate \
    --root_path "$ROOT_PATH" \
    --annotationfile_path "$ANNOTATION_FILE" \
    --temporal_annotation_file "$TEMPORAL_ANNOTATION_FILE" \
    --scores_dir "$CLIP_SCORES_DIR" \
    $REFINED_ARG \
    --frame_interval "$FRAME_INTERVAL" \
    --normal_label 0 \
    --metrics auc laap

echo "Ablation ${ABLATION_ID} complete."
