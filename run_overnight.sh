#!/bin/bash
export PYTHONPATH=.
ENV_PYTHON="/home/svashistha/.conda/envs/scana/bin/python"

mkdir -p outputs/logs/

echo "Starting M3b Summary Pass..."
$ENV_PYTHON scana/m3_normality_scorer.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --pretrained_model_name meta-llama/Meta-Llama-3-70B-Instruct \
  --frame_interval 30 \
  --captions_dir outputs/captions/ucf_crime/ \
  --normality_rules_dir outputs/normality_rules/ucf_crime/ \
  --output_summary_dir outputs/llm_summaries/ucf_crime/ 2>&1 | tee outputs/logs/m3b_summary.log

echo "Starting M3b Scoring Pass..."
$ENV_PYTHON scana/m3_normality_scorer.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --pretrained_model_name meta-llama/Meta-Llama-3-70B-Instruct \
  --frame_interval 30 \
  --captions_dir outputs/captions/ucf_crime/ \
  --normality_rules_dir outputs/normality_rules/ucf_crime/ \
  --output_summary_dir outputs/llm_summaries/ucf_crime/ \
  --output_scores_dir outputs/llm_scores/ucf_crime/ \
  --score_summary 2>&1 | tee outputs/logs/m3b_score.log

echo "Starting M3c CLIP Scorer (Fusion alpha=0.6)..."
$ENV_PYTHON scana/m3_clip_scorer.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --frame_interval 30 \
  --normality_rules_dir outputs/normality_rules/ucf_crime/ \
  --llm_scores_dir outputs/llm_scores/ucf_crime/ \
  --output_dir outputs/scores/ucf_crime/ \
  --alpha 0.6 2>&1 | tee outputs/logs/m3c_fusion.log

echo "Starting M3c CLIP Scorer (LLM-only alpha=1.0)..."
$ENV_PYTHON scana/m3_clip_scorer.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --frame_interval 30 \
  --normality_rules_dir outputs/normality_rules/ucf_crime/ \
  --llm_scores_dir outputs/llm_scores/ucf_crime/ \
  --output_dir outputs/scores/ucf_crime_llm_only/ \
  --alpha 1.0 2>&1 | tee outputs/logs/m3c_llm_only.log

echo "Evaluating SCANA Full (alpha=0.6)..."
echo "=== SCANA FULL (alpha=0.6) ===" > outputs/logs/eval_final.log
$ENV_PYTHON scana/evaluate.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --temporal_annotation_file data/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
  --scores_dir outputs/scores/ucf_crime/ \
  --metrics auc laap \
  --frame_interval 30 >> outputs/logs/eval_final.log 2>&1

echo "Evaluating LLM ONLY (alpha=1.0)..."
echo "=== LLM ONLY (alpha=1.0) ===" >> outputs/logs/eval_final.log
$ENV_PYTHON scana/evaluate.py \
  --root_path data/ucf_crime/frames/ \
  --annotationfile_path data/ucf_crime/ucfcrime_subset_20.csv \
  --temporal_annotation_file data/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
  --scores_dir outputs/scores/ucf_crime_llm_only/ \
  --metrics auc laap \
  --frame_interval 30 >> outputs/logs/eval_final.log 2>&1

echo "All complete! Evaluation results are in outputs/logs/eval_final.log"
