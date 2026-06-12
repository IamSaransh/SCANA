# SCANA: Scene-Context-Aware Normality Adaptation for Temporally-Grounded Video Anomaly Detection

> **Training-free** · All models frozen · No domain-specific data required  
> Built on top of [LAVAD](https://github.com/lucazanella/lavad) (CVPR 2024) with four novel modules  
> Hardware tested on: 1× NVIDIA H200 (141GB)

---

## Motivation

Existing training-free VAD methods (LAVAD, QVAD, Flashback) use **static, scene-agnostic prompts** — they ask "is this anomalous?" without first understanding what *normal* means in the specific environment. A person running is anomalous in a hospital corridor but normal on a school playground. They also produce coarse temporal segments that cannot be evaluated with latency-aware metrics.

SCANA addresses two gaps:

| Gap | Problem | Our Solution |
|-----|---------|-------------|
| **Gap 1 — Context-Adaptive Normality** | Static "a normal scene" text in CLIP; generic captioning prompts | Modules M1+M2 dynamically generate scene-specific normality rules from the video itself, then M3 conditions all captioning and scoring on those rules |
| **Gap 2 — Temporal Boundary Precision** | Coarse anomaly windows; no method reports LaAP | Module M4 applies LLM chain-of-thought reasoning to precisely locate onset/offset frames, enabling LaAP evaluation |

---

## Architecture

```
Input video (test-time only)
        │
        ▼
┌───────────────────────────────────┐
│ M1: Scene Context Encoder         │  ← Gap 1
│     Frozen VLM (Qwen2.5-VL-7B)   │
│     K sparse keyframes → JSON     │
└───────────────┬───────────────────┘
                │ scene descriptor
                ▼
┌───────────────────────────────────┐
│ M2: Normality Definition Gen.     │  ← Gap 1
│     Frozen LLM (LLaMA-3-70B)     │
│     JSON → normality rules +      │
│     anomaly indicators            │
└───────────────┬───────────────────┘
                │ normality rules
                ▼
┌───────────────────────────────────┐
│ M3: Context-Conditioned Scoring   │
│  a) Qwen2.5-VL conditioned caps  │
│  b) LLaMA-3 normality-aware      │
│     temporal scoring              │
│  c) CLIP ViT-L/14 directional    │
│     scoring + α-fusion            │
│     → fused anomaly score curve   │
└───────────────┬───────────────────┘
                │ flagged windows
                ▼
┌───────────────────────────────────┐
│ M4: Temporal Boundary Refinement  │  ← Gap 2
│     Frozen LLM CoT reasoning      │
│     Binary-search iteration       │
│     → precise onset/offset        │
│     → LaAP-evaluable segments     │
└───────────────────────────────────┘
```

---

## Repository Structure

```
Anamoly_detection/
├── README.md                        ← this file
├── environment.yml                  ← conda environment
│
├── lavad/lavad/                     ← cloned LAVAD repo (unmodified)
│   ├── src/models/
│   │   ├── image_captioner.py       ← BLIP-2 captioner (LAVAD baseline)
│   │   ├── llm_anomaly_scorer.py    ← LLaMA-2 scorer (LAVAD baseline)
│   │   ├── create_index.py          ← ImageBind FAISS index
│   │   ├── image_text_caption_cleaner.py
│   │   ├── create_summary_index.py
│   │   └── video_text_score_refiner.py
│   ├── src/eval.py
│   ├── src/data/video_record.py     ← VideoRecord class (we reuse this)
│   └── scripts/                     ← LAVAD shell scripts
│
├── scana/                           ← our modules (all new code lives here)
│   ├── __init__.py
│   ├── m1_scene_context.py          ← M1: VLM scene encoder
│   ├── m2_normality_gen.py          ← M2: LLM normality generator
│   ├── m3_conditioned_captioner.py  ← M3a: conditioned captioning
│   ├── m3_normality_scorer.py       ← M3b: normality-aware LLM scoring
│   ├── m3_clip_scorer.py            ← M3c: CLIP scoring + fusion
│   ├── m4_temporal_refine.py        ← M4: CoT boundary refinement
│   ├── evaluate.py                  ← evaluation (AUC + AP + LaAP)
│   ├── metrics/
│   │   ├── auc.py                   ← standard AUC-ROC
│   │   ├── ap.py                    ← standard AP
│   │   └── laap.py                  ← LaAP (arXiv 2505.19022)
│   ├── prompts/
│   │   ├── scene_context.txt        ← M1 prompt template
│   │   ├── normality_gen.txt        ← M2 prompt template
│   │   ├── conditioned_caption.txt  ← M3a captioning prompt
│   │   ├── temporal_window.txt      ← M3b scoring prompt
│   │   └── temporal_refine.txt      ← M4 CoT onset/offset prompt
│   └── utils/
│       ├── json_validator.py        ← robust LLM JSON extraction
│       └── binary_search.py         ← temporal search utilities
│
├── configs/
│   ├── ucf_crime.yaml
│   ├── xd_violence.yaml
│   ├── ubnormal.yaml
│   └── msad.yaml
│
├── scripts/
│   ├── run_scana_ucf.sh             ← full pipeline on UCF-Crime
│   ├── run_scana_xd.sh              ← full pipeline on XD-Violence
│   └── run_ablation.sh              ← ablation studies
│
├── data/                            ← symlinks to datasets
│   ├── ucf_crime/ → ...
│   ├── xd_violence/ → ...
│   ├── ubnormal/ → ...
│   └── msad/ → ...
│
└── outputs/
    ├── scene_descriptors/           ← M1 outputs (JSON per video)
    ├── normality_rules/             ← M2 outputs (JSON per video)
    ├── captions/                    ← M3a conditioned captions
    ├── llm_summaries/               ← M3b temporal summaries
    ├── llm_scores/                  ← M3b LLM score JSONs
    ├── scores/                      ← M3c fused .npy score arrays
    ├── refined_segments/            ← M4 onset/offset predictions
    └── results/                     ← final metric tables
```

---

## How SCANA Extends LAVAD

SCANA **wraps** LAVAD rather than modifying it. The original LAVAD codebase is cloned into `lavad/lavad/` and left untouched. SCANA imports only LAVAD's data utilities (`VideoRecord`, `find_unprocessed_videos`) and replaces the pipeline steps:

| LAVAD Step | LAVAD Module | SCANA Replacement | Key Change |
|---|---|---|---|
| — | — | `m1_scene_context.py` | **NEW** — scene understanding before captioning |
| — | — | `m2_normality_gen.py` | **NEW** — scene-specific normality rules |
| 01 caption | `image_captioner.py` (BLIP-2) | `m3_conditioned_captioner.py` (Qwen2.5-VL) | Context-conditioned prompts |
| 04 query LLM | `llm_anomaly_scorer.py` (LLaMA-2, Meta API) | `m3_normality_scorer.py` (LLaMA-3, HuggingFace) | Normality-aware scoring prompts |
| 02+03+05+06 | ImageBind + FAISS pipeline | `m3_clip_scorer.py` (CLIP ViT-L/14) | Direct directional similarity, no retrieval |
| — | — | `m4_temporal_refine.py` | **NEW** — CoT boundary refinement for LaAP |
| 07 eval | `eval.py` (AUC + PR-AUC) | `evaluate.py` (AUC + AP + **LaAP**) | Added latency-aware metric |

---

## Module Details

### M1: Scene Context Encoder (`scana/m1_scene_context.py`)

**Model**: Qwen2.5-VL-7B-Instruct (frozen)

Extracts K sparse keyframes from each video and queries the VLM to produce a structured scene descriptor:

```json
{
  "environment": "indoor parking garage",
  "time_of_day": "nighttime",
  "lighting": "poorly-lit",
  "density": "sparse",
  "typical_activities": ["vehicles entering/exiting", "pedestrians walking to cars"],
  "notable_objects": ["parked cars", "concrete pillars", "security cameras"]
}
```

Multiple keyframe responses are aggregated via **majority vote** (categoricals) and **frequency-ordered union** (lists).

**Supports two modes**:
- LAVAD mode: reads pre-extracted frames (`--root_path` + `--annotationfile_path`)
- Raw video mode: extracts keyframes directly (`--video_dir`)

### M2: Normality Definition Generator (`scana/m2_normality_gen.py`)

**Model**: LLaMA-3-70B-Instruct (frozen, HuggingFace Transformers)

Takes M1's scene descriptor and generates scene-specific normality rules:

```json
{
  "normal_behaviors": [
    "vehicles slowly entering or leaving parking spaces",
    "pedestrians walking at normal pace between vehicles",
    "..."
  ],
  "anomaly_indicators": [
    "person running between vehicles",
    "vehicle driving at high speed",
    "person lying on the ground",
    "..."
  ],
  "normality_reference": "In an indoor parking garage at night, expected activity includes vehicles slowly entering or exiting parking spaces and pedestrians walking at normal pace."
}
```

### M3a: Conditioned Captioner (`scana/m3_conditioned_captioner.py`)

**Model**: Qwen2.5-VL-7B-Instruct (frozen)

Drop-in replacement for LAVAD's BLIP-2 captioner. Injects M2's normality rules into every captioning prompt:

> *"This is an indoor parking garage at nighttime. Normal behaviors here include: vehicles slowly entering/exiting, pedestrians walking at normal pace. Describe what is happening... If any of the following unusual behaviors are visible: person running, vehicle at high speed, explicitly name them."*

### M3b: Normality-Aware LLM Scorer (`scana/m3_normality_scorer.py`)

**Model**: LLaMA-3-70B-Instruct (frozen, HuggingFace Transformers)

Replaces LAVAD's LLaMA-2-13B scoring (which uses a static "how suspicious?" prompt) with normality-conditioned prompts. Two-pass flow:
1. **Summary pass**: generate temporal summaries from conditioned captions
2. **Scoring pass**: rate each summary on [0, 1] anomaly scale with normality_reference as context

Score format: LAVAD-compatible `{frame_idx_str: float_score}` JSON.

### M3c: CLIP Scorer + Fusion (`scana/m3_clip_scorer.py`)

**Model**: CLIP ViT-L/14 (OpenAI weights, frozen)

Replaces LAVAD's entire ImageBind + FAISS retrieval pipeline (Steps 02–06) with direct CLIP similarity:

```
clip_score = 1 − sim(frame, normality_reference) + sim(frame, mean(anomaly_indicators))
```

Final score = **α · llm_score + (1−α) · clip_score** (default α=0.6)

Output: one `.npy` array per video containing frame-level anomaly scores.

### M4: Temporal Boundary Refinement (`scana/m4_temporal_refine.py`)

**Model**: LLaMA-3-70B-Instruct (frozen)

Applies chain-of-thought reasoning to refine coarse anomaly window boundaries:

1. Threshold M3 scores → detect coarse windows
2. For each window, build a caption sequence around the boundary
3. Ask LLM to pinpoint the exact onset/offset frame via CoT
4. Binary-search-style iteration: if confidence < "high", halve the search window and repeat

Output: JSON with refined `(onset, offset)` segments, enabling **LaAP evaluation**.

### LaAP Metric (`scana/metrics/laap.py`)

Implementation of Latency-aware Average Precision from [arXiv 2505.19022](https://arxiv.org/abs/2505.19022). Key property: rewards earlier detection within anomaly segments via temporal decay weighting. This is the metric that differentiates SCANA from all prior training-free methods.

---

## Quick Start

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate scana
```

### 2. Clone LAVAD (already done if you followed setup)

```bash
cd Anamoly_detection/lavad
git clone https://github.com/lucazanella/lavad.git
```

### 3. Download Models

```bash
export HF_HOME=/path/to/large/storage/hf_cache
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct
huggingface-cli login  # accept LLaMA-3 license first
huggingface-cli download meta-llama/Meta-Llama-3-70B-Instruct
# CLIP ViT-L/14 downloaded automatically by open_clip
```

### 4. Prepare Dataset (UCF-Crime example)

```bash
# Extract frames (LAVAD Step 00)
cd lavad/lavad
bash scripts/00_extract_frames.sh
cd ../..

# Symlink data
ln -s /path/to/UCF-Crime data/ucf_crime
```

### 5. Run Full Pipeline

```bash
bash scripts/run_scana_ucf.sh
```

### 6. Run Ablations

```bash
bash scripts/run_ablation.sh --ablation A1  # no M1 (static scene)
bash scripts/run_ablation.sh --ablation A3  # no M4 (coarse boundaries)
bash scripts/run_ablation.sh --ablation A4  # CLIP only
bash scripts/run_ablation.sh --ablation A5  # LLM only
```

---

## Datasets

| Dataset | Videos | Metric | Role |
|---------|--------|--------|------|
| UCF-Crime | 1,900 | AUC-ROC + **LaAP** | Primary benchmark |
| XD-Violence | 4,754 | AP | Violence detection |
| UBnormal | 211 | AUC-ROC | Zero-shot / open-set |
| MSAD | 360 | AUC-ROC | Multi-scene generalisation |

---

## Expected Results

| Metric | Target | Reasoning |
|---|---|---|
| UCF-Crime AUC | 84–88% | Beat LAVAD (~79%), approach VadCLIP (88%) |
| XD-Violence AP | 77–82% | Beat LAVAD-style baselines |
| UBnormal AUC | 76–80% | Beat LAVIDA (76.45%) in true zero-shot |
| MSAD AUC | >66% | Beat RTFM (66.3%) |
| UCF-Crime LaAP | >+5% over LAVAD | Strongest claim — no prior method has optimised for it |

---

## Ablation Studies

| ID | Change | Expected Effect |
|---|---|---|
| A1 | Remove M1 (static scene descriptor) | AUC ↓, LaAP ↓ — quantifies Gap 1 |
| A2 | Remove M2 (generic "normal/anomalous" text) | AUC ↓ — quantifies normality adaptation |
| A3 | Remove M4 (coarse M3 boundaries) | AUC same, LaAP ↓↓ — quantifies Gap 2 |
| A4 | α=0 (CLIP only, no LLM scoring) | AUC ↓ — shows LLM necessity |
| A5 | α=1 (LLM only, no CLIP) | AUC ↓ — shows CLIP necessity |

---

## Key Design Decisions

1. **LAVAD is unmodified** — we wrap it, importing only `VideoRecord` and path utilities. This ensures reproducible baselines.
2. **HuggingFace Transformers only** — we do not use LAVAD's Meta `Llama.build()` API. All SCANA modules use `transformers.AutoModelForCausalLM`.
3. **CLIP replaces ImageBind entirely** — LAVAD's 4-step retrieval pipeline (index → clean → summary-index → refine) is replaced by direct CLIP ViT-L/14 similarity with M2's normality text. This is simpler and enables normality-conditioned scoring.
4. **Same output formats** — caption JSONs, score JSONs, and annotation files follow LAVAD's conventions for interoperability.

---

## Citation

```bibtex
@inproceedings{zanella2024harnessing,
  title={Harnessing Large Language Models for Training-free Video Anomaly Detection},
  author={Zanella, Luca and Menapace, Willi and Mancini, Massimiliano and Wang, Yiming and Ricci, Elisa},
  booktitle={CVPR},
  year={2024}
}
```

Models: Qwen2.5-VL (Alibaba), LLaMA-3 (Meta), CLIP (OpenAI).  
Datasets: UCF-Crime (UCF), XD-Violence (PKU), UBnormal (U. Bucharest), MSAD (NeurIPS 2024).  
LaAP metric: arXiv 2505.19022 (2025).
