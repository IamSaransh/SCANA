#!/bin/bash
# =============================================================================
# Download LAVAD Dataset Annotations from Google Drive
# =============================================================================

set -euo pipefail

conda run -n scana pip install -q "gdown>=6.0.0"

mkdir -p data/downloads data/ucf_crime data/xd_violence

echo "=========================================="
echo "Downloading UCF-Crime annotations..."
echo "=========================================="
conda run -n scana gdown "https://drive.google.com/uc?id=1_7juCgOoWjQruyH3S8_FBqajuRaORmnV" \
    -O data/downloads/ucf_crime.zip

echo "Extracting UCF-Crime..."
unzip -q -o data/downloads/ucf_crime.zip -d data/ucf_crime/
echo "UCF-Crime done."

echo "=========================================="
echo "Downloading XD-Violence annotations..."
echo "=========================================="
conda run -n scana gdown "https://drive.google.com/uc?id=1yzDP1lVwPlA_BS2N5Byr1PcaazBklfkI" \
    -O data/downloads/xd_violence.zip

echo "Extracting XD-Violence..."
unzip -q -o data/downloads/xd_violence.zip -d data/xd_violence/
echo "XD-Violence done."

echo "=========================================="
echo "Listing downloaded contents:"
echo ""
echo "UCF-Crime:"
ls data/ucf_crime/
echo ""
echo "XD-Violence:"
ls data/xd_violence/
echo "=========================================="
