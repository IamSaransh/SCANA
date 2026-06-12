#!/bin/bash
# =============================================================================
# Download Data from Dropbox
# =============================================================================
# This script downloads a folder from Dropbox as a ZIP file by changing 
# dl=0 to dl=1 in the URL.
# =============================================================================

set -euo pipefail

# The URL provided by the user, with dl=1 to force download
DROPBOX_URL="https://www.dropbox.com/scl/fo/2aczdnx37hxvcfdo4rq4q/AOjRokSTaiKxXmgUyqdcI6k?rlkey=5bg7mxxbq46t7aujfch46dlvz&e=1&st=045ooy4y&dl=1"

# Target zip file name
OUTPUT_ZIP="data/downloads/dropbox_data.zip"

mkdir -p data/downloads

echo "=========================================="
echo "Starting Dropbox download..."
echo "=========================================="

# Use wget with --content-disposition to try to get the original filename, 
# or save to a specific output file. Since it's a folder, Dropbox zips it.
wget -O "$OUTPUT_ZIP" "$DROPBOX_URL"

echo "=========================================="
echo "Download finished! Saved to $OUTPUT_ZIP"
echo "You can unzip it using:"
echo "unzip $OUTPUT_ZIP -d data/raw_videos/"
echo "=========================================="
