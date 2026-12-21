#!/bin/bash
# Kaggle GPU runner for TripoSR or TRELLIS.2
# Auto-shutdown after generation to save 30h/week quota
# Usage: ./kaggle_run.sh [triposr|trellis2]

set -e

KAGGLE_KEY="KGAT_be2de67274fcca8dec00db28116680c0"
NOTEBOOK_TYPE="${1:-triposr}"

# Setup Kaggle credentials
mkdir -p ~/.kaggle
echo "{\"username\":\"eniyang\",\"key\":\"$KAGGLE_KEY\"}" > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Verify kaggle CLI
if ! command -v kaggle &> /dev/null; then
    echo "Installing kaggle CLI..."
    pip install -q kaggle
fi

# Create dataset with reference image
echo "Creating dataset with reference image..."
mkdir -p /tmp/dragon-reference
cp models/dragon_east_final2/concept.png /tmp/dragon-reference/concept.png 2>/dev/null || \
cp models/dragon_test_v1_hero_cinematic.png /tmp/dragon-reference/concept.png 2>/dev/null || \
cp models/dragon_ultra/v0_seed0_hero_ultra.png /tmp/dragon-reference/concept.png 2>/dev/null

# Check if dataset exists, if not create
DATASET_NAME="dragon-reference-3d"
DATASET_SLUG="eniyang/$DATASET_NAME"

if ! kaggle datasets status "$DATASET_SLUG" 2>/dev/null; then
    echo "Creating new dataset..."
    kaggle datasets init -p /tmp/dragon-reference
    # Update dataset-metadata.json
    cat > /tmp/dragon-reference/dataset-metadata.json << META
{
  "title": "Dragon Reference for 3D Generation",
  "id": "$DATASET_SLUG",
  "licenses": [{"name": "CC0-1.0"}]
}
META
    kaggle datasets create -p /tmp/dragon-reference --public
else
    echo "Dataset exists, updating..."
    kaggle datasets version -p /tmp/dragon-reference -m "Updated reference image"
fi

# Select notebook
if [ "$NOTEBOOK_TYPE" = "trellis2" ]; then
    NOTEBOOK_FILE="kaggle_trellis2.ipynb"
    KERNEL_TITLE="TRELLIS2-Dragon-3D"
    OUTPUT_FILE="dragon_trellis2_final.glb"
else
    NOTEBOOK_FILE="kaggle_triposr.ipynb"
    KERNEL_TITLE="TripoSR-Dragon-3D"
    OUTPUT_FILE="dragon_triposr_final.glb"
fi

# Push notebook
echo "Pushing kernel: $KERNEL_TITLE..."
kaggle kernels push -p "/mnt/DATA/sendiri/Making-Ai/AI-swarm/$NOTEBOOK_FILE" -t "$KERNEL_TITLE" 2>/dev/null || true

# Run kernel
echo "Running kernel (auto-shutdown after generation)..."
kaggle kernels run -u eniyang -k "$KERNEL_TITLE" --timeout 3600

# Wait for completion (polling)
echo "Waiting for completion..."
for i in {1..60}; do
    STATUS=$(kaggle kernels status eniyang/"$KERNEL_TITLE" 2>/dev/null | grep -i status || echo "unknown")
    echo "  Status: $STATUS"
    if echo "$STATUS" | grep -qi "complete\|error\|failed"; then
        break
    fi
    sleep 30
done

# Download output
echo "Downloading output..."
mkdir -p /tmp/kaggle_output
kaggle kernels output eniyang/"$KERNEL_TITLE" -p /tmp/kaggle_output 2>/dev/null || true

# Find and copy GLB
GLB_FILE=$(find /tmp/kaggle_output -name "*.glb" -type f | head -1)
if [ -n "$GLB_FILE" ]; then
    DEST="models/${OUTPUT_FILE}"
    cp "$GLB_FILE" "$DEST"
    echo "SUCCESS: Saved to $DEST"
    ls -la "$DEST"
else
    echo "WARNING: No GLB found in output"
    ls -la /tmp/kaggle_output/
fi

# Cleanup kernel to save quota
echo "Cleaning up kernel..."
kaggle kernels delete eniyang/"$KERNEL_TITLE" --yes 2>/dev/null || true

echo "Done! Check models/${OUTPUT_FILE}"
