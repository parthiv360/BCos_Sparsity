#!/bin/bash

SCRIPT_NAME="eap.py"
CONDA_ENV_NAME="base"  # Use the base environment

PROJECT_DIR="/home/pasa00007/Hiwi/BCos_Sparsity/"
CONDA_PYTHON="/home/pasa00007/.conda/envs/agentic-eval/bin/python"
MODULE_NAME="eap"

# Navigate to the project directory
cd "$PROJECT_DIR" || { echo "Failed to change directory to $PROJECT_DIR"; exit 1; }

echo "=========================================="
echo "Starting Edge Attribution Patching"
echo "Script: $SCRIPT_NAME"
echo "Conda Environment: $CONDA_ENV_NAME"
echo "=========================================="

"$CONDA_PYTHON" -m "$MODULE_NAME" \
    --checkpoint "bcos_gpt2/b_1.25/checkpoint-156250" \
    --name "bcos_gpt2_1.25" \
    --output_dir "eap_results" \

echo "=========================================="
echo "Edge Attribution Patching Completed"
echo "=========================================="
