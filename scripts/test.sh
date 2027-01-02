#!/bin/bash

SCRIPT_NAME="eval.py"
CONDA_ENV_NAME="base"  # Use the base environment

PROJECT_DIR="/home/pasa00007/Hiwi/BCos_Sparsity/"
CONDA_PYTHON="/home/pasa00007/.conda/envs/agentic-eval/bin/python"
MODULE_NAME="eval"

# Navigate to the project directory
cd "$PROJECT_DIR" || { echo "Failed to change directory to $PROJECT_DIR"; exit 1; }

echo "=========================================="
echo "Starting Checkpoint Evaluation"
echo "Script: $SCRIPT_NAME"
echo "Conda Environment: $CONDA_ENV_NAME"
echo "=========================================="

"$CONDA_PYTHON" -m "$MODULE_NAME" \
    --checkpoint "bcos_gpt2/b_1.25/checkpoint-125000" \
    --output_path "data/ioi_output/bcos_gpt2_1.25.4.csv"

echo "=========================================="
echo "Evaluation Completed"
echo "=========================================="
