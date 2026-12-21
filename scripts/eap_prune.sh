#!/bin/bash

SCRIPT_NAME="eap_rev_prune.py"
CONDA_ENV_NAME="base"  # Use the base environment

PROJECT_DIR="/home/pasa00007/Hiwi/BCos_Sparsity/"
CONDA_PYTHON="/home/pasa00007/.conda/envs/agentic-eval/bin/python"
MODULE_NAME="eap_rev_prune"

# Navigate to the project directory
cd "$PROJECT_DIR" || { echo "Failed to change directory to $PROJECT_DIR"; exit 1; }

echo "=========================================="
echo "Starting Edge Attribution Prune"
echo "Script: $SCRIPT_NAME"
echo "Conda Environment: $CONDA_ENV_NAME"
echo "=========================================="

"$CONDA_PYTHON" -m "$MODULE_NAME" \
    --checkpoint "vanilla_gpt2_epoch/checkpoint-156250" \
    --eap_path "eap_results/eap_scores_vanilla_gpt2.pt" \

echo "=========================================="
echo "Edge Attribution Prune Completed"
echo "=========================================="
