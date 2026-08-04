#!/bin/bash
set -e

MODEL_NAME="Qwen 3.5 35B Ollama"
RUN_NAME="run-1"

for DATA_PATH in "data/dev_set.csv" "data/test_set.csv"
do
    echo "==========================================="
    echo " Executing CoRAG Ablation: $DATA_PATH"
    echo "==========================================="
    python src/corag_ablation.py --run_name "$RUN_NAME" --model_name "$MODEL_NAME" --is_content "True" --data "$DATA_PATH" --mode ablation
done
