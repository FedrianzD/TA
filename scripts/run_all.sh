#!/bin/bash
set -e 

echo "🚀 Starting Full Evaluation Pipeline..."

echo "==========================================="
echo " STEP 1: Running Naive RAG Evaluation"
echo "==========================================="
bash scripts/run_naive.sh

echo "==========================================="
echo " STEP 2: Running CoRAG Evaluation"
echo "==========================================="
bash scripts/run_ablation.sh

echo "🎉 All pipelines completed successfully!"