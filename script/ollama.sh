#!/bin/bash
#SBATCH --job-name=ollama
#SBATCH --partition=short
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=ollama_server_%j.out

OLLAMA_BIN="/home/fdharma/.local/bin/ollama"
MODEL="qwen3.5:35b"
source ~/TA2/bin/activate
export OLLAMA_HOST=0.0.0.0:11435
export OLLAMA_MODELS=/home/fdharma/ollama_models
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=8
export OLLAMA_CONTEXT_LENGTH=4096
export OLLAMA_FLASH_ATTENTION=1

pkill -u $USER -9 ollama
sleep 2

$OLLAMA_BIN serve > ollama_logs.txt 2>&1 &
OLLAMA_PID=$!

echo "Waiting for server to be ready..."
until $OLLAMA_BIN list > /dev/null 2>&1; do
    sleep 2
done

echo "hello" | $OLLAMA_BIN run $MODEL --think=false

echo "✅ Server ready at http://$NODE_IP:11435"

bash /home/fdharma/TA/run_all.sh
echo "✅ Experiment completed."

# Keep ollama alive until job time limit if needed
while kill -0 $OLLAMA_PID 2>/dev/null; do
    sleep 60
done