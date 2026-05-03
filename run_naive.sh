#!/bin/bash
set -e 

TOTAL_RUNS=1
# MODEL_NAME="Gemma4-e4b"
MODEL_NAME="Qwen 3.5 35B Ollama"

# BATCH_TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BATCH_TIMESTAMP="20260426_222836"
TIMING_LOG="timing_naive.txt"

SCRIPT_START=$(date +%s)
echo "Starting $TOTAL_RUNS reproducibility runs..."
echo "Batch Timestamp: $BATCH_TIMESTAMP"
echo "Script started at: $(date)" | tee -a $TIMING_LOG

for IS_CONTENT in "True"
do
    for DATA_PATH in "data/dev_set.csv" "data/test_set.csv"
    do
    echo "*******************************************"
    echo " Starting pipeline with is_content = $IS_CONTENT | data = $DATA_PATH"
    echo "*******************************************"
    CONTENT_START=$(date +%s)
    
    for i in $(seq 1 $TOTAL_RUNS)
    do
        echo "==========================================="
        echo " Executing Run $i of $TOTAL_RUNS (Content: $IS_CONTENT, Data: $DATA_PATH)"
        echo "==========================================="
        RUN_START=$(date +%s)
        
        python batch_naive.py --run_id $i --batch_timestamp "$BATCH_TIMESTAMP" --model_name "$MODEL_NAME" --is_content $IS_CONTENT --data "$DATA_PATH"
        
        RUN_END=$(date +%s)
        echo "Run $i (is_content=$IS_CONTENT, data=$DATA_PATH) duration: $((RUN_END - RUN_START))s" | tee -a $TIMING_LOG
        sleep 2 
    done

    CONTENT_END=$(date +%s)
    echo "is_content=$IS_CONTENT, data=$DATA_PATH total duration: $((CONTENT_END - CONTENT_START))s" | tee -a $TIMING_LOG
    done
done

SCRIPT_END=$(date +%s)
TOTAL=$((SCRIPT_END - SCRIPT_START))
echo "" | tee -a $TIMING_LOG
echo "=============================================" | tee -a $TIMING_LOG
echo "All runs completed at: $(date)" | tee -a $TIMING_LOG
echo "Total script duration: ${TOTAL}s ($(($TOTAL/60))m $(($TOTAL%60))s)" | tee -a $TIMING_LOG
echo "=============================================" | tee -a $TIMING_LOG