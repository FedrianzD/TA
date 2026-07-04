#!/bin/bash
#SBATCH --job-name=vllm_dual_A100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=vllm_dual_%j.out

sleep $((84600 * 3))
