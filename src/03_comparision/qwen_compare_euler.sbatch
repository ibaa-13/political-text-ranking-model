#!/bin/bash
#SBATCH --job-name=qwen-pairs
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --gpus=rtx_6000:1
#SBATCH --output=qwen-pairs-%j.out

set -euo pipefail
module load stack/2024-06 python_cuda/3.11.6 eth_proxy
source ~/venvs/political-pairs/bin/activate
python ~/01_compare_texts_qwen.py \
  --input ~/ideological_luna_results.csv \
  --output ~/comparisons_qwen \
  --max-comparisons "${MAX_COMPARISONS:-5000}" \
  --batch-size "${BATCH_SIZE:-4}"
