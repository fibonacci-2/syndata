#!/bin/bash
#SBATCH --job-name=vae-1.1
#SBATCH --output=vae-1.1_%j.out
#SBATCH --error=vae-1.1_%j.err
#SBATCH --time=168:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
##SBATCH --gpus-per-node=8
#SBATCH -p superChip -N 1
##SBATCH --gres=gpu:4

module load python3

cd "$SLURM_SUBMIT_DIR"

OUTPUT_DIR="outputs/1.1"
mkdir -p "$OUTPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
cp "$0" "$OUTPUT_DIR/training_job.sh"

source /SEAS/home/g21775526/torch-py_3.9-aarm64/bin/activate
module load python3
python -m pip install --upgrade scikit-learn

torchrun --standalone  vae.py \
    > "$OUTPUT_DIR/py-output.txt" 2>&1


echo "End time: $(date)"
echo "All outputs saved to: $OUTPUT_DIR"