#!/bin/bash

#SBATCH --job-name=diffuseq
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem-per-cpu=5g
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00
#SBATCH --account=eecs598s007f22_class
#SBATCH --partition=spgpu
#SBATCH --mail-user=yiweilyu@umich.edu
#SBATCH --export=ALL



python3 -u run_decode.py \
--model_dir /gpfs/automountdir/gpfs/homes/SEAS/home/g21775526/code/tools/DiffuSeq_StylePTB/diffusion_models/diffuseq_TPA_h128_lr1e-05_t1000_sqrt_lossaware_seed103_TPA20251124-11:47:45 \
--seed 132 \
--split test \
--pattern ema_0.9999_0


