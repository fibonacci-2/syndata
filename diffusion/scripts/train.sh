#!/bin/bash

#SBATCH --job-name=diffuseq
#SBATCH --mail-type=ALL
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --mem-per-cpu=10g
#SBATCH --gres=gpu:4
#SBATCH --time=240:00:00
#SBATCH --partition=spgpu
#SBATCH --export=ALL


python3 -m torch.distributed.launch --nproc_per_node=1 --master_port=12258 --use_env run_train.py \
--diff_steps 1000 \
--lr 0.00001 \
--learning_steps 100000 \
--save_interval 1000 \
--seed 103 \
--noise_schedule sqrt \
--hidden_dim 128 \
--bsz 512 \
--microbatch 128 \
--dataset MTFD \
--data_dir /gpfs/automountdir/gpfs/homes/SEAS/home/g21775526/code/syndata/diffusion/datasets/MTFD \
--vocab bert \
--seq_len 64 \
--schedule_sampler lossaware \
--notes MTFD