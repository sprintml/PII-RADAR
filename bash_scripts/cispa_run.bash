#!/bin/bash

#SBATCH --gres=gpu:4
#SBATCH --partition=tmp,xe8545,gpu
#SBATCH --output=logs/job-%j.out
#SBATCH --job-name=GUROMPL
#SBATCH --time=5-00:00:00

IMAGE=projects.cispa.saarland:5005#c02anko/dooooooooo:regen-v1

srun test -f ~/CISPA-home/.config/enroot/.credentials

srun --container-image=$IMAGE bash "$@"
