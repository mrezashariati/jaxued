#!/usr/bin/env bash
# Written by Claude for the curriculum prototype. Submit from the release dir:
#   sbatch --export=ALL,LIST=lists/xxx.txt --job-name=xxx --time=HH:MM:SS scripts/job.sbatch
#SBATCH --partition=L40S-DSA,RTXA6000,L40S,A100-PCI,A100-40GB,A100-80GB,A100-RP,V100-32GB,RTX3090,batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${LIST:?set LIST}"
# wandb: read the API key from a private file on Pegasus (mode 600, never in git).
# Exported here, at run time, so Slurm does not store it with the job's submit environment.
# srun passes it into the container.
WANDB_API_KEY="$(cat "${HOME}/.config/wandb_key")"
export WANDB_API_KEY
srun -K \
  --container-image=/enroot/nvcr.io_nvidia_jax_24.10-py3.sqsh \
  --container-workdir="${SLURM_SUBMIT_DIR}" \
  --container-mounts="/netscratch/${USER}:/netscratch/${USER}" \
  bash scripts/run_list.sh "${LIST}"
