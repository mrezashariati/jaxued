#!/usr/bin/env bash
#SBATCH --job-name=accel-ablation
#SBATCH --array=1-18%12
#SBATCH --partition=L40S-DSA,RTXA6000,L40S,A100-PCI,A100-80GB,A100-RP,RTX3090,batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mosh03@dfki.de
set -euo pipefail

# wandb: read the API key from a private file on Pegasus (mode 600, never in git).
# Exported here, at run time, so Slurm does not store it with the job's submit environment.
# srun passes it into the container.
WANDB_API_KEY="$(cat "${HOME}/.config/wandb_key")"
export WANDB_API_KEY

# Every array task runs one line of the list: task 1 runs line 1, task 2 runs line 2, ...
CMD="$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/plr_ablations.txt)"
export CMD

srun -K \
  --container-image=/enroot/nvcr.io_nvidia_jax_26.12-py3.sqsh \
  --container-workdir="${SLURM_SUBMIT_DIR}" \
  --container-mounts="/netscratch/${USER}:/netscratch/${USER}" \
  bash scripts/run_one.sh
