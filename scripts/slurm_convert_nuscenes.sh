#!/bin/bash
#SBATCH --job-name=nusc_convert
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/UniTraj/scripts/logs/%x-%j.out
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/UniTraj/scripts/logs/%x-%j.out

## Same resource layout as OpenVO/slurm/my_inference.sh (known to schedule on gamma).
## The converter is CPU-only; the GPU is requested only to match that working config.
#SBATCH --mem=120gb
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --ntasks=32

## GAMMA config
#SBATCH --time=10:00:00
#SBATCH --qos=huge-long
#SBATCH --account=gamma
#SBATCH --partition=gamma

# Each converter worker loads its own copy of the nuScenes metadata. 16 workers
# hit the 120 GB limit (job 8604513, OOM), i.e. >7.5 GB per worker. 8 should fit.
export NUM_WORKERS=8

cd /fs/nexus-projects/sim2real/aliu/UniTraj
bash scripts/install_nuscenes.sh convert
