#!/bin/bash
# Train UniTraj on full nuScenes.
#   bash scripts/slurm_train.sh short|medium|full [extra hydra overrides...]
# Override any variable inline, e.g.:  LR=1e-3 EPOCHS=30 bash scripts/slurm_train.sh medium
#   METHOD=MTR bash scripts/slurm_train.sh full      (METHOD: myrl, MTR, forecast, ...)
# Hyperparameters (LR, BATCH_SIZE, HIDDEN_DIM, NUM_MODES) default to the method's own yaml;
# they are only overridden when set. The full preset also uses the yaml's max_epochs.

#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/UniTraj/scripts/logs/%x-%j.out

PRESET=$1; shift

# ---- presets: time limit, epochs, train scenes, batches per epoch ----
case "$PRESET" in
    short)  TIME=02:00:00;   : "${EPOCHS:=1}";   : "${MAX_SCENES:=null}"; : "${TRAIN_BATCHES:=50}"  ;;
    medium) TIME=12:00:00;   : "${EPOCHS:=20}";  : "${MAX_SCENES:=8000}"; : "${TRAIN_BATCHES:=1.0}" ;;
    full)   TIME=3-00:00:00; : "${EPOCHS:=}";    : "${MAX_SCENES:=null}"; : "${TRAIN_BATCHES:=1.0}" ;;
    *) echo "usage: bash scripts/slurm_train.sh short|medium|full [overrides...]"; exit 1 ;;
esac

# ---- method; hyperparameters come from configs/method/<METHOD>.yaml unless set ----
: "${METHOD:=myrl}"

DATA=/fs/nexus-projects/sim2real/aliu/nuscenes/scenarionet
JOB=train_${METHOD}_${PRESET}

# Not inside a job yet: submit this script with the preset's time limit.
if [ -z "$SLURM_JOB_ID" ]; then
    export EPOCHS MAX_SCENES TRAIN_BATCHES METHOD LR BATCH_SIZE HIDDEN_DIM NUM_MODES
    sbatch --job-name="$JOB" --time="$TIME" "$0" "$PRESET" "$@"
    exit
fi

# only override hyperparameters that were set explicitly
HP=()
[ -n "$EPOCHS" ]     && HP+=("method.max_epochs=$EPOCHS")
[ -n "$LR" ]         && HP+=("method.learning_rate=$LR")
[ -n "$BATCH_SIZE" ] && HP+=("method.train_batch_size=$BATCH_SIZE")
[ -n "$HIDDEN_DIM" ] && HP+=("method.hidden_dim=$HIDDEN_DIM")
[ -n "$NUM_MODES" ]  && HP+=("method.num_modes=$NUM_MODES")

eval "$(conda shell.bash hook)"
conda activate unitraj
cd /fs/nexus-projects/sim2real/aliu/UniTraj/unitraj

# all jobs of a method read its shared cache (unitraj/cache/<model_name>). If preprocessing changes, run ONE job
# with overwrite_cache=True and let it finish preprocessing before starting others.
python train.py method="$METHOD" debug=False use_wandb=False exp_name="${METHOD}_${PRESET}_${SLURM_JOB_ID}" \
    "train_data_path=[$DATA/train]" "val_data_path=[$DATA/val]" "max_data_num=[$MAX_SCENES]" \
    limit_train_batches="$TRAIN_BATCHES" load_num_workers=8 \
    "${HP[@]}" "$@"
