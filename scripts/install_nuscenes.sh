#!/bin/bash
# Install nuScenes for UniTraj.
#
# UniTraj reads ScenarioNet-format data, so this script:
#   1. installs nuscenes-devkit + MetaDrive + ScenarioNet into the unitraj env
#   2. extracts the raw nuScenes metadata + map expansion into NUSC_ROOT
#   3. converts the nuScenes *prediction* splits (train / val) to ScenarioNet format
#
# Camera/lidar blobs are NOT needed for trajectory prediction, only:
#   - v1.0-trainval_meta.tgz            (Full dataset v1.0 -> Trainval -> Metadata)
#   - nuScenes-map-expansion-v1.3.zip   (Map expansion v1.3, includes prediction_scenes.json)
# Both need a free account: https://www.nuscenes.org/nuscenes#download
# Download them by hand into DOWNLOAD_DIR before running stage "extract".
#
# Usage:
#   bash scripts/install_nuscenes.sh [install|extract|convert|all]   (default: all)
# Use the mini split for a quick test: SPLITS="mini_train mini_val" with v1.0-mini.tgz.

set -euo pipefail

# --------------------------- UPDATE THESE ---------------------------
BASE=/fs/nexus-projects/sim2real/aliu
CONDA_ENV=${CONDA_ENV:-unitraj}
DOWNLOAD_DIR=${DOWNLOAD_DIR:-$BASE/nuscenes/downloads}   # where the .tgz/.zip files are
NUSC_ROOT=${NUSC_ROOT:-$BASE/nuscenes/raw}               # extracted nuScenes dataroot
OUT_ROOT=${OUT_ROOT:-$BASE/nuscenes/scenarionet}         # ScenarioNet-format output
SCENARIONET_SRC=${SCENARIONET_SRC:-$BASE/scenarionet}    # where to clone ScenarioNet
SPLITS=${SPLITS:-"train val"}                            # nuScenes prediction splits
NUM_WORKERS=${NUM_WORKERS:-16}
# --------------------------------------------------------------------

STAGE=${1:-all}

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

install_deps() {
    echo ">>> Installing nuscenes-devkit, MetaDrive, ScenarioNet into env '$CONDA_ENV'"
    local numpy_before
    numpy_before=$(python -c "import numpy; print(numpy.__version__)")

    pip install "nuscenes-devkit>=1.1.10"
    pip install "metadrive-simulator"
    if [ ! -d "$SCENARIONET_SRC" ]; then
        git clone https://github.com/metadriverse/scenarionet.git "$SCENARIONET_SRC"
    fi
    pip install -e "$SCENARIONET_SRC"

    local numpy_after
    numpy_after=$(python -c "import numpy; print(numpy.__version__)")
    if [ "$numpy_before" != "$numpy_after" ]; then
        echo "WARNING: numpy changed $numpy_before -> $numpy_after; re-check that UniTraj training still works."
    fi
    python -c "import nuscenes, metadrive, scenarionet; print('imports OK')"
}

extract_raw() {
    echo ">>> Extracting raw nuScenes into $NUSC_ROOT"
    local meta="$DOWNLOAD_DIR/v1.0-trainval_meta.tgz"
    local mapexp="$DOWNLOAD_DIR/nuScenes-map-expansion-v1.3.zip"
    for f in "$meta" "$mapexp"; do
        if [ ! -f "$f" ]; then
            echo "FATAL: missing $f"
            echo "Download it from https://www.nuscenes.org/nuscenes#download (login required)."
            exit 1
        fi
    done
    mkdir -p "$NUSC_ROOT/maps"
    tar -xzf "$meta" -C "$NUSC_ROOT"
    # Map expansion unpacks basemap/ expansion/ prediction/ -- these belong under maps/
    unzip -o -q "$mapexp" -d "$NUSC_ROOT/maps"

    for p in v1.0-trainval maps/expansion maps/prediction/prediction_scenes.json; do
        [ -e "$NUSC_ROOT/$p" ] || { echo "FATAL: $NUSC_ROOT/$p not found after extraction"; exit 1; }
    done
    echo "raw layout OK"
}

convert() {
    local version="v1.0-trainval"
    [[ "$SPLITS" == *mini* ]] && version="v1.0-mini"
    [ -d "$NUSC_ROOT/$version" ] || { echo "FATAL: $NUSC_ROOT/$version missing; run stage 'extract'"; exit 1; }

    for split in $SPLITS; do
        echo ">>> Converting prediction split '$split' -> $OUT_ROOT/$split"
        python "$SCENARIONET_SRC/scenarionet/convert_nuscenes.py" \
            --dataroot "$NUSC_ROOT" \
            --split "$split" \
            --database_path "$OUT_ROOT/$split" \
            --dataset_name nuscenes \
            --num_workers "$NUM_WORKERS" \
            --overwrite
    done

    echo
    echo "Done. Set these in unitraj/configs/config.yaml:"
    echo "  train_data_path: [ \"$OUT_ROOT/$(echo $SPLITS | awk '{print $1}')\" ]"
    echo "  val_data_path:   [ \"$OUT_ROOT/$(echo $SPLITS | awk '{print $NF}')\" ]"
    echo "  nuscenes_dataroot: '$NUSC_ROOT'"
}

case "$STAGE" in
    install) install_deps ;;
    extract) extract_raw ;;
    convert) convert ;;
    all)     install_deps; extract_raw; convert ;;
    *) echo "unknown stage '$STAGE' (install|extract|convert|all)"; exit 1 ;;
esac
