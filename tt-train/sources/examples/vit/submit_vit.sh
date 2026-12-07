#!/bin/bash
# Submit train_vit.sbatch with remote data loading (the default): a heterogeneous Slurm job whose second component is
# LOADER_NODES dc-cpu node(s) running 8 loader servers each (remote_loader.py; see the README). From the repo root:
#   [NDEV=8 RUN_NAME=... ARGS="..."] tt-train/sources/examples/vit/submit_vit.sh [sbatch options for the Galaxy part]
#   e.g. NDEV=8 ARGS="$RECIPE" tt-train/sources/examples/vit/submit_vit.sh --gres=gpu:8 -t 24:00:00 -o $TT_BASE/logs/%x-%j.log
# LOADER_NODES=0: local loading only (no CPU node; loader workers on the Galaxy host, as train_vit.sbatch alone).
#
# The sbatch options apply to the Galaxy component only: the CPU component is appended after ":" with its own options
# (the script's #SBATCH lines only cover the first component, and options before ":" only that one). It gets the same
# time limit (-t/--time, else the script's), or the dc-cpu default of 1 h would end the loaders mid-run.
set -eo pipefail
SCRIPT=tt-train/sources/examples/vit/train_vit.sbatch
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
NODES=${LOADER_NODES:-1}
CPU=()
if [ "$NODES" -gt 0 ]; then
    T=$(sed -n 's/^#SBATCH -t //p' "$SCRIPT" | head -1)
    args=("$@")
    for ((i = 0; i < ${#args[@]}; i++)); do
        case ${args[i]} in
            -t | --time) T=${args[i + 1]} ;;
            --time=*) T=${args[i]#--time=} ;;
            -t?*) T=${args[i]#-t} ;;
        esac
    done
    ACCOUNT=$(sed -n 's/^#SBATCH -A //p' "$SCRIPT" | head -1)
    CPU=(: -A "$ACCOUNT" -p dc-cpu -N "$NODES" --ntasks-per-node=8 -c 16 -t "$T")
fi
exec sbatch "$@" "${CPU[@]}" "$SCRIPT"
