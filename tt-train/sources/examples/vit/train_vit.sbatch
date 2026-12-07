#!/bin/bash
#SBATCH -A training2661
#SBATCH -p eval-ttbh
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -J vit
# ViT on CIFAR-10 or ImageNet-1k on JURECA eval-ttbh (Blackhole Galaxy). Submit from the repo root:
#   mkdir -p $TT_BASE/logs && sbatch -o $TT_BASE/logs/%x-%j.log tt-train/sources/examples/vit/train_vit.sbatch
# Smoke test:  ARGS="--max-steps 50 --eval-batches 2" sbatch -t 00:15:00 -o ... <this file>
# The run lives in $TT_BASE/runs/$RUN_NAME (default vit-<job id>) and checkpoints there after every
# epoch (ckpt.bin; each epoch is also kept as ckpt-epochNNN.bin). A job with the RUN_NAME of an earlier
# one resumes from ckpt.bin, so a run longer than the time limit is a chain of jobs:  RUN_NAME=x sbatch --dependency=afterany:<job id> ... <this file>
# ViT-S/16 on ImageNet (Beyer et al. 2022): see the README for ARGS; JPEG decoding needs CPUs (-c 8).
# DDP on N chips (weak scaling: --batch-size stays per chip, global batch = N x it):
#   NDEV=4 sbatch --gres=gpu:4 -o ... <this file>
#   A 1xN mesh graph descriptor is written to the run dir and passed via TT_MESH_GRAPH_DESC_PATH;
#   tt-metal places that Ethernet line on the assigned chips itself. If the chips Slurm hands out do
#   not contain such a line (busy node), the job fails at device open -> resubmit later.
# Remote data loading on CPU nodes (the default for ImageNet): submit with submit_vit.sh, which makes this a
# heterogeneous job whose second component is the CPU nodes, one loader server per task (remote_loader.py; batches
# come over InfiniBand). Submitted with plain sbatch, the job loads on the Galaxy host. By hand (file name last, and
# the CPU part needs its own -t, else dc-cpu's 1 h default ends the loaders):
#   NDEV=8 sbatch --gres=gpu:8 -t T -o ... : -A training2661 -p dc-cpu -N 1 --ntasks-per-node=8 -c 16 -t T <this file>
#   Several servers per node: one server process forwards only ~2000 img/s of fp32 ViT-S batches.
#   LOADER_ARGS="--workers 24" sets server options (default: the node's hardware threads / servers per node).
# wandb: offline in the job (no internet on compute nodes), upload later from a login node with
#   jureca/wandb_sync.sh.   Project: WANDB_PROJECT (default ttml-vit), off: NO_WANDB=1,
#   team: WANDB_ENTITY (default tum-tt-lab-runs, set in jureca/env.sh)
set -eo pipefail
source jureca/env.sh
NDEV=${NDEV:-1}
echo "host: $(hostname)  Slurm chips: $TT_VISIBLE_DEVICES  NDEV: $NDEV  args: ${ARGS:-<defaults>}"

RUN_NAME=${RUN_NAME:-vit-${SLURM_JOB_ID:-local}}
RUN_DIR=$TT_BASE/runs/$RUN_NAME
mkdir -p "$RUN_DIR"

if [ "$NDEV" -gt 1 ]; then
    NVIS=$(echo "$TT_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
    [ "$NVIS" -ge "$NDEV" ] || { echo "NDEV=$NDEV but Slurm assigned $NVIS chip(s): use --gres=gpu:$NDEV"; exit 1; }
    export TT_MESH_GRAPH_DESC_PATH=$RUN_DIR/mgd_1x$NDEV.textproto
    cat > "$TT_MESH_GRAPH_DESC_PATH" <<EOF
mesh_descriptors {
  name: "M0"
  arch: BLACKHOLE
  device_topology { dims: [ 1, $NDEV ], dim_types: [ LINE, LINE ] }
  host_topology   { dims: [ 1, 1 ] }
  channels { count: 2 policy: STRICT }
}

top_level_instance { mesh { mesh_descriptor: "M0" mesh_id: 0 } }
EOF
    echo "DDP over $NDEV of chips $TT_VISIBLE_DEVICES, MGD $TT_MESH_GRAPH_DESC_PATH"
fi

LOADER_FLAGS=
if [ "${SLURM_HET_SIZE:-1}" -gt 1 ]; then
    export LOADER_DIR=$RUN_DIR/loaders-$SLURM_JOB_ID LOADER_ARGS
    export LOADER_TOKEN=$(python -c "import secrets; print(secrets.token_hex(16))")  # servers accept only this job
    mkdir -p "$LOADER_DIR"
    echo "remote loading: $SLURM_NTASKS_HET_GROUP_1 server(s) on $SLURM_JOB_NODELIST_HET_GROUP_1, rendezvous $LOADER_DIR"
    # Listen on the node's InfiniBand address (ib0 on dc-cpu); env.sh cds to the repo root. --cpu-bind=none: all
    # hardware threads (Slurm binds a -c 128 step to 128 of the 256).
    srun --het-group=1 --cpu-bind=none bash -c 'source jureca/env.sh
        IP=$(ip -4 -br addr | awk '"'"'$1 ~ /^ib/ {split($3, a, "/"); print a[1]; exit}'"'"')
        exec python -u tt-train/sources/examples/vit/remote_loader.py --dir "$LOADER_DIR" ${IP:+--host $IP} $LOADER_ARGS' &
    LOADER_PID=$!
    trap 'kill $LOADER_PID 2>/dev/null || true' EXIT
    LOADER_FLAGS="--loader-servers $SLURM_NTASKS_HET_GROUP_1 --loader-dir $LOADER_DIR"
fi

export WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR=$RUN_DIR WANDB_RUN_GROUP=$RUN_NAME  # one wandb run per job
[ -n "$NO_WANDB" ] || WANDB_ARGS="--wandb-project ${WANDB_PROJECT:-ttml-vit} --wandb-name $RUN_NAME-${SLURM_JOB_ID:-local}"
# One CSV per job: a resumed run must not overwrite the rows of the job before it.
python -u tt-train/sources/examples/vit/train_vit.py --num-devices "$NDEV" --checkpoint "$RUN_DIR/ckpt.bin" \
    --metrics "$RUN_DIR/metrics-${SLURM_JOB_ID:-local}.csv" $LOADER_FLAGS $WANDB_ARGS $ARGS
