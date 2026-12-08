#!/bin/bash
#SBATCH -A training2661
#SBATCH -p eval-ttbh
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -J vit-profile
# Device profile of ViT training steps (profile_vit.py), summarized by summarize_profile.py. Submit from the repo root:
#   mkdir -p $TT_BASE/logs && sbatch -o $TT_BASE/logs/%x-%j.log tt-train/sources/examples/vit/profile_vit.sbatch
# Options (env): MODEL (default vit-s/16), BS (default 128), ARGS (more profile_vit.py args).
# Needs a profiler build: jureca/build.sbatch without --disable-profiler.
# Writes small summary to tt-train/sources/examples/vit/profiles/<model>-b<BS>.{md,csv,trace.json};
# the raw tracy output (GBs) goes to $TT_BASE/profiles/<job id>/.
set -eo pipefail
source jureca/env.sh
MODEL=${MODEL:-vit-s/16}
BS=${BS:-128}
TAG=$(echo "$MODEL" | tr -d '/')-b$BS
EX=tt-train/sources/examples/vit
RAW=$TT_BASE/profiles/${SLURM_JOB_ID:-local}
mkdir -p "$RAW" "$EX/profiles"
echo "host: $(hostname)  chip: $TT_VISIBLE_DEVICES  model: $MODEL  batch: $BS  raw: $RAW"

# 1) wall-clock step time without the profiler
timeout 900 python -u $EX/profile_vit.py --model "$MODEL" --batch-size "$BS" --timing-json "$RAW/timing.json" $ARGS
# 2) device profile
export TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=100000
env -u TT_METAL_DPRINT_CORES timeout 1500 python -m tracy -r -v -p -o "$RAW" \
    $EX/profile_vit.py --model "$MODEL" --batch-size "$BS" --meta-json "$RAW/meta.json" $ARGS
CSV=$(find "$RAW" -name 'ops_perf_results_*.csv' | sort | tail -1)
[ -n "$CSV" ] || { echo "FAIL: no ops_perf_results CSV under $RAW"; exit 1; }
# 3) summary
python $EX/summarize_profile.py "$CSV" --meta "$RAW/meta.json" --timing "$RAW/timing.json" \
    --out-md "$EX/profiles/$TAG.md" --out-csv "$EX/profiles/$TAG.csv" --out-trace "$EX/profiles/$TAG.trace.json"
echo "PROFILE DONE: $EX/profiles/$TAG.md (raw: $RAW)"
