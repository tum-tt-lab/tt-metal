# ViT on CIFAR-10 and ImageNet-1k (Python, ttml)

Trains a Vision Transformer from scratch with ttml autograd on one device, or data-parallel (DDP) on
several chips of the Blackhole Galaxy: ViT-Tiny on CIFAR-10, and the ViT-S/16 ImageNet-1k baseline of
[Beyer et al. 2022](https://arxiv.org/abs/2205.01580).

| File | What |
|---|---|
| `ttml/models/vit/` (in `sources/ttml/`) | `ViT`, `ViTConfig`, `patchify`, autograd ops |
| `train_vit.py` | training loop: AdamW, warmup + cosine LR, grad clipping, gradient accumulation, mixup, eval each epoch, checkpoints, DDP |
| `data.py` | batch loading shared by the datasets: worker processes load, augment and patchify (uint8) |
| `remote_loader.py` | the same batches made on other machines (JURECA CPU nodes) and sent over TCP |
| `cifar10.py` | CIFAR-10 (in memory), crop/flip augmentation; run it directly to download |
| `imagenet.py` | ImageNet-1k (packed), minival split, the paper's augmentation; run it directly to download and pack |
| `train_vit.sbatch` | JURECA eval-ttbh job (1 chip, or `NDEV=N` chips, optionally with CPU nodes for loading); logs to CSV and offline wandb |
| `submit_vit.sh` | submits `train_vit.sbatch` with remote loading on a dc-cpu node (the default for ImageNet; `LOADER_NODES=0`: local) |
| `profile_vit.py`, `summarize_profile.py`, `profile_vit.sbatch` | device profile of a training step, summarized in `profiles/` |

## Model

`--model vit-ti/4` (default): ViT-Tiny (dim 192, 12 blocks, 3 heads, MLP 768, ~5.4M params) on native
32x32 images with 4x4 patches. Image size and number of classes come from `--dataset`. Details (see the
module docstring):

- **Patch embedding**: host-side `patchify` + `LinearLayer(48 -> dim)`, the same as a stride-4 conv.
- **Input**: uint8 pixel patches; the device casts them to fp32, applies mixup, normalizes (dataset mean/std,
  `ViTConfig.pixel_mean`/`pixel_std`), pads the token rows and rounds once to bf16 (`ViT.input_tokens`).
- **[CLS]**: input row 0 is zero, so after the patch Linear it is `bias + pos[0]`, a learnable vector.
- **Padding**: 65 tokens are padded to 96 (multiple of 32); a key mask hides the padding in SDPA.
- **Encoder**: pre-LN blocks (MHA + 4x GELU MLP), non-causal mask. **Head**: token 0 -> LayerNorm -> Linear (zero-init).

`--model vit-s/16`: ViT-S/16 (dim 384, 12 blocks, 6 heads, ~22M params) with the `ViTConfig` options of
Beyer et al.: global average pooling (`pool="gap"`, no [CLS] token), fixed 2D sin-cos position embedding
(`posemb="sincos2d"`), tanh pre-logits layer (`head="mlp"`), xavier_uniform attention/MLP weights
(`encoder_init="xavier"`, q/k/v as separate E x E matrices), no dropout. At 224px its 196 tokens are
padded to 224. `attention="composite"` and `use_composite_layernorm` select unfused kernels, to compare
optimised and unoptimised variants.

## Run

```bash
python tt-train/sources/examples/vit/cifar10.py      # once, on a login node (compute nodes have no internet)
# JURECA, from the repo root:
ARGS="--max-steps 50 --eval-batches 2" sbatch -t 00:15:00 -o $TT_BASE/logs/%x-%j.log \
    tt-train/sources/examples/vit/train_vit.sbatch          # smoke run
sbatch -t 04:00:00 -o $TT_BASE/logs/%x-%j.log tt-train/sources/examples/vit/train_vit.sbatch
NDEV=8 sbatch --gres=gpu:8 -t 00:20:00 -o $TT_BASE/logs/%x-%j.log \
    tt-train/sources/examples/vit/train_vit.sbatch          # DDP on 8 chips
```

Metrics go to `$TT_BASE/runs/<RUN_NAME>/metrics-<jobid>.csv` (default `RUN_NAME`: `vit-<jobid>`) and to an offline wandb run in the same
directory (team `tum-tt-lab-runs`, project `ttml-vit`; set `WANDB_PROJECT` / `WANDB_ENTITY` to change it, `NO_WANDB=1` to
turn it off). Upload with `jureca/wandb_sync.sh` from a login node. `--help` lists the model and
training flags. Every split other than the training split is evaluated after each epoch and logged as
`<split>/loss` and `<split>/prec@1` (top-1 accuracy), e.g. `test/prec@1` for CIFAR-10.

## Data parallel (DDP)

`--num-devices N` (`NDEV=N` in the sbatch) opens a 1xN mesh with the DDP parallelism context:

- Parameters (and the attention mask) are replicated; every device starts from the same weights.
- `--batch-size` is **per device**; each micro-batch of `N * batch-size` images is sharded along the
  batch dim (`shard_tensor_to_mesh_mapper(device, 0)`). Logits/losses come back with
  `concat_mesh_to_tensor_composer(device, 0)` for logging and eval. A step runs `--accum-steps`
  micro-batches (default 1), so the global batch is `accum-steps * N * batch-size`.
- After backward, the gradients are averaged over the mesh (all-reduce over the Ethernet fabric, summed
  in fp32 on device and cast back to bf16), then clipped and applied by AdamW, so all replicas stay
  identical. Same-shape gradients (the 12 blocks' qkv weights, ...) are concatenated and averaged in one
  collective each (~13 instead of ~150 per-parameter all-reduces); the result matches per-parameter
  sync up to one bf16 rounding step in a few elements.
- Host data prep (augment + patchify) runs in `--loader-workers` processes ahead of the device; at 8
  chips the 1024-image global batch would otherwise make the host the bottleneck. Batches stay uint8 up to the
  device: float work (normalization, mixup) on the host cost ~1.6 ms/img, and the main process spent ~460 ms per
  1024-image step converting an fp32 batch to bf16 for the upload (78 ms for the uint8 batch).
- Mixup pairs each image with its predecessor on the same device (the device batch rolled by one), so it needs
  no cross-device traffic.
- Learning rate and warmup are **not** rescaled automatically: the global batch grows with N, so
  steps per epoch shrink by N (warmup is in epochs, so it shrinks too). Tune `--lr` for large N.

The fabric needs a mesh graph descriptor: the sbatch writes a 1xN LINE descriptor to the run dir and
sets `TT_MESH_GRAPH_DESC_PATH`; tt-metal then places that line on the Slurm-assigned chips itself (the
order of `TT_VISIBLE_DEVICES` does not matter). Request exactly N chips (`--gres=gpu:N`): on an idle
node Slurm hands out the lowest ids, which form a line (0-3, 0-7 and 0-15 all worked).

Throughput (ViT-Tiny, 128 images per chip, JURECA jrc0950, 2026-11-26):

| chips | img/s | speedup | grad all-reduce |
|---|---|---|---|
| 1 | 2530 | 1.0x | - |
| 2 | 4850 | 1.9x | ~10 ms |
| 4 | 9690 | 3.8x | ~10 ms |
| 8 | 17900 | 7.1x | ~13 ms |

Full run, default hyperparameters (lr 1e-3, 100 epochs): 8 chips (global batch 1024) reach **82.6%**
test accuracy in 5 min 40 s, vs 81.1% in 36 min on 1 chip (batch 128).

On a busy node the free chips may not contain an N-chip line; the job then fails within seconds at
device open (fabric placement error, e.g. "no PGD grouping ... no embeddable MGD fallback"). Resubmit
when the node is less busy.

## ImageNet-1k: ViT-S/16 baseline (Beyer et al. 2022)

```bash
# data: the group's packed copy ($IMAGENET_DIR from jureca/env.sh; elsewhere see imagenet.py to pack one)
# the recipe, global batch 1024 (128 per chip and micro-batch):
RECIPE="--dataset imagenet --model vit-s/16 --epochs 90 --lr 1e-3 --warmup-steps 10000 --min-lr-factor 0 \
  --weight-decay 0.1 --mixup 0.2 --loader-workers 7 --log-every 50"
# submit_vit.sh: train_vit.sbatch with the data loading on a dc-cpu node (Remote data loading below); its options
# go to the Galaxy part. LOADER_NODES=0 tt-train/sources/examples/vit/submit_vit.sh ... loads on the Galaxy instead.
ARGS="$RECIPE --max-steps 20 --eval-batches 2" tt-train/sources/examples/vit/submit_vit.sh -t 00:30:00 \
    -o $TT_BASE/logs/%x-%j.log                                            # smoke run
NDEV=8 RUN_NAME=vits16-8dev ARGS="$RECIPE" tt-train/sources/examples/vit/submit_vit.sh --gres=gpu:8 -c 4 \
    -t 24:00:00 -o $TT_BASE/logs/%x-%j.log                                # 8 chips, 1 x 8 x 128
RUN_NAME=vits16-1dev ARGS="$RECIPE --accum-steps 8" tt-train/sources/examples/vit/submit_vit.sh -c 4 -t 24:00:00 \
    -o $TT_BASE/logs/%x-%j.log                                            # 1 chip, 8 x 128
# continue a run after the time limit (resumes from $TT_BASE/runs/<RUN_NAME>/ckpt.bin):
#   the same command with RUN_NAME of that run and --dependency=afterany:<job id>
```

Recipe = the paper's Appendix A: batch 1024, 90 epochs, Adam (0.9, 0.999), lr 1e-3, 10k warmup
steps, cosine to 0, weight decay on weight matrices only, clip 1.0, inception crop (5-100% area) + flip
+ RandAugment(2, 10) + mixup(0.2), eval resize 256 / crop 224, evaluated on `minival` (1% of train,
held out) and `val`. Known differences from big_vision:

- weight decay is `--weight-decay 0.1` because ttml AdamW multiplies it by lr (big_vision `wd=1e-4` is not)
- torchvision RandAugment, not big_vision's TF op set (same strength scale: 10 = maximum)
- patch embedding initialised normal(0, 0.02); big_vision uses flax's Conv default (encoder weights match:
  xavier_uniform, pre-logits lecun normal, zero head)
- bf16 activations; fp32 parameters and fp32 Adam moments (`--master-dtype float32`, the default); big_vision keeps
  the first moment in bf16. With `--master-dtype bfloat16` weight decay, beta2 decay and late small updates are lost
  to rounding (e.g. LayerNorm gammas never leave 1.0).
- mixup draws one weight per micro-batch (all devices together); big_vision draws one per device batch. Each
  image is mixed with its neighbour in its device's batch (big_vision also rolls the batch by one).

Speed (jrc0950, one epoch = 1238 steps, 8 chips, `-c 8`, `--loader-workers 14`):

| input pipeline | img/s | 90 epochs |
|---|---|---|
| fp32 batches, one read at a time (earlier versions) | ~1400-1700 | ~19-22 h |
| uint8 batches, device normalize/mixup, concurrent reads (2026-12-03, 400-step run) | ~3100 | ~10 h |

The loader still sets the pace (`train/data_wait` ~35%; steps without waiting run at ~3900 img/s). Random reads
from GPFS scratch take ~8 ms each, so each worker reads its batch with `READ_THREADS` concurrent preads
(`imagenet.py`). 1 chip (earlier pipeline, device-bound): 39 min per epoch, 544 img/s.

### Remote data loading (JURECA CPU nodes)

The Galaxy node's 64 hardware threads (shared by up to 32 chips) cannot decode and augment ImageNet as fast as 8 chips
train. Submitted as a heterogeneous job, `train_vit.sbatch` runs the loading on dc-cpu nodes instead. `submit_vit.sh`
does that by default: its options go to the Galaxy part, and it appends the CPU part (`LOADER_NODES` nodes, default 1;
0 = local loading) with the same time limit. Written out:

```bash
NDEV=8 RUN_NAME=vits16-8dev ARGS="$RECIPE" sbatch --gres=gpu:8 -c 4 -t 24:00:00 -o $TT_BASE/logs/%x-%j.log \
    : -A training2661 -p dc-cpu -N 1 --ntasks-per-node=8 -c 16 -t 24:00:00 tt-train/sources/examples/vit/train_vit.sbatch
```

- Options before `:` apply to the Galaxy part only, so the CPU part needs its own `-t`: without it, it gets dc-cpu's
  default of 1 h and the loaders stop mid-run. The file name goes last (before the `:`, the job is not heterogeneous).
  A heterogeneous job declared in the script (`#SBATCH hetjob`) would not work: command-line options such as
  `--gres=gpu:8` then apply to every component, and the CPU nodes have no chips.
- The training process needs ~2 CPUs with remote loading (`-c 4` is plenty; Slurm rounds up to whole cores).

- Every task of the CPU component runs one loader server (`remote_loader.py`) with the data.Loader-s of the run. With S
  servers, server k makes batches k, k + S, ... of each pass; the trainer (`--loader-servers S`) receives them over
  InfiniBand and yields them in order. A batch is a pure function of (seed, epoch, index), so a run gets exactly the
  batches of local loading (checked: same losses and eval results, step for step) and resumes the same way.
- Rendezvous through `<run dir>/loaders-<job id>`: the trainer writes `spec.json`, the servers build their loaders and
  write their addresses. Requests carry a per-job token (`LOADER_TOKEN`); frames are JSON headers + raw arrays, no
  pickle.
- The servers cannot import ttnn (dc-cpu runs Rocky 9, ttnn needs a newer glibc), so `patchify` lives in the
  numpy-only `ttml/models/vit/inputs.py`, which they load by path.
- Use several servers per node: one server process forwards only ~2000 img/s of fp32 ViT-S/16 batches (700 MB per
  1024 images). Workers per server default to the node's hardware threads / servers per node (`LOADER_ARGS="--workers
  N"` to change). A dc-cpu node is allocated (and billed) whole.

Loader-only throughput into jrc0950 (ViT-S/16 training batches of 1024 in fp32, i.e. before the uint8 input change,
2026-12-07): 1 node x 1 server ~2200 img/s, 1 x 4 ~5800, 1 x 8 ~11000, 2 x 4 ~11700. uint8 batches are 4x smaller.

Training on 8 chips (2026-12-07, 400 steps of the recipe, `-c 8`, one seed per run so no run reads cached images; mean
img/s over steps 50-400). Each row adds one commit; the remote column isolates the input format, since there the
loader is not the bottleneck:

| input pipeline | local, `--loader-workers 14` | remote, 1 dc-cpu node x 8 servers |
|---|---|---|
| fp32 batches, host normalize/mixup | 712 img/s (data wait 66%) | 2107 img/s (12%) |
| + uint8 batches, device normalize/mixup | 1959 (66%) | **4105 (0%)** |
| + concurrent reads | 3328 (32%) | 4104 (0%) |

With remote loading the run is device-bound (no data wait, 4105 img/s in every interval): 90 epochs in ~7.7 h. The
concurrent reads only matter for local loading; the CPU nodes' many workers already overlap their reads.

### From the original pipeline to this one, step by step: `--input`, `--bf16-in`, `--read-threads`

The original pipeline is still available, so each optimization can be measured on its own:

- `--input uint8` (default): uint8 batches; the device normalizes, mixes (partner: the predecessor on the same device)
  and pads them. `--input fp32`: the loader workers normalize and mix in float32 (partner: the predecessor in the whole
  micro-batch), as originally; the batch is uploaded as bf16 and the model only pads it (`ViTConfig.input_normalized`).
- `--bf16-in {loader,trainer}` (`--input fp32`): which process converts the batch float32 -> bf16, with identical
  results. `loader` (default): the loader workers, on the CPU nodes with remote loading; they ship bf16 (half the
  bytes). `trainer`: the training process, always on the Galaxy host, inside `Tensor.from_numpy`, whose
  element-by-element conversion takes ~310 ms per 1024-image batch on one thread (as originally).
- `--read-threads N` (default 16): ImageNet JPEG reads in flight per loader worker; 1 reads one at a time (as
  originally).
- `LOADER_NODES=0 submit_vit.sh ...`: local loading on the Galaxy host instead of a dc-cpu node.

8 chips, ViT-S/16 recipe, 400 steps (2026-12-08, one run at a time; img/s over steps 100-400):

| step | arguments | img/s | data wait |
|---|---|---|---|
| 1. original pipeline | `LOADER_NODES=0`, `--input fp32 --bf16-in trainer --read-threads 1` | 758 | 70% |
| 2. + remote loading | `--input fp32 --bf16-in trainer` | 2393 | 9% |
| 3. + bf16 conversion in the loaders | `--input fp32` | 3975 | 2% |
| 4. + uint8 input | (defaults) | 4105 | 0% |

Steps 2 and 3 give the same losses as the original pipeline, step for step (seed 42); step 1 ran with an unused seed
(1208), since local loading is limited by GPFS reads and seed 42's images were in GPFS's cache. Step 4 trains the same
but is not bit-identical (on-device rounding, mixup partners per device). The original pipeline was limited first by
loading (step 1: 70% data wait), then by the single-threaded bf16 conversion in the training process (step 2). uint8
gains another ~3% at 8 chips and moves 2.3x fewer bytes than bf16, which matters more with more chips. Concurrent
reads matter for local loading (uint8: 1959 -> 3328 img/s, benchmark above); remote loading has workers to spare.

## Profiling

```bash
# needs a profiler build (jureca/build.sbatch without --disable-profiler); from the repo root:
sbatch -o $TT_BASE/logs/%x-%j.log tt-train/sources/examples/vit/profile_vit.sbatch    # ViT-S/16, batch 128
MODEL=vit-ti/4 BS=128 ARGS="--dataset cifar10" sbatch -o $TT_BASE/logs/%x-%j.log tt-train/sources/examples/vit/profile_vit.sbatch
```

The job times a training step without the profiler, then profiles a few steps under tracy (synthetic data,
the same step as `train_vit.py`) and writes `profiles/<model>-b<batch>.md` (summary by phase, op kind, block
zone and top ops), `.csv` (all op groups) and `.trace.json` (one step, open in https://ui.perfetto.dev).
The raw tracy output (GBs) stays in `$TT_BASE/profiles/<job id>/`.
