# Agent loop setup

This directory is for the agent loop that improves the performance of the training described in [Beyer et al. 2022](https://arxiv.org/abs/2205.01580) on Tenstorrent hardware.

Status of this file: plan, 2026-12-09. Nothing of the loop is built yet.

## Goal

Make the ViT-S/16 ImageNet-1k training faster. The recipe is fixed; only the training speed changes.

| Fixed | Value |
|---|---|
| Model | ViT-S/16: dim 384, 12 blocks, 6 heads, ~22M parameters |
| Input | 224x224x3 images, the paper's preprocessing; 196 patch tokens, padded to 224 |
| Global batch | 1024 = 128 images per chip and micro-batch, 8 micro-batches per step |
| Length | 90 epochs = 111,420 steps (1238 steps per epoch, 1,268,355 training images) |
| Target | 76.5% top-1 after 90 epochs (paper, Table 1). The paper needs 6 h 30 min on a TPUv3-8. |

The recipe and its known differences from the paper's code are in [../README.md](../README.md).

## Files

| File | What |
|---|---|
| `Beyer et al. 2022.pdf` | the paper the training follows |
| `Research_at_AI_Speed.pdf` | the talk the loop follows (John Langford); the ladder below is slide 51 |
| `Screenshot 2026-12-09 at 10.03.20.png` | slide 51 |

![Slide 51: handling change stress](Screenshot%202026-12-09%20at%2010.03.20.png)

## Hardware

Each number names where it comes from. "Measured" means read from the device or from Slurm on the given date.

### Galaxy node

| What | Value | Source |
|---|---|---|
| Nodes | `jrc0950` (in use), `jrc0951` (Slurm state `inval`) | `sinfo -p eval-ttbh`, 2026-12-09 |
| Chips per node | 32 Blackhole, board type `ubb_blackhole` | Slurm `gres=gpu:32`; device open log |
| Host CPU | 1 x AMD EPYC 9354P: 32 cores, 64 threads, 256 MiB L3. All 32 chips share it. | `lscpu` on jrc0950, 2026-12-09 |
| Host memory | 575,700 MB | Slurm `RealMemory` |
| Software | Rocky Linux 10.2, firmware bundle 19.17.1, kernel driver (KMD) 2.12.0 | device open log, 2026-12-09 |

### One Blackhole chip

| What | Value | Source |
|---|---|---|
| Clock | 1350 MHz | header of the profiler device log, chip 25, 2026-12-01 |
| Tensix cores | 140 (14 x 10), on a 17 x 12 network grid | `tt_metal/soc_descriptors/blackhole_140_arch.yaml` |
| Cores usable for compute | 120 (12 x 10) | measured, one-chip run, 2026-12-01 (chip 25) and 2026-12-09 |
| Processors per Tensix core | 5 RISC-V: BRISC and NCRISC move data, TRISC0-2 compute | columns of the profiler report |
| SRAM (L1) per Tensix core | 1,572,864 B = 1.5 MiB; 180 MiB over 120 cores | soc descriptor, `worker_l1_size` |
| DRAM per chip | 8 channels x 4,278,190,080 B = 34,225,520,640 B (31.9 GiB) | soc descriptor, `dram_view_size`; device reports a DRAM grid of 8 x 1 |
| Ethernet cores | 14, with 512 KiB SRAM each | soc descriptor |

Notes on the compute cores:

- The descriptor of a full chip (`tt_metal/core_descriptors/blackhole_140_arch.yaml`, `unharvested`) gives 130 compute
  cores and 10 dispatch cores. The measured 120 matches its `1xharvested` entry (one column less). This is an
  inference; only two chips were checked, not all 32.
- Runs on several chips may reserve further cores for the chip-to-chip fabric. The compute grid of the 8-chip run is not
  measured yet.

Not known yet, needed for the roofline: peak compute rate of one core, bandwidth of the on-chip network, DRAM bandwidth,
Ethernet link rate between chips, host-to-chip (PCIe) rate.

## Baseline speed

All on jrc0950, ViT-S/16 recipe, from [../README.md](../README.md).

| Configuration | img/s | 90 epochs | Limit |
|---|---|---|---|
| 1 chip, 8 x 128 accumulation (earlier input pipeline) | 544 | ~58 h (39 min per epoch) | device |
| 8 chips, loading on the Galaxy host (2026-12-07) | 3328 | ~9.5 h | loader (32% data wait) |
| 8 chips, loading on a JURECA CPU node (2026-12-07) | 4105 | ~7.7 h | device (0% data wait) |

- 8 chips with remote loading run at 513 img/s per chip, 94% of the one-chip speed.
- The 8-chip numbers are means over a 400-step run. The 90-epoch times are extrapolated.
- No full 90-epoch run is documented yet, so our accuracy against the 76.5% target is unknown.

## The two documents

1. **The map**: generated from the code and the profiler, never edited by hand. It shows where the time goes.
   - time budget of one training step
   - every mathematical operation, forward and backward, with shapes
   - every hardware operation, linked to its mathematical operations (none = data movement only)
   - per hardware operation:
     - core level: is the compute kernel waiting for data, or are the read/write kernels waiting for compute?
     - chip level: is the data in SRAM or DRAM, how many cores are used
     - host-chip connection: how much data is transferred
     - FLOPs, bytes, roofline
2. **The status**: written by the user and the agents. What was tried, accepted, rejected, and what is open.

The map is where ideas come from. It does not decide what is accepted; the ladder does.

## The loop

An agent picks one target from the map, makes one small change, and sends it up the ladder.

## The ladder

Each stage costs more than the one before. An idea that fails a stage is rejected there. Every stage compares against
the control: the current accepted code, run in the same job on the same chips.

| Stage | Chips | Test |
|---|---|---|
| Gate | 1 | Same outputs and gradients as the control, within bf16 tolerance |
| Screen | 1 | One operation or one step; device kernel time from the profiler |
| Confirm | 1 | Full 1024-image steps (8 x 128), steady state; control and candidate back to back |
| Real training | 8 | A fixed stretch of the recipe with ImageNet loading, eval and checkpoints |
| Proofing run | 8 | 90 epochs with all survivors together. Accept if it reaches the target accuracy and beats the time of the previous proofing run. |

- One chip first: the chip is the limit on one chip, and each chip of the 8-chip run does the same 128-image
  micro-batch. More ideas can run in parallel.
- The 8-chip stages use remote loading, so that the loader does not hide a gain.
- A gain usually shrinks from stage to stage, because each stage includes more of the system that the idea did not
  touch.

## Roles

The user decides, designs the tests and reviews. Agents do not change the tests or the control.

## Build order

- [ ] the map generator
- [ ] the ladder scripts and the control
- [ ] the instructions for the agents
- [ ] start the loop

## What the profiler gives today

Checked on the report of one existing profile run (ViT-Tiny on CIFAR-10, chip 25, 2026-12-01,
`$TT_BASE/runs/vit-profile-15947740`). It has 4496 operation rows.

| Filled | Empty |
|---|---|
| operation name, kernel source files, program cache hit | time the compute kernel waits on its buffers (`DEVICE COMPUTE CB WAIT FRONT`, `CB RESERVE BACK`) |
| cores used, cores available | kernel time per core (min, max, average) |
| host time and device kernel time per operation | utilization of the on-chip network, DRAM and Ethernet |
| kernel time per processor (BRISC, NCRISC, TRISC0-2) | dispatch times |
| shape, data type and memory (DRAM or SRAM) of every input and output | performance model (`PM ...` columns hold placeholders) |

So the core-level question (who waits on whom) is not answered by the default report.

## Open points

- How to get the core-level wait times: a profiler option, or our own instrumentation.
- The hardware constants for the roofline (see Hardware).
- Builds: this clone's active build (`build_Release`, 2026-11-30) has the profiler compiled in, although
  `jureca/build.sbatch` passes `--disable-profiler`. `build_Release.noprofiler` is from 2026-11-23. Which build the
  speed stages use, and what the compiled-in profiler costs when it is off, is not decided or measured.
- Size of a profile: the raw logs of the run above are about 2.4 GB for a short ViT-Tiny run.
- The accuracy threshold of the proofing run, and how often a proofing run is worth 8 chips for ~8 hours.
- A new one-chip baseline with the current input pipeline (the 544 img/s is from an earlier one).
