# Agent loop setup

This directory is for the agent loop that improves the performance of the training described in [Beyer et al. 2022](https://arxiv.org/abs/2205.01580) on Tenstorrent hardware.

## Files

| File | What |
|---|---|
| `Beyer et al. 2022.pdf` | the paper the training follows |
| `Too big for git. Link: (https://hunch.net/~jl/Research_at_AI_Speed.pdf)` | the talk the loop follows (John Langford); the ladder below is slide 51 |
| `Screenshot 2026-12-09 at 10.03.20.png` | slide 51 |

![Slide 51: handling change stress](Screenshot%202026-12-09%20at%2010.03.20.png)

## Goal

Make the ViT-S/16 training of Beyer et al. faster on the Galaxy box with Blackhole chips. The recipe stays fixed (batch 1024, 224x224x3 images, the paper's preprocessing); only the training speed changes.

The baseline is done: several 90-epoch runs reached the paper's 76% target.

## The two documents

1. **The map**: generated from measurements (one profiled step on 1 chip, timing on 8 chips), never edited by hand. It has two levels:
   - **Overview** (for us, one page):
     - Measured on one chip (PR 12):
       - time of one step and images per second
       - time per phase: forward, backward, gradient clipping, optimizer
       - time per kind of operation (matmul, attention, layer norm, ...): ms, %, cores used
       - per kind: reached FLOP/s and GB/s against the measured peak of the chip
     - Measured on 8 chips:
       - Sync cost: Timing without profiler vs 1 chip timing.
       - Cost of waiting for data.
     - The math of one step for the rest of the document to reference
   - **Detail** (for the agents, one row per hardware operation):
     - every hardware operation, linked to its mathematical operations (none = data movement only)
     - per hardware operation:
       - core level: are the read/write kernels waiting for compute, or is the compute kernel waiting for the circular buffers? (to be checked)
       - chip level: is the data in SRAM or DRAM, how many cores are used
       - host-chip connection: how much data is transferred
       - FLOPs, bytes, roofline
   - The peaks come from our own measurement on the chip, not from the datasheet.
2. **The status**: written by the user and the agents. What was tried, accepted, rejected, and what is open.

Currently, we have the draft of the map with the two levels in agent_info.md
We have the math, the code is build on in math_draft.md

## The map

We profile one update of an 8-chip run and take one of the chips (the slowest by default, or a fixed one by setting), and the markers from `plan.py` tell the script `make_map.py` which step of `math_draft.md` each operation belongs to, forward or backward. For each step and direction, the script then adds up the times and bytes of its operations, takes the FLOPs from `flops.py`, compares the speed with the roofline, and writes one row into the map with the details of its operations listed below it.

(TODO: So far, `make_map.py` only does the first sentence, tested on a simulated profile. The second sentence and the script that runs the profile are still missing.)

## The loop

The loop runs in rounds:

1. Start. All agents start at the same time, from the same baseline and the same map.
2. Work. Each agent picks one target from the map, makes one small change and sends it up the ladder. The baseline stays the same during the whole round.
3. Merge. After the real training, the changes that passed are put together. If two of them claim the same step, only the faster one is used. The proofing run tests them together. If it fails, they are split into halves and run again until the bad change is found. (TODO: The exact rules. Eg. math fidelity changes should maybe be isolated)
4. New baseline. The merged changes are added to changes/accepted.txt, a new map is made, and the next round starts.

**Steps.** The code is written as the steps of `math_draft.md`. Every equation with a name at its right is one step, and the code calls it by this name, for example `linear("fc1", X, p.fc1)`. `@step` over a function marks it as the original code of a step. A function with `@planned` over it (the objective, the update, the evaluation) is built from steps. At its first call the steps are not computed, only listed in their order. This list becomes the plan, and from then on every call runs the plan entry by entry with the real tensors.

**Changes.** An agent does not edit this code. Its change is one new file in `changes/` with one class. `@replaces("fc1 gelu")` over the class claims these steps: at every place of the plan where they follow each other, they become one entry that runs the class. So a change can replace one step or fuse several neighbouring steps.

The class has a `forward` and a `backward`. `forward` gets what the claimed steps take from outside and returns their result. `backward` gets the gradient of this result and returns one gradient for each argument of `forward`. ttml records the class like one of its own operations, so it calls `backward` at the right time with the right gradient. A step that no gradient flows through, such as upload or adamw, needs only a `forward`.

Example: the MLP of a block starts with two steps, (9) and then (12).

```python
U = gelu("gelu", linear("fc1", X, p.fc1))
```

`changes/001_fc1_gelu.py` computes both in one operation:

```python
@replaces("fc1 gelu")
class Fc1Gelu:
    def forward(ctx, X, p):   # from outside: X and the parameters p of fc1
        ...                   # returns U
    def backward(ctx, dU):    # the gradient of U
        ...                   # returns the gradients of X and of p
```

**The baseline.** `changes/accepted.txt` lists the accepted change files, the oldest first. The steps of the page together with these files are the current baseline: every run uses them, and the map is made from them. A trial is a run with one more file as the newest: `python train.py --changes changes/001_fc1_gelu.py`. At the end of a round, the names of the merged changes are added to the list.

If two files claim the same step, the newest file goes first. An older file gets a place only if all its steps are still free there. A step that no file gets runs its original code. Every run prints the result at its start, here for the 12 blocks:

```
  ln2        12 x  steps.py:layernorm
  fc1+gelu   12 x  001_fc1_gelu.py:Fc1Gelu
  fc2        12 x  steps.py:linear
```

**Why one Python file.** A change computes with ttnn calls and tt-lang kernels, so everything it needs is in its file. An edit of the C++ below would need a rebuild of tt-metal, could not be switched on and off per run, and two agents could not work at the same time.


**What is purposely not explored by the loop:** Every chip runs the whole model, and $B = 128$ is fixed. Splitting the model over several chips was considered (December 2026): ttml does not support it well, and most of the expected gain, keeping data in SRAM, can also be had on one chip. This is an estimate, not a measurement. A smaller $B$ is worth testing once most steps compute in slices of a similar size.

## The ladder

This is just a suggestion. The real ladder still has to be made through what works and what doesn't.

| Stage | Chips | Test |
|---|---|---|
| Gate | 1 | Same outputs and gradients as the control, within bf16 tolerance |
| Screen | 1 | One operation or one step, device kernel time |
| Confirm | 1 | Full 1024-image steps (128 x 8 accumulation), control run back to back |
| Real training | 8 | A fixed stretch with ImageNet loading, eval and checkpoints |
| Proofing run | 8 | 90 epochs with all survivors together; must reach the paper's accuracy and beat the previous time |

Every agent first works on one chip, so that more ideas can run in parallel. Several chips come in the later stages.

## Roles

The user decides, designs the tests and reviews. Agents do not change the tests.


## Next Steps for me
