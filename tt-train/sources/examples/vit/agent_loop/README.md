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

## The loop

An agent picks one target from the map, makes one small change, and sends it up the ladder.

## The ladder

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

## Build order

- [ ] the map generator
- [ ] the ladder scripts and the control
- [ ] the instructions for the agents
- [ ] start the loop

## Next Steps for me



# Implementation
A short summery to get to know the organisation of this implementation:

1. @step over a function stores it in a table as the baseline,
    and gives its name to a new function that only writes "this step, with these arguments" into a list.

2. @planned over a function runs it once with placeholders to get this list, turns the list into a plan,
  and from then on every call runs the plan entry by entry with the real tensors.

3. @replaces("fc1 gelu") over a class marks it as a change; when the plan is made,
    every place where these steps follow each other becomes one entry that calls the class,
    with the inputs of these steps from outside as arguments.

4. A baseline step goes backward by itself, because its ttml operation holds both directions;
    a change computes with ttnn and so brings its own backward, which the adapter Change registers with ttml.

**How a change gets in.** An agent's change is one new file in `changes/`, and the run gets the list of change files: `python train.py --changes changes/001_fc1_gelu.py ...`. `plan.use_changes` reads the files and checks every claim; no other file is edited. An accepted change is a file that stays in the list, a rejected one is left out. This only works while a change stays inside its own file, so tt-lang is the lowest level an agent may go to. With ttnn calls and tt-lang kernels, everything a change needs is Python in its file: a tt-lang kernel is compiled at run time and belongs to this change only. An edit of the C++ below (a ttnn kernel, ttml) would need a rebuild of tt-metal, could not be switched on and off with `--changes`, would change every step that uses this code and not only the claimed one, and two agents could not work at the same time because they share one build.
