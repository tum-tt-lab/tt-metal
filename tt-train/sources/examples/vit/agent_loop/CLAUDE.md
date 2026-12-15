# Notes for Claude: the ViT agent loop

The user reads and controls this file. Claude shows every change to it in the chat first and writes it only after a yes.

Read `README.md` first. It describes the goal, the map, the loop, the `changes/` folder, the current baseline, the ladder and the roles. This file holds only what is not there. A new fact or rule about the project goes into one of these two files, not into Claude's memory.

## Why the folder is built this way

A final report is to be written from it: this is the formula, these operations implemented it at first, they changed in this way, and now the step is this much faster.

## What to trust

- `math_draft.md` is written by the user. Its numbers come from the user.
- The Python files are written by Claude and semi-reviewed by the user.
- `agent_info.md` is to be written by a deterministic script, with no agent involved.
- Numbers anywhere else (`README.md`, `agent_info.md`, code comments, logs, Claude's memory) may have been written by an agent. Do not present them as the user's or as verified. Say where a number comes from, and check it against the code or a run before relying on it.

## Rules for Claude

- `math_draft.md` dictates the code, never the other way round. If a computation must change, the page changes first. The page never says "the code does X".
- The original steps must give the same result on the chip as the old training code (`../train_vit.py` and `ttml/models/vit`). Claude deviates only where the page asks for it, keeps the deviation small, and names it to the user. Simplifications are the work of the agents in the loop.
- The loop does not change the micro-batch size B or the loader on CPUs.
