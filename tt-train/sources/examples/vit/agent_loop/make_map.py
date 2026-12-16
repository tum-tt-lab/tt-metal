"""Makes the map (README.md) from the profile of a run with plan.ZONES = True.

So far it only reads the profile and assigns every operation to its step. Adding up the steps and writing the map are
still to be done."""

import csv
import re
from pathlib import Path

MARKER = re.compile(r"'identifier': '\[(FWD|BWD)\] \[(START|END)\] (.+)#(\d+)'")


def read_profile(path, chip="slowest"):
    """The operations of one chip in the order they ran, each with its step, direction and call.

    chip is "slowest" or the number of a chip as the profile names it, for example "0"."""
    chips = {}
    with Path(path).open() as file:
        for row in csv.DictReader(file):
            chips.setdefault(row["DEVICE ID"], []).append(row)
    chips = {name: assign_steps(rows) for name, rows in chips.items()}
    if chip == "slowest":
        chip = max(chips, key=lambda name: working_time(chips[name]))
    return chips[chip]


def assign_steps(rows):
    """plan.py puts markers around every entry of the plan. An operation belongs to the last marker before it. Only
    after the end of a forward it belongs to no step, until the next marker. The backward pass runs in reverse: it
    enters a step at its END and leaves it at its START. An operation after this START sums the gradients that arrive
    at an input of the step, so it still belongs to the step."""
    operations, step, direction, call = [], None, None, None
    for row in rows:
        if row["OP CODE"] != "ProfilerNoopOperation":
            operations.append({**row, "step": step, "direction": direction, "call": call})
            continue
        marker = MARKER.search(row["ATTRIBUTES"])
        step = direction = call = None
        if marker and marker.group(1, 2) != ("FWD", "END"):
            direction = {"FWD": "forward", "BWD": "backward"}[marker[1]]
            step, call = marker[3], int(marker[4])
    return operations


def working_time(operations):
    """The time of all operations in ns, without the step mean: there the fast chips wait for the slow ones, so with it
    all chips would take about the same time."""
    without_mean = [o for o in operations if "mean" not in (o["step"] or "").split("+")]
    return sum(float(o["DEVICE KERNEL DURATION [ns]"] or 0) for o in without_mean)
