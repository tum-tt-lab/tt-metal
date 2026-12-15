"""The plan: how the steps of the page are run, and how a change file replaces some of them.

A step is one named call in the code of the page, such as linear("fc1", X, p.fc1) in model.py. Its name is the name
at the right of the equation in math_draft.md, and it is the row of the map (agent_info.md).

    @step                   marks the baseline of a kind of step: the function that runs if no change claims the step.
    @replaces("fc1 gelu")   marks a class in a change file. It claims every place where these steps follow each other,
                            and brings its own forward and backward for them. Where no gradient flows (upload,
                            mixup and rho, which come before the first parameter, and the update steps mean, clip
                            and adamw) only its forward is used.
    @planned                marks a function that is built from steps (objective, predict, update).

When a planned function is called, its steps are first only listed (part 1). Then every run of steps that a change
claims becomes one entry, and every other step an entry of its own (part 2). Then the entries are run on the chips
(part 3). The code of the page does not change when a change file is added.
"""

import functools
import inspect
import runpy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import ttml
import ttnn
from ttml.common.profiler_utils import profiler_marker, profiler_marker_end, profiler_marker_start

from theta import Bundle

BASELINE = {}  # kind of step -> its baseline function; filled by @step
PLANNED = []  # the planned functions; filled by @planned
CLAIMS = []  # (step names, change class, file name); filled by use_changes
PLANS = {}  # the plans made so far
ZONES = False  # True: a profiler zone around every entry, named by its label (the times of the map)
values = {}  # the values of the last run of each planned function by name: values["objective"]["cls#0"] is the logits


# ----------------------------------------------------------------------------------------- 1. list the steps
class Value:
    """The result of a step while the steps are listed, such as fc1#3 (fc1 in block 3). Not a tensor."""

    def __init__(self, name):
        self.name = name


@dataclass
class Step:
    name: str  # "fc1"
    kind: str  # "linear"
    args: tuple  # Values, parameter bundles and constants
    out: Value


_listing = None  # the list of steps while a planned function is listed


def step(baseline):
    BASELINE[baseline.__name__] = baseline

    @functools.wraps(baseline)
    def call(name, *args):
        if _listing is None:
            raise RuntimeError(f'step "{name}" was called outside a @planned function')
        out = Value(f"{name}#{sum(s.name == name for s in _listing)}")
        _listing.append(Step(name, baseline.__name__, args, out))
        return out

    return call


def list_steps(fn, theta):
    """Calls fn once. theta is the real one (the list needs its blocks and bundles). Every other argument is a
    Value with the name of the argument, so the list does not depend on the data."""
    global _listing
    _listing = []
    try:
        output = fn(*[theta if name == "theta" else Value(name) for name in inspect.signature(fn).parameters])
        return _listing, output
    finally:
        _listing = None


# ----------------------------------------------------------------------------------------- 2. make the plan
@dataclass
class Entry:
    label: str  # "fc1+gelu#3": the row of the map
    run: object  # the baseline function, or the change class
    origin: str  # "baseline", or the change file
    args: list  # what the entry needs from outside
    outs: list  # the Values it makes that are used after it


def replaces(*runs):
    def mark(change):
        change.claims = [run.split() for run in runs]
        return change

    return mark


def use_changes(paths, theta):
    """Reads the change files. A later file wins where two files claim the same step."""
    for path in paths:
        for change in runpy.run_path(str(path)).values():
            for run in getattr(change, "claims", ()) if isinstance(change, type) else ():  # the marked classes
                CLAIMS.append((run, change, f"{Path(path).name}:{change.__name__}"))
    PLANS.clear()
    names = [[s.name for s in list_steps(fn, theta)[0]] for fn in PLANNED]
    for run, _, origin in CLAIMS:
        if not any(places(run, ns) for ns in names):
            known = sorted({name for ns in names for name in ns})
            raise ValueError(f'{origin}: "{" ".join(run)}" is nowhere a run of neighbouring steps. Steps: {known}')


def places(run, names):
    """Every index where the step names of run follow each other in names."""
    return [i for i in range(len(names) - len(run) + 1) if names[i : i + len(run)] == run]


def make_plan(steps, output):
    names = [s.name for s in steps]
    owner = {}  # index of a step -> (first, last + 1, change class, file name) of the claim that takes it
    for run, change, origin in reversed(CLAIMS):  # the newest change first
        for i in places(run, names):
            j = i + len(run)
            if not any(k in owner for k in range(i, j)):
                owner.update({k: (i, j, change, origin) for k in range(i, j)})
    plan, i = [], 0
    while i < len(steps):
        if i in owner:
            _, j, change, origin = owner[i]
            plan.append(change_entry(steps, i, j, change, origin, output))
        else:
            j = i + 1
            plan.append(
                Entry(label(steps[i:j]), BASELINE[steps[i].kind], "baseline", list(steps[i].args), [steps[i].out])
            )
        i = j
    return plan


def change_entry(steps, i, j, change, origin, output):
    """The entry for the steps i to j - 1. Its arguments are what these steps take from outside, in the order of
    first use. Its results are what they make and a later step uses."""
    inside = [s.out for s in steps[i:j]]
    args = []
    for s in steps[i:j]:
        for a in s.args:
            if not any(a is v for v in inside) and not (isinstance(a, Value) and any(a is b for b in args)):
                args.append(a)
    later = [a for s in steps[j:] for a in s.args] + [output]
    outs = [v for v in inside if any(v is a for a in later)]
    wanted = len(inspect.signature(change.forward).parameters) - 1  # without ctx
    if wanted != len(args):
        raise ValueError(f"{origin}: forward takes {wanted} arguments after ctx, but {label(steps[i:j])} gets "
                         f"{len(args)}: {[getattr(a, 'name', a) for a in args]}")  # fmt: skip
    return Entry(label(steps[i:j]), change, origin, args, outs)


def label(steps):
    return "+".join(s.name for s in steps) + "#" + steps[0].out.name.split("#")[1]


# ----------------------------------------------------------------------------------------- 3. run the plan
def planned(fn):
    @functools.wraps(fn)
    def run(*args):
        given = dict(zip(inspect.signature(fn).parameters, args))
        key = (fn.__name__, id(given.get("theta")))
        if key not in PLANS:
            steps, output = list_steps(fn, given.get("theta"))
            PLANS[key] = make_plan(steps, output), output, given.get("theta")  # theta is kept: its id stays its own
        plan, output, _ = PLANS[key]
        mine = values[fn.__name__] = dict(given)  # kept until fn runs again, for the log
        for e in plan:
            outs = run_entry(e, [mine[a.name] if isinstance(a, Value) else a for a in e.args])
            mine.update(zip([v.name for v in e.outs], outs))
        return mine[output.name]

    PLANNED.append(fn)
    return run


def run_entry(e, args):
    try:
        if ZONES:
            args = zone_start(e.label, args)
        if e.origin == "baseline":
            outs = e.run(*args)
        elif any(t.get_requires_grad() for t in tensors(args)):  # a gradient flows through this entry
            if not hasattr(e.run, "backward"):
                raise RuntimeError("a gradient flows through these steps, so the change needs a backward")
            outs = Change.apply(e.run, args, *tensors(args))
        else:  # no gradient flows (before the first parameter, the update): only the forward of the change runs
            outs = without_gradient(e.run.forward(SimpleNamespace(), *args))
        outs = outs if isinstance(outs, tuple) else (outs,)
        if ZONES:
            outs = zone_end(e.label, outs)
    except Exception as error:
        raise RuntimeError(f"{e.label} ({e.origin}): {error}") from error
    if len(outs) != len(e.outs):
        raise RuntimeError(f"{e.label} ({e.origin}) returned {len(outs)} values, not {[v.name for v in e.outs]}")
    return outs


class Change(ttml.autograd.Function):
    """Runs the forward and backward of a change file as one ttml operation. ttml sees only tensors that are passed
    one by one as the inputs of an operation, so the tensors inside the bundles are passed again, flat."""

    @staticmethod
    def forward(ctx, change, args, *flat):
        ctx._change, ctx._args = change, args  # for backward below; the change file must not use these two names
        outs = change.forward(ctx, *args)
        if any(is_tensor(o) for o in (outs if isinstance(outs, tuple) else (outs,))):
            raise RuntimeError("forward returned a ttml tensor. It must compute with ttnn on .get_value() and return "
                               "ttnn tensors, or ttml ignores the backward of the change")  # fmt: skip
        return outs

    @staticmethod
    def backward(ctx, *grads):
        """The change returns one gradient per argument (for a bundle a dict such as {"W": ..., "b": ...});
        ttml wants one per tensor of flat."""
        per_argument = ctx._change.backward(ctx, *grads)
        per_argument = per_argument if isinstance(per_argument, tuple) else (per_argument,)
        out = []
        for a, g in zip(ctx._args, per_argument):
            if is_tensor(a):
                out.append(g)
            if isinstance(a, Bundle):
                out += [None if g is None else g.get(field) for field, _ in a.items()]
        return tuple(out)


def without_gradient(outs):
    """The ttnn tensors among the results as ttml tensors without a gradient; every other result as it is."""
    outs = outs if isinstance(outs, tuple) else (outs,)
    return tuple(ttml.autograd.Tensor(o, False) if isinstance(o, ttnn.Tensor) else o for o in outs)


def is_tensor(x):
    return hasattr(x, "get_requires_grad")  # a ttml tensor; a ttnn tensor or a number is not


def tensors(args):
    """The ttml tensors among the arguments, with the bundles opened."""
    out = []
    for a in args:
        out += [a] if is_tensor(a) else [t for _, t in a.items()] if isinstance(a, Bundle) else []
    return out


def zone_start(label, args):
    """Marks the start of the zone on every tensor that goes in. In the backward pass the same marks end the zone."""
    if not tensors(args):
        profiler_marker(None, f"[FWD] [START] {label}")
    return [profiler_marker_start(a, label) if is_tensor(a)
            else Bundle(a.name, **{f: profiler_marker_start(t, label) for f, t in a.items()}) if isinstance(a, Bundle)
            else a for a in args]  # fmt: skip


def zone_end(label, outs):
    if not any(is_tensor(o) for o in outs):
        profiler_marker(None, f"[FWD] [END] {label}")
    return tuple(profiler_marker_end(o, label) if is_tensor(o) else o for o in outs)
