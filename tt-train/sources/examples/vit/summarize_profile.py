"""Summarize a profile_vit.py device profile (ops_perf_results_<ts>.csv) as a short markdown report + small CSV.
    python summarize_profile.py <ops_perf_results.csv> --meta meta.json [--timing timing.json] \
        --out-md profiles/vit-s16-b128.md --out-csv profiles/vit-s16-b128.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

PEAK_TFLOPS_HIFI4 = 160.0  # bf16 HiFi4 peak of one Blackhole chip, as tt-train/tools/profiling/add_roofline.py
DTYPE_BYTES = {"BFLOAT16": 2, "FLOAT32": 4, "UINT32": 4, "INT32": 4, "BFLOAT8_B": 1088 / 1024, "BFLOAT4_B": 576 / 1024}
PHASES = [
    ("forward", "dataloader_step_done", "forward_pass_done"),
    ("backward", "forward_pass_done", "backward_pass_done"),
    ("clip grad", "backward_pass_done", "gradient_sync_done"),
    ("optimizer", "gradient_sync_done", "optimizer_step_done"),
]
CATEGORIES = [  # (label, OP CODE regex), first match wins; labels are the OP CODE families
    ("Matmul", r"^Matmul"),
    ("SDPAForward, SDPABackwardQ, SDPABackwardKV", r"^SDPA"),
    ("LayerNormForward, LayerNormBackward", r"^LayerNorm"),
    ("MorehSum", r"^MorehSum"),
    ("Reduce", r"^Reduce"),
    ("NlpCreateHeads, NLPConcatHeads, Concat, Transpose", r"^(NlpCreateHeads|NLPConcatHeads|Concat|Transpose)"),
    ("Unary, UnaryBackward", r"^Unary"),
    ("BinaryNg", r"^BinaryNg"),
    ("AdamW, MorehClipGradNorm*, Typecast", r"^(AdamW|MorehClipGradNorm|Typecast)"),
]


def padded(v) -> int | None:
    """'224[224]' -> 224 (padded size); NaN -> None."""
    if pd.isna(v):
        return None
    m = re.match(r"\s*(\d+)", str(v))
    return int(m.group(1)) if m else None


def shape(r, port: str) -> list[int] | None:
    dims = [padded(r.get(f"{port}_{d}_PAD[LOGICAL]")) for d in "WZYX"]
    return None if any(d is None for d in dims) else dims


def tensor_bytes(r, port: str) -> float:
    s = shape(r, port)
    if s is None:
        return 0.0
    return s[0] * s[1] * s[2] * s[3] * DTYPE_BYTES.get(str(r.get(f"{port}_DATATYPE")), 2)


def flops(r) -> float:
    op = r["OP CODE"]
    a = shape(r, "INPUT_0")
    if a is None:
        return 0.0
    out = shape(r, "OUTPUT_0")
    if op.startswith("Matmul") and out is not None:
        batch, m, n = out[0] * out[1], out[2], out[3]  # output (..., M, N); K from in0 = (..., M, K) or (..., K, M)
        k = a[0] * a[1] * a[2] * a[3] // (batch * m)
        return 2.0 * batch * m * k * n
    bhsd = a[0] * a[1] * a[2] * a[2] * a[3]  # q: (B, H, S, D); S x S scores
    if op.startswith("SDPAForward"):
        return 4.0 * bhsd  # QK^T, PV
    return 0.0


def fmt_shape(r) -> str:
    parts = []
    for port in ("INPUT_0", "INPUT_1"):
        s = shape(r, port)
        if s is not None:
            parts.append("x".join(str(d) for d in s if d != 1) or "1")
    return " · ".join(parts)


def load_steps(csv: Path) -> tuple[pd.DataFrame, int, dict]:
    df = pd.read_csv(csv, low_memory=False)
    for c in ("DEVICE KERNEL DURATION [ns]", "OP TO OP LATENCY [ns]", "CORE COUNT", "AVAILABLE WORKER CORE COUNT"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ident"] = None
    noop = df["OP CODE"] == "ProfilerNoopOperation"
    df.loc[noop, "ident"] = df.loc[noop, "ATTRIBUTES"].str.extract(r"'identifier':\s*'([^']+)'", expand=False)
    comp = df.index[df["ident"] == "compilation_finished"]
    if comp.empty:
        raise SystemExit("no compilation_finished marker: not a profile_vit.py profile")
    df = df.loc[comp[-1] :].reset_index(drop=True)
    df = df[df["DEVICE ID"] == df["DEVICE ID"].dropna().iloc[0]].reset_index(drop=True)
    device = {
        "arch": str(df["DEVICE ARCH"].dropna().iloc[0]),
        "worker_cores": int(df["AVAILABLE WORKER CORE COUNT"].dropna().max()),
    }

    iters = {}
    for i, idt in df["ident"].dropna().items():
        m = re.fullmatch(r"iteration_(\d+)", idt)
        if m:
            iters.setdefault(int(m.group(1)), []).append(i)
    ks = sorted(iters)
    if len(ks) < 2:
        raise SystemExit("need at least two iteration_<k> markers (two profiled steps)")

    parts = []
    for step, (k0, k1) in enumerate(zip(ks, ks[1:])):
        seg = df.loc[iters[k0][-1] + 1 : iters[k1][0] - 1].copy()
        marks = seg["ident"].notna()
        pos = {}
        for i, idt in seg.loc[marks, "ident"].items():
            pos.setdefault(idt, []).append(i)
        seg["phase"] = "before dataloader_step_done"
        for name, a, b in PHASES:
            if a in pos and b in pos:
                seg.loc[(seg.index > pos[a][-1]) & (seg.index < pos[b][0]), "phase"] = name
        seg["step"] = step
        parts.append(seg)
    return pd.concat(parts), len(parts), device


def zone_times(steps: pd.DataFrame) -> pd.DataFrame:
    rec = []
    for _, seg in steps.groupby("step"):
        groups, prev = [], None  # one profiler call emits several marker rows: collapse runs of the same identifier
        for i, idt in seg["ident"].items():
            if pd.notna(idt) and idt == prev:
                groups[-1][2] = i
            elif pd.notna(idt):
                groups.append([idt, i, i])
            prev = idt if pd.notna(idt) else None
        ops = seg[seg["ident"].isna()]
        stacks = {}
        for idt, first, last in groups:
            m = re.match(r"\[(FWD|BWD)\]\s*\[(START|END)\]\s*(.*)", idt)
            if not m:
                continue
            pt, tag, zone = m.groups()
            opening = (tag == "START") if pt == "FWD" else (tag == "END")  # backward runs the graph in reverse
            if opening:
                stacks.setdefault((pt, zone), []).append(last)
            elif stacks.get((pt, zone)):
                a = stacks[(pt, zone)].pop()
                rec.append((zone, pt, ops.loc[(ops.index > a) & (ops.index < first), "ms"].sum()))
    z = pd.DataFrame(rec, columns=["zone", "pass", "ms"])
    return z.pivot_table(index="zone", columns="pass", values="ms", aggfunc="sum", fill_value=0.0)


def chrome_trace(seg: pd.DataFrame, meta: dict) -> dict:
    """One step as a Chrome / Perfetto trace (open in https://ui.perfetto.dev): phases, block zones and every device op.

    The device timeline is rebuilt from the op order: each op starts after the previous one plus its op-to-op gap.
    """
    t, events, marks = 0.0, [], []  # times in us
    for i, r in seg.iterrows():
        t += r["gap_ms"] * 1e3
        if pd.notna(r["ident"]):
            marks.append((i, r["ident"], t))
            t += r["ms"] * 1e3
            continue
        dur = r["ms"] * 1e3
        events.append(
            {
                "name": r["OP CODE"].replace("DeviceOperation", "").replace("Operation", ""),
                "ph": "X",
                "pid": 0,
                "tid": 3,
                "ts": round(t, 3),
                "dur": round(dur, 3),
                "args": {
                    "shapes": r["shapes"],
                    "cores": r["CORE COUNT"],
                    "fidelity": str(r["MATH FIDELITY"]),
                    "gap before (us)": round(r["gap_ms"] * 1e3, 2),
                    "TFLOP/s": round(r["flop"] / r["ms"] / 1e9, 2) if r["ms"] > 0 and r["flop"] > 0 else None,
                    "GB/s (min traffic)": round(r["bytes"] / r["ms"] / 1e6, 1) if r["ms"] > 0 else None,
                },
            }
        )
        t += dur
    first = {}
    for _, idt, ts in marks:
        first.setdefault(idt, ts)
    for name, a, b in PHASES:
        if a in first and b in first:
            events.append(
                {
                    "name": name,
                    "ph": "X",
                    "pid": 0,
                    "tid": 1,
                    "ts": round(first[a], 3),
                    "dur": round(first[b] - first[a], 3),
                }
            )
    groups, prev = [], None  # collapse the repeated rows of one marker call
    for _, idt, ts in marks:
        if idt != prev:
            groups.append((idt, ts))
        prev = idt
    stacks = {}
    for idt, ts in groups:
        m = re.match(r"\[(FWD|BWD)\]\s*\[(START|END)\]\s*(.*)", idt)
        if not m:
            continue
        pt, tag, zone = m.groups()
        if (tag == "START") if pt == "FWD" else (tag == "END"):
            stacks.setdefault((pt, zone), []).append(ts)
        elif stacks.get((pt, zone)):
            t0 = stacks[(pt, zone)].pop()
            events.append(
                {
                    "name": f"{zone} ({pt.lower()})",
                    "ph": "X",
                    "pid": 0,
                    "tid": 2,
                    "ts": round(t0, 3),
                    "dur": round(ts - t0, 3),
                }
            )
    names = {1: "phases", 2: "zones", 3: "device ops"}
    events += [{"name": "thread_name", "ph": "M", "pid": 0, "tid": k, "args": {"name": v}} for k, v in names.items()]
    events.append(
        {
            "name": "process_name",
            "ph": "M",
            "pid": 0,
            "args": {"name": f"{meta['model']} b{meta['batch_size']} device timeline (one step)"},
        }
    )
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def md_table(df: pd.DataFrame, floatfmt: dict[str, str] | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" if df[c].dtype == object else "---:" for c in cols) + "|",
    ]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else format(v, floatfmt.get(c, ".1f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--meta", type=Path, required=True, help="profile_vit.py --meta-json output")
    p.add_argument("--timing", type=Path, help="profile_vit.py --timing-json output")
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--out-trace", type=Path, help="Chrome/Perfetto trace JSON of one profiled step")
    p.add_argument("--top", type=int, default=15, help="rows of the per-op table")
    args = p.parse_args()

    meta = json.loads(args.meta.read_text())
    timing = json.loads(args.timing.read_text()) if args.timing else None
    steps, n_steps, device = load_steps(args.csv)
    is_op = steps["ident"].isna()
    steps["ms"] = steps["DEVICE KERNEL DURATION [ns]"].fillna(0) / 1e6
    steps["gap_ms"] = steps["OP TO OP LATENCY [ns]"].fillna(0) / 1e6
    ops = steps[is_op].copy()
    ops["flop"] = ops.apply(flops, axis=1)
    ops["bytes"] = ops.apply(
        lambda r: sum(tensor_bytes(r, f"INPUT_{i}") for i in range(4)) + tensor_bytes(r, "OUTPUT_0"), axis=1
    )
    ops["category"] = "other"
    for cat, rx in reversed(CATEGORIES):
        ops.loc[ops["OP CODE"].str.match(rx), "category"] = cat
    ops["shapes"] = ops.apply(fmt_shape, axis=1)
    per = 1.0 / n_steps  # everything below is per step

    step_ms = ops["ms"].sum() * per
    compute_phases = ops["phase"] != "before dataloader_step_done"
    gap_ms = ops.loc[compute_phases, "gap_ms"].sum() * per
    step_flop = ops["flop"].sum() * per
    b = meta["batch_size"]

    def stats(g: pd.DataFrame) -> pd.Series:
        ms = g["ms"].sum() * per
        return pd.Series(
            {
                "ms": ms,
                "%": 100 * ms / step_ms,
                "ops": len(g) * per,
                "cores": g["CORE COUNT"].median(),
                "TFLOP/s": g["flop"].sum() / g["ms"].sum() / 1e9 if (g["flop"] > 0).all() else float("nan"),
                "GB/s": g["bytes"].sum() / g["ms"].sum() / 1e6 if g["ms"].sum() > 0 else float("nan"),
            }
        )

    phases = ops.groupby("phase").apply(stats, include_groups=False)
    phases["gaps ms"] = ops.groupby("phase")["gap_ms"].sum() * per
    order = [n for n, _, _ in PHASES] + ["before dataloader_step_done"]
    phases = phases.reindex([o for o in order if o in phases.index]).reset_index()
    cats = ops.groupby("category").apply(stats, include_groups=False).sort_values("ms", ascending=False).reset_index()
    detail = (
        ops.groupby(["phase", "OP CODE", "shapes", "MATH FIDELITY"], dropna=False)
        .apply(stats, include_groups=False)
        .sort_values("ms", ascending=False)
        .reset_index()
    )
    detail["ms/op"] = detail["ms"] / detail["ops"]
    zones = zone_times(steps)
    zones = (zones * per).rename(columns={"FWD": "fwd ms", "BWD": "bwd ms"})
    zones["total ms"] = zones.sum(axis=1)
    zones["%"] = 100 * zones["total ms"] / step_ms
    zones = zones.sort_values("total ms", ascending=False).reset_index()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    detail.round(4).to_csv(args.out_csv, index=False)
    if args.out_trace:
        mid = n_steps // 2
        step_rows = steps[steps["step"] == mid].join(ops[["flop", "bytes", "shapes"]])
        args.out_trace.write_text(json.dumps(chrome_trace(step_rows, meta)))

    cfg = meta["vit_config"]
    lines = [
        f"# Profile: {meta['model']}, batch {b}, {meta['image_size']}px, {meta['master_dtype']} master weights",
        "",
        f"{meta['date']} · git `{meta['git']}` · {device['arch']}, {device['worker_cores']} worker cores · "
        f"{meta['seq_len']} tokens padded to {meta['padded_seq_len']} · attention `{cfg['attention']}`, "
        f"composite LN `{cfg['use_composite_layernorm']}` · {n_steps} profiled steps averaged · "
        "generated by `profile_vit.sbatch`",
        "",
        "One training step = forward, cross-entropy, backward, grad-norm clipping, AdamW (as `train_vit.py`), on "
        "synthetic data.",
        "",
        "## Headline",
        "",
        f"- **Device time: {step_ms:.1f} ms/step** "
        f"plus {gap_ms:.1f} ms of op-to-op gaps (from dataloader_step_done to optimizer_step_done).",
    ]
    if timing:
        wall = timing["ms_per_step"]
        lines.append(
            f"- **Wall clock without profiler: {wall:.1f} ms/step, {b / wall * 1e3:.0f} img/s** "
            f"({timing['steps']} steps after the warm-up steps, timed on the host)."
        )
    lines += [
        f"- Matmul + SDPAForward FLOPs: {step_flop / 1e12:.2f} TFLOP/step → {step_flop / step_ms / 1e9:.1f} TFLOP/s over the "
        f"device time, {100 * step_flop / step_ms / 1e9 / PEAK_TFLOPS_HIFI4:.0f}% of the {PEAK_TFLOPS_HIFI4:.0f} "
        "TFLOP/s bf16 HiFi4 peak.",
        "",
        "## By phase",
        "",
        md_table(phases[["phase", "ms", "%", "ops", "gaps ms"]], {"ops": ".0f"}),
        "",
        "## By kind of op",
        "",
        md_table(cats[["category", "ms", "%", "ops", "cores", "TFLOP/s", "GB/s"]], {"ops": ".0f", "cores": ".0f"}),
        "",
        "## By encoder-block zone (all 12 blocks)",
        "",
        md_table(zones[["zone", "fwd ms", "bwd ms", "total ms", "%"]]),
        "",
        f"## Top {args.top} ops (by phase, op and input shapes)",
        "",
        md_table(
            detail.head(args.top)[
                ["phase", "OP CODE", "shapes", "MATH FIDELITY", "ops", "ms", "%", "ms/op", "cores", "TFLOP/s", "GB/s"]
            ].rename(columns={"OP CODE": "op", "MATH FIDELITY": "fidelity"}),
            {"ops": ".0f", "ms/op": ".3f", "cores": ".0f"},
        ),
        "",
        f"All groups: [`{args.out_csv.name}`]({args.out_csv.name}). Shapes are padded, size-1 dims dropped. "
        "TFLOP/s: FLOPs from padded shapes (Matmul 2·M·K·N, SDPAForward 4·B·H·S²·D) / device time. GB/s: input + "
        "output bytes / device time. `cores`: median CORE COUNT.",
        "",
    ]
    args.out_md.write_text("\n".join(lines))
    print(f"wrote {args.out_md} and {args.out_csv}")


if __name__ == "__main__":
    main()
