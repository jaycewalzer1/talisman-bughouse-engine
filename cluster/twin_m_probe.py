#!/usr/bin/env python3
"""Strength plan P0, rank 13 (docs/strength_plan_2026-11-28.md): ms per searched node of an UNTRAINED twin-m against
the twin-s it13 widened, both in the wave 2 TensorRT build, so the plan can decide whether a bigger trunk is nearly
free (the plan's bar: twin-m at most 1.2x twin-s's ms/node). Run by cluster/twin_m_probe.sbatch; two steps, two envs:

    third_party/wave2-hivemind/.venv/bin/python cluster/twin_m_probe.py make --out DIR [--like CKPT] [--size twin-m]
    .venv/bin/python cluster/twin_m_probe.py measure --models DIR/twin-m.onnx BASE.onnx --out DIR/probe.json

make (the fork's torch + hivemind): a twin-m with random weights (seed 0) and the variant of --like (default the wide
it13 checkpoint artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt: same planes, heads and block design, only the
size differs), saved as DIR/<size>.pt and exported with hivemind.distill.train.export (FP16, the engine's outputs) to
DIR/<size>.onnx; DIR/<size>.json records its size, variant and parameter counts. Weights do not change a node's cost,
so an untrained net measures what a trained one would.
measure (the main repo's .venv, arena): for each model in turn, arena.pool.measure_upstream_arm on the wave 2 binary
(arena.players.upstream.WAVE2_BINARY, build-ninja: TensorRT on PACE) with the wave 2 flags at their arena values,
--warm-ms of search first (3000: a cold first arm reads ~20% slow, docs/speed_gap.md) and --repeats searches of
--nodes nodes; then the ratio of each model to the last one (the base) and whether the first is within --bar (1.2).
Writes --out (JSON) and prints it. Standard library plus the fork (make) or arena (measure).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
LIKE = os.path.join(W2, "artifacts", "distill", "twin-s-clock-wide", "twin-s-clock-wide.pt")
BAR = 1.2


def make(out: str, like: str = LIKE, size: str = "twin-m", seed: int = 0) -> dict:
    import torch

    from hivemind.architectures.twin_board import TWIN_BOARD_SIZES, get_twin_board_model
    from hivemind.distill.train import export

    if size not in TWIN_BOARD_SIZES:
        raise SystemExit(f"unknown size {size!r} (one of {', '.join(TWIN_BOARD_SIZES)})")
    source = torch.load(like, map_location="cpu")
    variant = dict(source.get("variant") or {})
    torch.manual_seed(seed)
    model = get_twin_board_model(size, **variant)
    os.makedirs(out, exist_ok=True)
    pt = os.path.join(out, f"{size}.pt")
    torch.save({"model": model.state_dict(), "size": size, "variant": variant, "untrained": True, "seed": seed,
                "like": os.path.abspath(like)}, pt)
    onnx = os.path.join(out, f"{size}.onnx")
    from pathlib import Path
    export(Path(out), size, checkpoint_name=f"{size}.pt", path=onnx)
    like_model = get_twin_board_model(source["size"], **variant)
    record = {"size": size, "variant": variant, "seed": seed, "like": os.path.abspath(like), "like_size": source["size"],
              "parameters": sum(p.numel() for p in model.parameters()),
              "like_parameters": sum(p.numel() for p in like_model.parameters()),
              "files": {"pt": pt, "onnx": onnx}, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(out, f"{size}.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps(record))
    return record


def ratios(ms: list[float], bar: float = BAR) -> dict:
    """Each model's ms/node over the last one's, and whether the first is within the bar."""
    base = ms[-1]
    r = [round(x / base, 4) if base else None for x in ms]
    return {"ratio_to_base": r, "bar": bar, "within_bar": None if r[0] is None else r[0] <= bar}


def measure(models: list[str], out: str, nodes: int = 800, repeats: int = 10, warm_ms: int = 3000,
            binary: str | None = None, bar: float = BAR, measure_arm=None) -> dict:
    sys.path.insert(0, REPO)
    if measure_arm is None:
        from arena.pool import measure_upstream_arm as measure_arm
    from arena.players.upstream import WAVE2_BINARY

    binary = binary or WAVE2_BINARY
    records = [measure_arm(binary, os.path.abspath(m), nodes=nodes, repeats=repeats, wave2={}, warm_ms=warm_ms)
               for m in models]
    report = {"binary": binary, "nodes": nodes, "repeats": repeats, "warm_ms": warm_ms, "models": models,
              "ms_per_node": [r["ms_per_node"] for r in records], "records": records,
              **ratios([r["ms_per_node"] for r in records], bar),
              "host": os.uname().nodename, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="an untrained network of --size, exported")
    m.add_argument("--out", required=True)
    m.add_argument("--like", default=LIKE)
    m.add_argument("--size", default="twin-m")
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("measure", help="ms/node of each model in the wave 2 build; the last is the base")
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--nodes", type=int, default=800)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--warm-ms", type=int, default=3000)
    s.add_argument("--binary", default=None)
    s.add_argument("--bar", type=float, default=BAR)
    args = ap.parse_args(argv)
    if args.command == "make":
        make(args.out, args.like, args.size, args.seed)
    else:
        if len(args.models) < 2:
            ap.error("--models needs the probed model(s) and the base last")
        measure(args.models, args.out, args.nodes, args.repeats, args.warm_ms, args.binary, args.bar)
    return 0


if __name__ == "__main__":
    sys.exit(main())
