"""Does this machine's Hivemind build read positions the same way as the reference build?

    python cluster/engine_parity.py record runs/<run>/game_*.jsonl   # on the reference machine
    python cluster/engine_parity.py check                            # on the new machine

Each position gets a minimal search with settings that make it nearly repeatable (the default batch of 8 makes
the eval depend on thread timing). The reference keeps only positions that came back identical every time, and a
check takes the median of several searches, so results can be compared across builds. FP16 and FP32 differ slightly,
so evals only have to agree within --tolerance. Even so, 1 or 2 positions in 200 still jump between identical runs on
one machine, so up to --max-outliers may miss it; a build that really differs misses on many. A pass writes
runs/cluster/parity_passed, which cluster/bench.sbatch requires.

    python cluster/engine_parity.py compare --model it13.onnx --binary A --binary B [--binary C] --out DIR

compares builds with each other instead (cluster/build_check.sbatch CHECK=parity): every binary reads the same
positions (the reference file's game positions, then random ones from tools.upstream_check) through its UCI
`policy` command (raw network output: value, WDL, every move prior; no search, so the search-worker count cannot
matter) at default options, each on its own copy of the model (its own TensorRT plan, never another job's). Each
binary after the first is compared with the first: bit-exact means the same printed numbers and move sets on every
position. Exit 0 when every pair is within --tol (0: bit-exact); DIR/parity.json has the counts and the worst rows.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from arena.players.hivemind import HivemindProcess  # noqa: E402

REFERENCE = os.path.join(os.path.dirname(__file__), "engine_parity_ref.json")
PASSED = os.path.join("runs", "cluster", "parity_passed")
REPEATABLE = {"BatchSize": 1, "MateProbe": "false", "CertifySelectedMove": "false"}
REPEATS = 3


def positions_from_games(paths: list[str], seed: int) -> list[dict]:
    """Every position in the games, shuffled, with the team to move on board A (so the engine has a move to make)."""
    found = []
    for path in paths:
        with open(path) as f:
            events = [json.loads(line) for line in f]
        fens = dict(events[0]["fens"])
        for e in events:
            if e["type"] == "move":
                fens[e["board"]] = e["fen"]
                found.append({"fens": dict(fens), "team": "T1" if fens["A"].split()[1] == "w" else "T2"})
    random.Random(seed).shuffle(found)
    return found


def evaluations(process: HivemindProcess, p: dict) -> list[float] | None:
    """The eval from each of REPEATS searches, or None for a position with nothing to search (the game is over)."""
    qs = [process.search(p["fens"]["A"], p["fens"]["B"], team=p["team"], nodes=1).q for _ in range(REPEATS)]
    return None if None in qs else qs


def compare_positions(n: int, seed: int) -> list[dict]:
    """The reference file's game positions first, then random ones (tools.upstream_check), as policy jobs."""
    jobs = []
    if os.path.exists(REFERENCE):
        with open(REFERENCE) as f:
            for p in json.load(f):
                jobs.append({"fen_a": p["fens"]["A"], "fen_b": p["fens"]["B"], "team": p["team"]})
    if len(jobs) < n:
        from tools.upstream_check import random_positions
        jobs += random_positions(n - len(jobs), seed)
    return jobs[:n]


def parse_policy(lines: list[str]) -> dict:
    """value, WDL and per-board priors of the engine's `policy` command (as cluster/think_gain_check.sbatch reads it)."""
    out = {"value": None, "wdl": None, "A": {}, "B": {}}
    board = None
    for line in lines:
        s = line.strip()
        if s.startswith("Value:"):
            out["value"] = float(s.split()[1])
        elif s.startswith("WDL:"):
            out["wdl"] = [float(x) for x in s.split()[1:4]]
        elif s.startswith("Board A"):
            board = "A"
        elif s.startswith("Board B"):
            board = "B"
        elif board and ":" in s and not s.startswith("("):
            move, p = s.rsplit(":", 1)
            try:
                out[board][move.strip()] = float(p)
            except ValueError:
                pass
    return out


def policies(binary: str, model: str, jobs: list[dict]) -> list[dict]:
    import subprocess
    binary = os.path.abspath(binary)  # it runs with its own folder as cwd
    proc = subprocess.Popen([binary, "--model", model], cwd=os.path.dirname(os.path.abspath(binary)),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def until(last):
        lines = []
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            if line.startswith(last):
                return lines
        raise RuntimeError(f"{binary} ended before {last!r}: {lines[-5:]}")

    try:
        send("uci")
        until("uciok")
        out = []
        for job in jobs:
            send(f"setoption name Team value {'white' if job['team'] == 'T1' else 'black'}")
            send(f"position fen {job['fen_a']} | {job['fen_b']}")
            send("policy")
            send("isready")
            out.append(parse_policy(until("readyok")))
        send("quit")
        proc.wait(timeout=60)
        return out
    finally:
        if proc.poll() is None:
            proc.kill()


def diff(a: dict, b: dict) -> tuple[float, bool]:
    """(largest |difference| over value, WDL and priors, whether the move sets differ)."""
    if a["value"] is None or b["value"] is None:
        return float("inf"), True
    d = [abs(a["value"] - b["value"])] + [abs(x - y) for x, y in zip(a["wdl"] or [], b["wdl"] or [])]
    sets = False
    for board in "AB":
        if set(a[board]) != set(b[board]):
            sets = True
        d += [abs(p - b[board][m]) for m, p in a[board].items() if m in b[board]]
    return max(d), sets


def compare(args) -> int:
    import shutil
    jobs = compare_positions(args.positions, args.seed)
    os.makedirs(args.out, exist_ok=True)
    results = []
    for i, binary in enumerate(args.binary):
        model = os.path.join(os.path.abspath(args.out), f"b{i}", os.path.basename(args.model))
        os.makedirs(os.path.dirname(model), exist_ok=True)
        if not os.path.exists(model):
            shutil.copyfile(args.model, model)
        print(f"{binary}: {len(jobs)} positions on {model}", flush=True)
        results.append(policies(binary, model, jobs))
    pairs, ok = [], True
    for binary, res in zip(args.binary[1:], results[1:]):
        rows = [diff(a, b) for a, b in zip(results[0], res)]
        exact = sum(d == 0 and not s for d, s in rows)
        worst = max(d for d, _ in rows) if rows else float("inf")
        sets = sum(s for _, s in rows)
        within = sets == 0 and worst <= args.tol
        ok &= within
        pairs.append({"binary": binary, "against": args.binary[0], "positions": len(rows), "exact": exact,
                      "max_diff": worst, "move_set_mismatches": sets, "within_tol": within,
                      "worst": sorted(({"position": k, "diff": d} for k, (d, _) in enumerate(rows)),
                                      key=lambda r: -r["diff"])[:10]})
        print(f"{binary} vs {args.binary[0]}: {exact}/{len(rows)} bit-exact, max diff {worst:.3e}, "
              f"{sets} move-set mismatches -> {'ok' if within else 'DIFFERS'} (tol {args.tol:g})")
    with open(os.path.join(args.out, "parity.json"), "w") as f:
        json.dump({"model": args.model, "tol": args.tol, "pairs": pairs}, f, indent=1)
    print("parity compare:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--model", required=True)
    cmp_.add_argument("--binary", action="append", required=True)
    cmp_.add_argument("--positions", type=int, default=200)
    cmp_.add_argument("--seed", type=int, default=0)
    cmp_.add_argument("--tol", type=float, default=0.0)
    cmp_.add_argument("--out", required=True)
    record = sub.add_parser("record")
    record.add_argument("games", nargs="+")
    record.add_argument("--positions", type=int, default=200)
    record.add_argument("--seed", type=int, default=0)
    check = sub.add_parser("check")
    check.add_argument("--tolerance", type=float, default=0.02)
    check.add_argument("--max-outliers", type=int, default=5)
    args = ap.parse_args(argv)
    if args.cmd == "compare":
        if len(args.binary) < 2:
            ap.error("compare needs two or more --binary")
        return compare(args)

    process = HivemindProcess(options=REPEATABLE, timeout_s=1800)  # a new node may build the engine file first
    try:
        if args.cmd == "record":
            ref = []
            for p in positions_from_games(args.games, args.seed):
                qs = evaluations(process, p)
                if qs is not None and max(qs) - min(qs) < 1e-6:  # a few positions still vary with thread timing
                    ref.append({**p, "q": qs[0]})
                if len(ref) == args.positions:
                    break
            with open(REFERENCE, "w") as f:
                json.dump(ref, f, indent=0)
            print(f"recorded {len(ref)} positions")
            return 0

        with open(REFERENCE) as f:
            ref = json.load(f)
        diffs, rows = [], []
        for p in ref:
            qs = evaluations(process, p)
            diffs.append(float("inf") if qs is None else abs(statistics.median(qs) - p["q"]))
            if qs is not None:
                rows.append((p["q"], qs))
    finally:
        process.close()

    bad = sum(d > args.tolerance for d in diffs)
    print(f"{len(diffs)} positions: mean diff {statistics.mean(diffs):.5f}, max {max(diffs):.5f}, "
          f"{bad} over {args.tolerance}")
    # Enough detail to tell this machine disagreeing with itself from it disagreeing steadily with the reference.
    spreads = [max(qs) - min(qs) for _, qs in rows]
    signed = [statistics.median(qs) - q for q, qs in rows]
    print(f"between repeats here: {sum(s > 1e-6 for s in spreads)} positions vary, max spread {max(spreads):.5f}")
    print(f"here minus reference: mean {statistics.mean(signed):+.5f}, median {statistics.median(signed):+.5f}, "
          f"{sum((statistics.median(qs) > 0) != (q > 0) for q, qs in rows)} changed sign")
    print("worst 15 (reference, then each repeat here):")
    for q, qs in sorted(rows, key=lambda r: -abs(statistics.median(r[1]) - r[0]))[:15]:
        print(f"  {q:+.4f}   " + "  ".join(f"{x:+.4f}" for x in qs))
    if os.path.exists(PASSED):
        os.remove(PASSED)
    if bad > args.max_outliers:
        print("PARITY FAILED: do not benchmark this build")
        return 1
    os.makedirs(os.path.dirname(PASSED), exist_ok=True)
    with open(PASSED, "w") as f:
        f.write(f"{statistics.mean(diffs):.5f} {max(diffs):.5f}\n")
    print("parity ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
