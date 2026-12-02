"""Teammate move streaks and lock-step checks from arena event logs (``game_*.jsonl``, e.g. the gate's or an anchor's).

Streaks: for each team, its moves on both boards in event order; a streak is a maximal run of moves by one teammate
before the partner's next move (passes and sits are not moves). Reported per player group (the seat name without its
seat and k, e.g. ``Wave2`` = our engine, ``Upstream-v3`` = stock it13): the streak-length histogram, P(streak >= n),
the share of a group's moves made inside a streak of 2 or more, and the mean streak. A game's last streak per team
ends with the game, not with a partner move; it is counted (``--drop-last`` leaves it out).

Lock-step checks (the stock engine's self-play moves the teams in turn, one joint step at a time, with no clocks):

* ``board gap``: plies on A minus plies on B after every move; a lock-step game keeps it within a couple of plies,
  a real-time game lets one board run ahead. Reported as the mean of each game's largest |gap| and the share of games
  whose largest |gap| is over 4.
* ``same-ts partner``: share of a group's moves at the exact timestamp of the partner's previous move (a joint step
  moves both teammates at once).
* ``ownWait``: of a group's streaks of 2+, the share where the other board's seat on turn at the streak's start was
  its own partner (the team chose to wait or think there) rather than the partner's opponent.
* ``team repeats``: share of moves (all four seats, event order) made by the same team as the move before, i.e. the
  other board's teammate moving next instead of the opponents; strict team turns would make this 0.

Every input is one row (a gate arm, an anchor, an SPRT part, one iteration); pass several to see the trend:

    .venv/bin/python tools/move_streaks.py runs/full/league1/gate2/nets/*/free [--max-n 6] [--json out.json]

``DIR`` is searched recursively for ``game_*.jsonl``; ``LABEL=DIR`` names a row. Single process, standard library.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

SEAT_RE = re.compile(r"-[AB]_(white|black)")
K_RE = re.compile(r"-k\d+$")


def group_of(name: str) -> str:
    """``Wave2-A_white-k160`` -> ``Wave2``; ``Upstream-v3-B_black-k110`` -> ``Upstream-v3``."""
    return K_RE.sub("", SEAT_RE.sub("", name)) or name


def read_game(path: str) -> dict | None:
    """The seats and moves of one event log, or None when it has no game_start or was aborted."""
    seats, fens, moves, end = None, None, [], None
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            kind = e.get("type")
            if kind == "game_start":
                seats, fens = e["seats"], e.get("fens") or {}
            elif kind == "move":
                moves.append((e["seq"], e["ts"], e["seat"], e["board"]))
            elif kind == "game_end":
                end = e
    if seats is None or (end is not None and end.get("reason") == "aborted"):
        return None
    moves.sort()
    return {"seats": seats, "fens": fens, "moves": moves, "result": (end or {}).get("result")}


def game_stats(game: dict, drop_last: bool = False) -> dict:
    """Per group: streak lengths, moves, same-ts partner moves, and for each streak of 2+ who was on turn on the other
    board when it started (``own``: the partner, so the team itself waited; ``opp``: the partner's opponent); plus the
    game's largest board gap and team repeats."""
    seats = game["seats"]
    team_of = {s: v["team"] for s, v in seats.items()}
    group = {s: group_of(v["name"]) for s, v in seats.items()}
    team_group = {}
    for s, t in team_of.items():
        team_group.setdefault(t, group[s])
    out = defaultdict(lambda: {"streaks": [], "moves": 0, "same_ts": 0, "own": 0, "opp": 0})
    to_move = {b: ("white" if (game["fens"].get(b) or " w").split()[1] == "w" else "black") for b in "AB"}
    runs: dict[str, list] = {}  # team -> [seat, length, waiter's team on the other board at the start]
    last_ts: dict[str, int] = {}  # seat -> ts of its last move
    plies = {"A": 0, "B": 0}

    def close(g: dict, run: list, team: str) -> None:
        g["streaks"].append(run[1])
        if run[1] >= 2:
            g["own" if run[2] == team else "opp"] += 1
    max_gap, repeats, prev_team = 0, 0, None
    for _, ts, seat, board in game["moves"]:
        team = team_of[seat]
        g = out[team_group[team]]
        g["moves"] += 1
        partner = next(s for s, t in team_of.items() if t == team and s != seat)
        if last_ts.get(partner) == ts:
            g["same_ts"] += 1
        last_ts[seat] = ts
        run = runs.get(team)
        if run is not None and run[0] == seat:
            run[1] += 1
        else:
            if run is not None:
                close(g, run, team)
            other = "B" if board == "A" else "A"
            runs[team] = [seat, 1, team_of[f"{other}_{to_move[other]}"]]
        to_move[board] = "black" if to_move[board] == "white" else "white"
        plies[board] += 1
        max_gap = max(max_gap, abs(plies["A"] - plies["B"]))
        repeats += prev_team == team
        prev_team = team
    if not drop_last:
        for team, run in runs.items():
            close(out[team_group[team]], run, team)
    result = game.get("result")
    for team, name in team_group.items():  # the group's game score: 1 win, 0.5 draw, 0 loss (None: no result)
        out[name]["score"] = None if result not in ("T1", "T2", "draw") else (
            0.5 if result == "draw" else float(result == team))
    return {"groups": dict(out), "max_gap": max_gap, "repeats": repeats, "moves": len(game["moves"])}


def per_game(paths: list[str]) -> list[dict]:
    """One row per played game: {group: {"own": own-wait streaks of 2+, "streaks2": streaks of 2+, "moves", "score"}}."""
    rows = []
    for p in paths:
        game = read_game(p)
        if game is None:
            continue
        st = game_stats(game)
        rows.append({name: {"own": g["own"], "streaks2": g["own"] + g["opp"], "moves": g["moves"], "score": g["score"]}
                     for name, g in st["groups"].items()})
    return rows


def summarize(paths: list[str], max_n: int, drop_last: bool) -> dict:
    groups = defaultdict(lambda: {"hist": Counter(), "moves": 0, "same_ts": 0, "own": 0, "opp": 0})
    games = skipped = 0
    gaps, repeats, all_moves = [], 0, 0
    for p in paths:
        game = read_game(p)
        if game is None:
            skipped += 1
            continue
        games += 1
        st = game_stats(game, drop_last)
        gaps.append(st["max_gap"])
        repeats += st["repeats"]
        all_moves += st["moves"]
        for name, g in st["groups"].items():
            G = groups[name]
            G["hist"].update(g["streaks"])
            G["moves"] += g["moves"]
            G["same_ts"] += g["same_ts"]
            G["own"] += g["own"]
            G["opp"] += g["opp"]
    out = {"games": games, "skipped": skipped,
           "board_gap_mean_max": round(sum(gaps) / len(gaps), 2) if gaps else None,
           "board_gap_over4_share": round(sum(g > 4 for g in gaps) / len(gaps), 3) if gaps else None,
           "team_repeat_share": round(repeats / max(all_moves - games, 1), 3), "groups": {}}
    for name, G in sorted(groups.items()):
        n_streaks = sum(G["hist"].values())
        in_multi = sum(k * v for k, v in G["hist"].items() if k >= 2)
        hist = {str(k): G["hist"][k] for k in range(1, max_n)}
        hist[f"{max_n}+"] = sum(v for k, v in G["hist"].items() if k >= max_n)
        out["groups"][name] = {
            "moves": G["moves"], "streaks": n_streaks, "hist": hist,
            "p_at_least": {str(n): round(sum(v for k, v in G["hist"].items() if k >= n) / max(n_streaks, 1), 4)
                           for n in range(2, max_n + 1)},
            "moves_in_multi_share": round(in_multi / max(G["moves"], 1), 4),
            "mean_streak": round(G["moves"] / max(n_streaks, 1), 3),
            "longest": max(G["hist"], default=0),
            "same_ts_partner_share": round(G["same_ts"] / max(G["moves"], 1), 4),
            "multi_own_wait_share": round(G["own"] / max(G["own"] + G["opp"], 1), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+", help="DIR or LABEL=DIR, searched recursively for game_*.jsonl")
    ap.add_argument("--max-n", type=int, default=6, help="histogram top bucket (n+) and largest P(streak >= n)")
    ap.add_argument("--drop-last", action="store_true", help="leave out each game's last streak per team")
    ap.add_argument("--json", help="write every row here")
    args = ap.parse_args()
    rows = {}
    for d in args.dirs:
        label, _, path = d.rpartition("=") if "=" in d else (d, "", d)
        paths = sorted(glob.glob(os.path.join(path, "**", "game_*.jsonl"), recursive=True))
        rows[label] = summarize(paths, args.max_n, args.drop_last)
    n_cols = [str(n) for n in range(2, args.max_n + 1)]
    print(f"{'row':<40} {'group':<14} {'games':>5} {'moves':>6} {'mean':>5} "
          + " ".join(f"{'P>=' + n:>6}" for n in n_cols) + f" {'inMulti':>7} {'long':>4} {'sameTs':>6} {'ownWait':>7}")
    for label, r in rows.items():
        for name, g in r["groups"].items():
            print(f"{label[-40:]:<40} {name[:14]:<14} {r['games']:>5} {g['moves']:>6} {g['mean_streak']:>5.2f} "
                  + " ".join(f"{g['p_at_least'][n]:>6.3f}" for n in n_cols)
                  + f" {g['moves_in_multi_share']:>7.3f} {g['longest']:>4} {g['same_ts_partner_share']:>6.3f}"
                  f" {g['multi_own_wait_share']:>7.3f}")
        print(f"{'':<40} lock-step: board gap mean max {r['board_gap_mean_max']}, games with gap > 4 "
              f"{r['board_gap_over4_share']}, team repeats {r['team_repeat_share']}"
              + (f", {r['skipped']} aborted/empty skipped" if r["skipped"] else ""))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
