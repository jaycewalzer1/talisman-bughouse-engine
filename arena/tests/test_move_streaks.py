"""tools/move_streaks.py on small synthetic game logs."""

from __future__ import annotations

import json

from tools import move_streaks as ms

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
TEAM = {"A_white": "T1", "B_black": "T1", "A_black": "T2", "B_white": "T2"}


def _write(path, moves, aborted=False):
    seats = {s: {"name": f"{'Wave2' if t == 'T1' else 'Upstream-v3'}-{s}-k110", "team": t, "kind": "x"}
             for s, t in TEAM.items()}
    events = [{"type": "game_start", "seq": 0, "ts": 0, "seats": seats, "fens": {"A": START, "B": START}}]
    for i, (seat, ts) in enumerate(moves, 1):
        events.append({"type": "move", "seq": i, "ts": ts, "board": seat[0], "seat": seat})
    events.append({"type": "game_end", "seq": len(events), "ts": 99_999,
                   "result": "draw" if aborted else "T1", "reason": "aborted" if aborted else "checkmate"})
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_board_a_runs_ahead_while_our_partner_waits(tmp_path):
    # B_white (T2) moves first; then board A plays 3 moves each while B_black (ours, on turn) waits; then B_black moves.
    moves = [("B_white", 100), ("A_white", 200), ("A_black", 300), ("A_white", 400), ("A_black", 500),
             ("A_white", 600), ("A_black", 700), ("B_black", 800)]
    _write(tmp_path / "game_0001.jsonl", moves)
    r = ms.summarize([str(tmp_path / "game_0001.jsonl")], max_n=4, drop_last=False)
    ours, theirs = r["groups"]["Wave2"], r["groups"]["Upstream-v3"]
    assert ours["hist"] == {"1": 1, "2": 0, "3": 1, "4+": 0}  # A_white x3, then B_black x1 (the game's last)
    assert ours["p_at_least"]["3"] == 0.5
    assert ours["multi_own_wait_share"] == 1.0  # board B's seat on turn during A_white's streak was B_black
    assert theirs["hist"] == {"1": 1, "2": 0, "3": 1, "4+": 0}  # B_white x1, then A_black x3
    assert theirs["multi_own_wait_share"] == 0.0  # A_black's streak: B_black (their opponent) was on turn
    assert r["board_gap_mean_max"] == 5  # 6 plies on A against 1 on B
    assert ours["same_ts_partner_share"] == 0


def test_lockstep_game_and_aborted_games(tmp_path):
    # Joint steps: both teammates move at the same timestamp, the teams alternate.
    moves = [("A_white", 100), ("B_white", 200), ("A_black", 200), ("B_black", 300), ("A_white", 300),
             ("B_white", 400), ("A_black", 400)]
    _write(tmp_path / "game_0001.jsonl", moves)
    _write(tmp_path / "game_0002.jsonl", [("A_white", 100)], aborted=True)
    r = ms.summarize(sorted(str(p) for p in tmp_path.glob("game_*.jsonl")), max_n=3, drop_last=True)
    assert r["games"] == 1 and r["skipped"] == 1
    assert r["groups"]["Wave2"]["p_at_least"]["2"] == 0
    assert r["groups"]["Upstream-v3"]["same_ts_partner_share"] == 0.5  # 2 of its 4 moves land with the partner's
    assert r["board_gap_mean_max"] == 1


def test_per_game_scores_and_own_waits(tmp_path):
    moves = [("B_white", 100), ("A_white", 200), ("A_black", 300), ("A_white", 400), ("A_black", 500),
             ("A_white", 600), ("A_black", 700), ("B_black", 800)]
    _write(tmp_path / "game_0001.jsonl", moves)  # T1 (Wave2) wins
    (row,) = ms.per_game([str(tmp_path / "game_0001.jsonl")])
    assert row["Wave2"] == {"own": 1, "streaks2": 1, "moves": 4, "score": 1.0}
    assert row["Upstream-v3"]["own"] == 0 and row["Upstream-v3"]["score"] == 0.0


def test_plot_waits_writes_the_figure_and_table(tmp_path):
    from tools import plot_waits

    moves = [("B_white", 100), ("A_white", 200), ("A_black", 300), ("A_white", 400), ("B_black", 500)]
    for it, label in enumerate(("incumbent", "it1-candidate")):
        d = tmp_path / "run" / "gate2" / "nets" / f"n{it}"
        (d / "free" / "part1").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"label": label}))
        _write(d / "free" / "part1" / "game_0001.jsonl", moves)
        (d / "free" / "summary.json").write_text(json.dumps({"score": 0.5 + 0.1 * it, "score_ci": [0.4, 0.7]}))
    lps = plot_waits._status_module()
    pts = plot_waits.run_points(str(tmp_path / "run"), "free", lps)
    assert [p["iteration"] for p in pts] == [0, 1] and pts[1]["score"] == 0.6
    out = tmp_path / "w.png"
    table = plot_waits.plot({"run": pts}, "free", str(out))
    assert out.stat().st_size > 10_000 and any(r.get("game_bin_own_waits") == "1" for r in table)
