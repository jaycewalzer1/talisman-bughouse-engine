"""The time-only run's wait head as a wave 2 player flag (arena.players.upstream.WAVE2_TIME_FLAGS,
docs/time_strength_runs.md section 11): wait_head -> UCI UseWaitHead, sent only when true, refused at start-up by a
binary that does not advertise it; cluster/gate2_match.sh gives it to both arms' contender when wave2.json says so.
    .venv/bin/python -m pytest arena/tests/test_wait_head_flag.py -q
"""

import pytest

from arena.players.upstream import TIME_UCI_OPTIONS, WAVE2_FLAGS, WAVE2_TIME_FLAGS, wave2_flag_options
from arena.tests.test_upstream import _fake_engine, _play_two_searches


def test_default_sends_nothing_and_true_sends_it_alone():
    assert WAVE2_TIME_FLAGS == {"wait_head": ("UseWaitHead", False)} and "wait_head" in WAVE2_FLAGS
    base = wave2_flag_options()
    assert "UseWaitHead" not in base and wave2_flag_options(wait_head=False) == base
    assert wave2_flag_options(wait_head=True) == {**base, "UseWaitHead": True}


@pytest.mark.parametrize("bad", ["true", 1])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        wave2_flag_options(wait_head=bad)


def test_a_binary_without_it_is_refused_and_one_with_it_gets_it(tmp_path, monkeypatch):
    binary, model, log = _fake_engine(tmp_path, monkeypatch, [])
    with pytest.raises(RuntimeError, match="UseWaitHead"):
        _play_two_searches(binary, model, wait_head=True)
    log.write_text("")
    _play_two_searches(binary, model)
    assert not any("UseWaitHead" in line for line in log.read_text().splitlines())
    (tmp_path / "with").mkdir()
    binary, model, log = _fake_engine(tmp_path / "with", monkeypatch, sorted(TIME_UCI_OPTIONS))
    _play_two_searches(binary, model, wait_head=True)
    assert "setoption name UseWaitHead value true" in log.read_text().splitlines()


def test_gate2_contender_gets_the_wait_head_from_wave2_json(tmp_path):
    import json
    import os
    from tests.cluster.test_gate2_match import Gate, HYBRID

    if not os.path.exists(".venv/bin/python") and not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "..", ".venv")):
        pytest.skip("needs the repo's .venv")
    gate = Gate(tmp_path)
    (gate.root / "gate2" / "wave2.json").write_text(json.dumps({**HYBRID, "wait_head": True}))
    r = gate.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    kw = json.loads((gate.net / "config.json").read_text())["contender_kw"]
    assert kw["equal"]["wait_head"] is True and kw["free"]["wait_head"] is True
    assert {k: v for k, v in kw["free"].items() if k != "wait_head"} == {
        "durative_tree": False, "sit_gate": True, "hybrid_mode": "gate", "model": kw["free"]["model"],
        "opp_sit_pace": "observed", "clock_k": 160, "think_head": True}
