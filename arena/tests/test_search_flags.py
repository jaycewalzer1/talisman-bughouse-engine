"""The search options of docs/strength_plan_2026-11-28.md (ranks 4, 11, 12) as wave 2 player flags
(arena.players.upstream.WAVE2_SEARCH_FLAGS): sent only when not the engine default, range-checked, and refused at
start-up by a binary that does not advertise the new ones.
    .venv/bin/python -m pytest arena/tests/test_search_flags.py -q
"""

import pytest

from arena.players.upstream import (
    SEARCH_UCI_OPTIONS,
    WAVE2_FLAGS,
    WAVE2_SEARCH_FLAGS,
    wave2_flag_options,
)
from arena.tests.test_upstream import _fake_engine, _play_two_searches

# The defaults the fork's UCI handler advertises (engine/src/interface/uci.cc, search_params.h).
ENGINE_DEFAULTS = {"CPUCTInitPermille": 3000, "CPUCTBase": 19652, "FPUReductionPermille": 1000, "DynamicFPU": True,
                   "PolicyTemperaturePermille": 1000, "GumbelRootSearch": False, "VarianceScaledCpuct": False,
                   "EnhancedChecksPermille": 0, "RootEpsilonGreedyPermille": 0,
                   "VarianceCpuctScalePermille": 850, "EnhancedChecksFirstVisit": False}


def test_defaults_match_the_engine_and_send_nothing():
    assert {uci: v for uci, v in WAVE2_SEARCH_FLAGS.values()} == ENGINE_DEFAULTS
    assert all(k in WAVE2_FLAGS for k in WAVE2_SEARCH_FLAGS)
    base = wave2_flag_options()
    assert not set(base) & set(ENGINE_DEFAULTS)
    # Setting every search flag to its default is the same row.
    assert wave2_flag_options(**{k: v for k, (_, v) in WAVE2_SEARCH_FLAGS.items()}) == base


@pytest.mark.parametrize("key,value", [("cpuct_init_permille", 2500), ("cpuct_base", 5000),
                                       ("fpu_reduction_permille", 300), ("dynamic_fpu", False),
                                       ("policy_temperature_permille", 1100), ("gumbel_root_search", True),
                                       ("variance_scaled_cpuct", True), ("enhanced_checks_permille", 100),
                                       ("root_epsilon_greedy_permille", 20)])
def test_a_set_flag_is_sent_alone(key, value):
    uci = WAVE2_SEARCH_FLAGS[key][0]
    assert wave2_flag_options(**{key: value}) == {**wave2_flag_options(), uci: value}


@pytest.mark.parametrize("bad", [{"cpuct_base": 0}, {"fpu_reduction_permille": -1}, {"enhanced_checks_permille": 1001},
                                 {"root_epsilon_greedy_permille": "x"}, {"policy_temperature_permille": 50},
                                 {"variance_scaled_cpuct": 1}, {"dynamic_fpu": "true"}])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        wave2_flag_options(**bad)


def test_a_binary_without_the_new_options_is_refused(tmp_path, monkeypatch):
    binary, model, log = _fake_engine(tmp_path, monkeypatch, [])
    with pytest.raises(RuntimeError, match="VarianceScaledCpuct"):
        _play_two_searches(binary, model, variance_scaled_cpuct=True)
    # The older options need no check, and a row without any search flag sends none of them.
    log.write_text("")
    ctl, d1, d2 = _play_two_searches(binary, model, cpuct_init_permille=2500)
    sent = log.read_text().splitlines()
    assert d1.kind == "move" and "setoption name CPUCTInitPermille value 2500" in sent
    log.write_text("")
    _play_two_searches(binary, model)
    assert not any(uci in c for c in log.read_text().splitlines() for uci in ENGINE_DEFAULTS)


def test_a_binary_with_them_gets_them(tmp_path, monkeypatch):
    binary, model, log = _fake_engine(tmp_path, monkeypatch, sorted(SEARCH_UCI_OPTIONS))
    ctl, d1, d2 = _play_two_searches(binary, model, enhanced_checks_permille=100, root_epsilon_greedy_permille=10,
                                     cpuct_base=8000)
    sent = log.read_text().splitlines()
    for line in ("setoption name EnhancedChecksPermille value 100", "setoption name RootEpsilonGreedyPermille value 10",
                 "setoption name CPUCTBase value 8000"):
        assert line in sent
