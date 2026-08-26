"""Regression tests pinning the deterministic inference engines on the WetGrass
(classical) and QuWetGrass (quantum) example networks.

These guard against silent numerical/behaviour changes from library upgrades
(numpy/pandas/networkx). The MCMC engine is stochastic and is intentionally NOT
pinned here. Evidence in both nets: WetGrass observed in state 1.

Expected values were captured on the revived stack (numpy 2.5 / pandas 3.0 /
networkx 3.6, Python 3.14); brute (enumeration) and join-tree agree exactly.
"""
import importlib

import numpy as np
import pytest

from inference.EnumerationEngine import EnumerationEngine
from inference.JoinTreeEngine import JoinTreeEngine
from examples_cbnets.WetGrass import WetGrass
from examples_qbnets.QuWetGrass import QuWetGrass


def _marginals(build_bnet, Engine, is_quantum):
    """Build the net, observe WetGrass=1, and return {node_name: marginal array}."""
    bnet = build_bnet()
    eng = Engine(bnet, is_quantum=is_quantum)
    bnet.get_node_named("WetGrass").active_states = [1]  # evidence
    pots = eng.get_unipot_list(eng.bnet_ord_nodes)
    return {p.focus_node.name: np.asarray(p.pot_arr).real for p in pots}


CB_EXPECTED = {
    "Cloudy": [0.584884, 0.415116],
    "Rain": [0.301296, 0.698704],
    "Sprinkler": [0.301296, 0.698704],
    "WetGrass": [0.0, 1.0],
}
QB_EXPECTED = {
    "Cloudy": [0.404972, 0.595028],
    "Rain": [0.094216, 0.905784],
    "Sprinkler": [0.600279, 0.399721],
    "WetGrass": [0.0, 1.0],
}

CASES = {
    "cbnet_WetGrass": (WetGrass.build_bnet, False, CB_EXPECTED),
    "qbnet_QuWetGrass": (QuWetGrass.build_bnet, True, QB_EXPECTED),
}


@pytest.mark.parametrize("name", list(CASES))
def test_enumeration_matches_pinned(name):
    build, is_quantum, expected = CASES[name]
    got = _marginals(build, EnumerationEngine, is_quantum)
    assert set(got) == set(expected)
    for node, vals in expected.items():
        np.testing.assert_allclose(got[node], vals, atol=1e-5, err_msg=f"{name}:{node}")


@pytest.mark.parametrize("name", list(CASES))
def test_jointree_agrees_with_enumeration(name):
    build, is_quantum, _ = CASES[name]
    brute = _marginals(build, EnumerationEngine, is_quantum)
    jtree = _marginals(build, JoinTreeEngine, is_quantum)
    assert set(brute) == set(jtree)
    for node in brute:
        np.testing.assert_allclose(jtree[node], brute[node], atol=1e-8, err_msg=f"{name}:{node}")


@pytest.mark.parametrize("mod", ["ChowLiuTreeLner", "NaiveBayesLner", "NetStrucLner", "HillClimbingLner"])
def test_clean_learning_modules_import(mod):
    """The learning/ subsystem has no dead deps; guard against import regressions."""
    importlib.import_module(f"learning.{mod}")


def test_netparamslner_learns_normalized_pots():
    """Parameter learning (learn_pot_df) yields a normalized conditional pot in both
    the classical (sum P = 1) and quantum (sum |amplitude|^2 = 1) cases. Guards the
    fix to the quantum branch (the reset_index name placeholder). Hermetic — no file IO."""
    import pandas as pd
    from learning.NetParamsLner import NetParamsLner

    df = pd.DataFrame({
        "A": [3, 1, 3, 1, 1, 4, 5, 6], "B": [1, 4, 1, 4, 4, 7, 8, 3],
        "C": [2, 3, 2, 3, 3, 5, 6, 7], "D": [3, 1, 3, 1, 1, 2, 9, 5],
        "E": [5, 2, 5, 2, 2, 9, 1, 3],
    })
    degs = df["B"] * 10 + 0.7

    cls_pot, _, _ = NetParamsLner.learn_pot_df(False, df.copy(), degs_col=degs, num_deg_bins=3)
    assert np.isclose(cls_pot["last_col_with_vals"].sum(), 1.0)

    q_pot, _, _ = NetParamsLner.learn_pot_df(True, df.copy(), degs_col=degs, num_deg_bins=3)
    amps = q_pot["last_col_with_vals"]
    total = (amps * np.conjugate(amps)).sum()
    assert np.isclose(total.real, 1.0)
    assert abs(total.imag) < 1e-9


def test_pbnt_toolkit_imports():
    """The vendored PBNT toolkit (directory renamed PBNT -> pbnt, py2 imports fixed)
    imports cleanly on Python 3. It is off the QFog core path but kept working."""
    import pbnt
    import pbnt.Node
    import pbnt.Graph
    import pbnt.Distribution
    import pbnt.Inference
    from pbnt.Utilities import Utilities  # noqa: F401
    assert pbnt.BLANKEVIDENCE == -1
