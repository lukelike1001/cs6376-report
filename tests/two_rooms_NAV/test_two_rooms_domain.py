"""
Tests that two_rooms_domain_config.yaml (used for training, simulation and
verification) states the same world as two_rooms_nav.tree, and that the
Python plant step matches NAV's ODE.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "two_rooms_NAV"
sys.path.insert(0, str(_EXAMPLE))

import two_rooms_domain as dom  # noqa: E402

TREE_TEXT = (_EXAMPLE / "two_rooms_nav.tree").read_text(encoding="utf-8")
DOMAIN = dom.load_domain()
CONTROL_PERIOD = DOMAIN.control_period


def _tree_constant(name: str) -> float:
    match = re.search(rf"\b{name} := (-?[\d.]+)", TREE_TEXT)
    assert match, f"constant {name} not in the tree"
    return float(match.group(1))


def test_free_space_matches_tree():
    pattern = (r"\(gte, robot_x, ([\d.]+)\), \(lte, robot_x, ([\d.]+)\), "
               r"\(gte, robot_y, ([\d.]+)\), \(lte, robot_y, ([\d.]+)\)")
    tree_boxes = sorted(tuple(map(float, b)) for b in re.findall(pattern, TREE_TEXT))
    assert tree_boxes == sorted(map(tuple, DOMAIN.free_space.tolist()))


def test_initial_and_goal_sets_match_tree():
    assert [_tree_constant(c) for c in ("init_x_min", "init_y_min")] == DOMAIN.initial_lower[:2].tolist()
    assert [_tree_constant(c) for c in ("init_x_max", "init_y_max")] == DOMAIN.initial_upper[:2].tolist()
    assert [_tree_constant(c) for c in ("goal_x_min", "goal_y_min")] == DOMAIN.goal_lower.tolist()
    assert [_tree_constant(c) for c in ("goal_x_max", "goal_y_max")] == DOMAIN.goal_upper.tolist()


def test_region_rule_matches_tree():
    expected = [
        {"y_min": _tree_constant("room1_y_min")},
        {"y_min": _tree_constant("corridor_y_min"), "x_min": _tree_constant("corridor_x_min")},
        {"y_min": _tree_constant("doorway_y_min")},
        {"y_min": _tree_constant("room2_upper_y_min")},
        {},
    ]
    assert DOMAIN.phase_regions == expected
    for name in DOMAIN.phase_names:
        assert f"result {{'{name}'}}" in TREE_TEXT


def test_plant_step_matches_ode():
    rng = np.random.default_rng(0)
    turn_rates = [0.0, 1e-4, 9.99e-4, 1e-3, 1.01e-3, -1.0, 1.0] + list(rng.uniform(-1.0, 1.0, 100))
    for u2 in turn_rates:
        state = np.array([rng.uniform(1, 11), rng.uniform(1, 11), rng.uniform(-1.5, 1.5), rng.uniform(-4, 1)])
        u1 = rng.uniform(-1.0, 1.0)
        reference = solve_ivp(lambda _t, s: [s[2] * math.cos(s[3]), s[2] * math.sin(s[3]), u1, u2],
                              (0.0, CONTROL_PERIOD), state, rtol=1e-12, atol=1e-13).y[:, -1]
        assert np.max(np.abs(dom.plant_step(state, np.array([u1, u2]), CONTROL_PERIOD) - reference)) < 1e-8
