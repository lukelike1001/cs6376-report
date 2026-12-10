"""
Tests that the two-room NSBT's plant update is NAV's ODE, solved exactly over
one control period (zero-order hold), not a discretization of it.

The tree is compiled to Python with BehaVerify, and the generated environment
update is compared with a high-accuracy ODE solution for random states and
controls, including u2 = 0 and turn rates around the threshold where the
update switches to its first-order expansion in u2.

Skipped when the behaverify CLI is not installed.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

_TBA = Path(__file__).resolve().parents[2]
TREE = _TBA / "examples" / "two_rooms_NAV" / "two_rooms_nav.tree"
CONTROL_PERIOD = 0.2
# Exact branch: limited by the reference solver. Expansion branch: u2^2 dt^3 v.
TOLERANCE = 1e-8
EDGE_TURN_RATES = [0.0, 1e-4, 9.99e-4, 1e-3, 1.01e-3, 0.01, -1.0, 1.0]
NUM_RANDOM_CASES = 300

requires_behaverify = pytest.mark.skipif(shutil.which("behaverify") is None,
                                         reason="behaverify CLI not installed")


def nav_dynamics(_t, state, u1, u2):
    _, _, v, theta = state
    return [v * math.cos(theta), v * math.sin(theta), u1, u2]


@pytest.fixture(scope="module")
def environment_module(tmp_path_factory):
    """The tree's generated Python environment module."""
    out = tmp_path_factory.mktemp("two_rooms_nav")
    subprocess.run(["behaverify", "python", str(TREE), str(out), "--max_iter", "1", "--no_checks"],
                   check=True, capture_output=True)
    path = out / "python" / "two_rooms_nav_environment.py"
    spec = importlib.util.spec_from_file_location("two_rooms_nav_environment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.math = math  # the generator omits `import math` (upstream bug, see README)
    return module


def _one_period(module, state, u1, u2):
    environment = module.two_rooms_nav_environment(types.SimpleNamespace(u1=u1, u2=u2))
    environment.initialize_environment()
    environment.robot_x, environment.robot_y, environment.robot_v, environment.robot_theta = state
    environment.post_tick_environment_update()
    return np.array([environment.robot_x, environment.robot_y, environment.robot_v, environment.robot_theta])


@requires_behaverify
def test_plant_update_matches_ode(environment_module):
    rng = np.random.default_rng(0)
    turn_rates = EDGE_TURN_RATES + list(rng.uniform(-1.0, 1.0, NUM_RANDOM_CASES))
    worst = 0.0
    for u2 in turn_rates:
        state = [rng.uniform(1, 11), rng.uniform(1, 11), rng.uniform(-1.5, 1.5), rng.uniform(-math.pi, math.pi)]
        u1 = rng.uniform(-1.0, 1.0)
        reference = solve_ivp(nav_dynamics, (0.0, CONTROL_PERIOD), state, args=(u1, u2),
                              rtol=1e-12, atol=1e-13).y[:, -1]
        worst = max(worst, float(np.max(np.abs(_one_period(environment_module, state, u1, u2) - reference))))
    assert worst < TOLERANCE
