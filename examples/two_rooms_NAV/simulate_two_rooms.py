"""
simulate_two_rooms.py

Closed-loop simulation of the two-room NSBT: every tick the region rule picks a
phase, that phase's network (evaluated in float64) gives the control, and the
plant runs one control period exactly. Reports, over sampled initial states:

  - whether any run leaves the free space, at the ticks or between them
    (checked at INNER_POINTS times per period on the exact solution)
  - the order in which runs visit the phases (must be the configured order)
  - the ticks each run spends in each phase (the sub-goal contracts' budget)
  - whether every run is in the goal set at the horizon

Usage (from examples/two_rooms_NAV/):

  python simulate_two_rooms.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import onnx
from onnx import numpy_helper

import two_rooms_domain as dom

_HERE = Path(__file__).parent.resolve()

NUM_RANDOM_SAMPLES = 200
INNER_POINTS = 20
SEED = 0

Controller = Callable[[int, np.ndarray], np.ndarray]


class OnnxNetwork:
    """A Gemm/MatMul/Add/ReLU/Tanh ONNX network evaluated in float64 (as verified, not as deployed in float32)."""

    _OPERATIONS = {
        "Gemm":   lambda a, w, b: a @ w.T + b,
        "MatMul": lambda a, w: a @ w,
        "Add":    lambda a, b: a + b,
        "Relu":   lambda a: np.maximum(a, 0.0),
        "Tanh":   np.tanh,
    }

    def __init__(self, path: Path):
        model = onnx.load(str(path))
        for node in model.graph.node:
            if node.op_type not in self._OPERATIONS:
                raise ValueError(f"Unsupported ONNX operation {node.op_type} in {path}")
            if node.op_type == "Gemm" and any(a.name == "transB" and a.i == 0 for a in node.attribute):
                raise ValueError(f"Gemm without transB in {path}")
        self.nodes = list(model.graph.node)
        self.weights = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in model.graph.initializer}
        self.input_name = model.graph.input[0].name
        self.output_name = model.graph.output[0].name

    def __call__(self, states: np.ndarray) -> np.ndarray:
        values = {self.input_name: np.atleast_2d(states).astype(np.float64), **self.weights}
        for node in self.nodes:
            values[node.output[0]] = self._OPERATIONS[node.op_type](*(values[i] for i in node.input))
        return values[self.output_name]


def network_controller(domain: dom.Domain, network_dir: Path) -> Controller:
    """Controller that runs each phase's network networks/<phase>.onnx."""
    networks = [OnnxNetwork(network_dir / f"{name}.onnx") for name in domain.phase_names]
    return lambda phase, states: networks[phase](states)


def sample_initial_states(domain: dom.Domain, rng: np.random.Generator) -> np.ndarray:
    """The initial set's position corners plus uniform samples."""
    lo, hi = domain.initial_lower, domain.initial_upper
    corners = np.array([[x, y, lo[2], lo[3]] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    return np.vstack([corners, rng.uniform(lo, hi, (NUM_RANDOM_SAMPLES, len(lo)))])


def simulate(domain: dom.Domain, controller: Controller, initial: np.ndarray) -> dict[str, np.ndarray]:
    """
    Run all initial states to the horizon.

    Returns arrays over runs: states (ticks+1, runs, 4), phases (ticks, runs),
    and left_free_space (runs,), true if any tick or inner point is a wall.
    """
    period, ticks = domain.control_period, domain.horizon_steps
    states = np.empty((ticks + 1, *initial.shape))
    states[0] = initial
    phases = np.empty((ticks, len(initial)), dtype=int)
    left = ~dom.in_free_space(domain, initial[:, 0], initial[:, 1])
    inner_times = np.linspace(0.0, period, INNER_POINTS + 2)[1:-1]
    for k in range(ticks):
        s = states[k]
        phases[k] = dom.phase_index(domain, s[:, 0], s[:, 1])
        u = np.empty((len(s), 2))
        for phase in np.unique(phases[k]):
            rows = phases[k] == phase
            u[rows] = controller(phase, s[rows])
        for t in inner_times:
            inner = dom.plant_step(s, u, period, t)
            left |= ~dom.in_free_space(domain, inner[:, 0], inner[:, 1])
        states[k + 1] = dom.plant_step(s, u, period)
        left |= ~dom.in_free_space(domain, states[k + 1, :, 0], states[k + 1, :, 1])
    return {"states": states, "phases": phases, "left_free_space": left}


def summarize(domain: dom.Domain, result: dict[str, np.ndarray]) -> dict:
    """Safety, phase order, ticks per phase, and goal at the horizon."""
    phases, final = result["phases"], result["states"][-1]
    expected = list(range(len(domain.phase_names)))
    order_ok, ticks_in = [], {name: [] for name in domain.phase_names[:-1]}
    for run in phases.T:
        visited = [int(p) for i, p in enumerate(run) if i == 0 or p != run[i - 1]]
        order_ok.append(visited == expected)
        for phase, name in enumerate(domain.phase_names[:-1]):
            ticks_in[name].append(int(np.sum(run == phase)))
    in_goal = dom.in_goal_set(domain, final[:, 0], final[:, 1])
    first_goal = [int(np.argmax(dom.in_goal_set(domain, s[:, 0], s[:, 1]))) for s in result["states"].transpose(1, 0, 2)]
    return {
        "runs": int(len(final)),
        "left_free_space": int(result["left_free_space"].sum()),
        "phase_order_wrong": int(np.sum(~np.asarray(order_ok))),
        "not_in_goal_at_horizon": int(np.sum(~in_goal)),
        "ticks_per_phase": {k: [min(v), max(v)] for k, v in ticks_in.items()},
        "first_goal_tick": [min(first_goal), max(first_goal)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Simulate the two-room NSBT from sampled initial states.")
    p.add_argument("--config", default=str(dom.DEFAULT_CONFIG), help="two_rooms_domain_config.yaml")
    p.add_argument("--networks", default=str(_HERE / "networks"), help="directory with <phase>.onnx")
    args = p.parse_args()

    domain = dom.load_domain(args.config)
    initial = sample_initial_states(domain, np.random.default_rng(SEED))
    result = simulate(domain, network_controller(domain, Path(args.networks)), initial)
    print(json.dumps(summarize(domain, result), indent=2))


if __name__ == "__main__":
    main()
