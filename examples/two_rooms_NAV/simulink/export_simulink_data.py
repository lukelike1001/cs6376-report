"""
export_simulink_data.py

Writes two_rooms_simulink_data.mat for the Simulink model: the five networks'
weights (so MATLAB needs no ONNX importer), the world from
two_rooms_domain_config.yaml, the wall cells (the same construction as the
CORA verifier's aux_wallCells), and the 204 initial states that
simulate_two_rooms.py uses (corners + 200 uniform samples, seed 0), together
with the Python simulator's tick-by-tick states for the cross-check.

Usage (from two_rooms_NAV/simulink/):

  python export_simulink_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.io import savemat

_HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(_HERE.parent))

import simulate_two_rooms as sim  # noqa: E402
import two_rooms_domain as dom  # noqa: E402

WALL_MARGIN = 1e-9


def network_layers(path: Path) -> dict[str, np.ndarray]:
    """Weights of a Gemm-ReLU-Gemm-ReLU-Gemm-Tanh network as W1, b1, ..., W3, b3 (y = W x + b)."""
    model = onnx.load(str(path))
    weights = {i.name: numpy_helper.to_array(i).astype(np.float64) for i in model.graph.initializer}
    ops = [n.op_type for n in model.graph.node]
    if ops != ["Gemm", "Relu", "Gemm", "Relu", "Gemm", "Tanh"]:
        raise ValueError(f"{path}: expected Gemm-Relu-Gemm-Relu-Gemm-Tanh, got {ops}")
    layers = {}
    for k, node in enumerate(n for n in model.graph.node if n.op_type == "Gemm"):
        trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
        w = weights[node.input[1]]
        layers[f"W{k + 1}"] = w if trans_b else w.T
        layers[f"b{k + 1}"] = weights[node.input[2]].reshape(-1, 1)
    return layers


def wall_cells(free_space: np.ndarray, cell: float) -> np.ndarray:
    """Grid cells around and between the free boxes that no free box covers, as [x_min x_max y_min y_max]."""
    first = np.round(np.min(free_space[:, [0, 2]], axis=0) / cell).astype(int) - 1
    last = np.round(np.max(free_space[:, [1, 3]], axis=0) / cell).astype(int)
    walls = []
    for ix in range(first[0], last[0] + 1):
        for iy in range(first[1], last[1] + 1):
            c = (np.array([ix, iy]) + 0.5) * cell
            free = np.any((c[0] >= free_space[:, 0]) & (c[0] <= free_space[:, 1])
                          & (c[1] >= free_space[:, 2]) & (c[1] <= free_space[:, 3]))
            if not free:
                walls.append([ix * cell - WALL_MARGIN, (ix + 1) * cell + WALL_MARGIN,
                              iy * cell - WALL_MARGIN, (iy + 1) * cell + WALL_MARGIN])
    return np.asarray(walls)


def region_table(domain: dom.Domain) -> np.ndarray:
    """Region rule as rows [x_min y_min]; an omitted bound is -Inf."""
    return np.array([[r.get("x_min", -np.inf), r.get("y_min", -np.inf)] for r in domain.phase_regions])


def main() -> None:
    import yaml
    domain = dom.load_domain()
    with open(dom.DEFAULT_CONFIG, encoding="utf-8") as f:
        cell = yaml.safe_load(f)["grid_cell"]
    nets = {name: network_layers(_HERE.parent / "networks" / f"{name}.onnx") for name in domain.phase_names}

    initial = sim.sample_initial_states(domain, np.random.default_rng(sim.SEED))
    result = sim.simulate(domain, sim.network_controller(domain, _HERE.parent / "networks"), initial)

    data = {
        "control_period": domain.control_period,
        "horizon_steps": float(domain.horizon_steps),
        "turn_rate_tol": dom.TURN_RATE_TOL,
        "initial_lower": domain.initial_lower, "initial_upper": domain.initial_upper,
        "goal_lower": domain.goal_lower, "goal_upper": domain.goal_upper,
        "free_space": domain.free_space,
        "walls": wall_cells(domain.free_space, cell),
        "regions": region_table(domain),
        "phase_names": np.array(domain.phase_names, dtype=object),
        "initial_states": initial,                      # (runs, 4)
        "python_states": result["states"],              # (ticks+1, runs, 4)
        "python_phases": result["phases"] + 1,          # (ticks, runs), 1-based like MATLAB
    }
    for i, name in enumerate(domain.phase_names, start=1):
        for key, value in nets[name].items():
            data[f"net{i}_{key}"] = value
    out = _HERE / "two_rooms_simulink_data.mat"
    savemat(out, data)
    print(f"wrote {out}: {len(initial)} initial states, {len(data['walls'])} wall cells, "
          f"{len(domain.phase_names)} networks")


if __name__ == "__main__":
    main()
