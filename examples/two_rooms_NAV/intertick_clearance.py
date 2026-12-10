"""
intertick_clearance.py

How much danger hides between ticks? (RQ2 in the report.)

Simulates the 204 runs of simulate_two_rooms.py (nominal loop, exact plant) and measures each run's smallest
distance from the drone's centre to a wall twice: only at the ticks, and also at INNER_POINTS instants inside every
0.2 s period. It then repeats the closed loop with a latency of whole ticks (the control computed at tick k is applied
during period k + L; zero before that) and counts crashes found at the ticks only versus in continuous time.

Walls are the grid cells (0.65 m) that are not free space, so the clearance is the exact distance to the nearest wall
cell. Expected output (2026-12-09): clearance 15.89 cm at ticks vs 15.85 cm in continuous time; per-run gap at most
4.4 mm; at 3 ticks (0.6 s) of latency 97 runs crash and the tick-only check misses 1.

Usage (from examples/two_rooms_NAV/):

  python intertick_clearance.py [--latency-ticks 3 4] [--inner-points 199]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import simulate_two_rooms as sim
import two_rooms_domain as dom

_HERE = Path(__file__).parent.resolve()


def wall_cells(domain: dom.Domain, cell: float, cells: int = 24) -> np.ndarray:
    """Boxes [x_lo, x_hi, y_lo, y_hi] of every grid cell (with a ring around the map) whose centre is not free."""
    walls = []
    for i in range(-2, cells):
        for j in range(-2, cells):
            cx, cy = np.array([(i + 0.5) * cell]), np.array([(j + 0.5) * cell])
            if not dom.in_free_space(domain, cx, cy)[0]:
                walls.append((i * cell, (i + 1) * cell, j * cell, (j + 1) * cell))
    return np.array(walls)


def clearance(walls: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest wall box."""
    dx = np.maximum(np.maximum(walls[None, :, 0] - x[:, None], 0.0), x[:, None] - walls[None, :, 1])
    dy = np.maximum(np.maximum(walls[None, :, 2] - y[:, None], 0.0), y[:, None] - walls[None, :, 3])
    return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)).min(axis=1)


def controls(domain: dom.Domain, controller: sim.Controller, states: np.ndarray) -> np.ndarray:
    phases = dom.phase_index(domain, states[:, 0], states[:, 1])
    u = np.empty((len(states), 2))
    for phase in np.unique(phases):
        rows = phases == phase
        u[rows] = controller(phase, states[rows])
    return u


def nominal_clearance(domain, controller, initial, walls, inner_times) -> tuple[np.ndarray, np.ndarray]:
    """Per-run smallest clearance at the ticks and in continuous time."""
    s = initial.copy()
    at_ticks = clearance(walls, s[:, 0], s[:, 1])
    continuous = at_ticks.copy()
    for _ in range(domain.horizon_steps):
        u = controls(domain, controller, s)
        for t in inner_times:
            q = dom.plant_step(s, u, domain.control_period, t)
            continuous = np.minimum(continuous, clearance(walls, q[:, 0], q[:, 1]))
        s = dom.plant_step(s, u, domain.control_period)
        c = clearance(walls, s[:, 0], s[:, 1])
        at_ticks, continuous = np.minimum(at_ticks, c), np.minimum(continuous, c)
    return at_ticks, continuous


def latency_crashes(domain, controller, initial, inner_times, latency_ticks: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-run crash flags found at the ticks only and in continuous time, with whole-tick latency."""
    s = initial.copy()
    history = [np.zeros((len(s), 2))] * latency_ticks
    at_ticks = np.zeros(len(s), dtype=bool)
    continuous = np.zeros(len(s), dtype=bool)
    for _ in range(domain.horizon_steps):
        history.append(controls(domain, controller, s))
        applied = history[-1 - latency_ticks]
        for t in inner_times:
            q = dom.plant_step(s, applied, domain.control_period, t)
            continuous |= ~dom.in_free_space(domain, q[:, 0], q[:, 1])
        s = dom.plant_step(s, applied, domain.control_period)
        hit = ~dom.in_free_space(domain, s[:, 0], s[:, 1])
        at_ticks |= hit
        continuous |= hit
    return at_ticks, continuous


def main() -> None:
    p = argparse.ArgumentParser(description="Wall clearance at ticks vs. between ticks.")
    p.add_argument("--latency-ticks", type=int, nargs="*", default=[3, 4], help="whole-tick latencies to test")
    p.add_argument("--inner-points", type=int, default=199, help="instants checked inside each period")
    p.add_argument("--runs", type=int, default=None, help="use only the first N initial states (for quick checks)")
    args = p.parse_args()

    domain = dom.load_domain()
    controller = sim.network_controller(domain, _HERE / "networks")
    initial = sim.sample_initial_states(domain, np.random.default_rng(sim.SEED))[: args.runs]
    walls = wall_cells(domain, 0.65)
    inner_times = np.linspace(0.0, domain.control_period, args.inner_points + 2)[1:-1]

    at_ticks, continuous = nominal_clearance(domain, controller, initial, walls, inner_times)
    gap = at_ticks - continuous
    print(f"runs: {len(initial)}")
    print(f"smallest clearance: at ticks {at_ticks.min():.5f} m, continuous {continuous.min():.5f} m")
    print(f"per-run overestimate by tick-only check: max {gap.max() * 1000:.2f} mm, "
          f"median {np.median(gap) * 1000:.2f} mm")
    for latency in args.latency_ticks:
        ticks_only, cont = latency_crashes(domain, controller, initial, inner_times, latency)
        print(f"latency {latency} ticks ({latency * domain.control_period:.1f} s): crashes {cont.sum()}, "
              f"found at ticks {ticks_only.sum()}, missed by tick-only check {(cont & ~ticks_only).sum()}")


if __name__ == "__main__":
    main()
