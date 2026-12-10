"""
two_rooms_domain.py

The two-room NSBT's world, read from two_rooms_domain_config.yaml: the free
space, the region rule that selects a network, the exact plant step, and the
nominal route. Shared by the training script, the simulator, and the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_HERE = Path(__file__).parent.resolve()
DEFAULT_CONFIG = _HERE / "two_rooms_domain_config.yaml"

# Below this turn rate (rad/s) the plant step uses its first-order expansion in u2
# (the exact formula divides by u2^2); same constant as turn_rate_tol in the tree.
TURN_RATE_TOL = 1e-3
ARC_POINTS = 16           # points per rounded route corner


@dataclass(frozen=True)
class Domain:
    """Everything the closed loop needs besides the networks."""

    control_period: float
    horizon_steps: int
    max_speed: float
    initial_lower: np.ndarray
    initial_upper: np.ndarray
    goal_lower: np.ndarray
    goal_upper: np.ndarray
    free_space: np.ndarray       # (n, 4): x_min, x_max, y_min, y_max
    route: np.ndarray            # (m, 2) the route as a dense polyline, corners rounded
    slow_zones: list[dict[str, Any]]
    phase_names: list[str]
    phase_regions: list[dict[str, float]]


def load_domain(path: str | Path = DEFAULT_CONFIG) -> Domain:
    """Load two_rooms_domain_config.yaml."""
    with open(path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    return Domain(
        control_period=cfg["plant"]["control_period"],
        horizon_steps=cfg["plant"]["horizon_steps"],
        max_speed=cfg["plant"]["max_speed"],
        initial_lower=np.asarray(cfg["initial_set"]["lower"], dtype=float),
        initial_upper=np.asarray(cfg["initial_set"]["upper"], dtype=float),
        goal_lower=np.asarray(cfg["goal_set"]["lower"], dtype=float),
        goal_upper=np.asarray(cfg["goal_set"]["upper"], dtype=float),
        free_space=np.asarray(cfg["free_space"], dtype=float),
        route=round_corners(np.asarray(cfg["route"], dtype=float), cfg["route_corner_radius"]),
        slow_zones=cfg.get("slow_zones", []),
        phase_names=[p["name"] for p in cfg["phases"]],
        phase_regions=[p["region"] for p in cfg["phases"]],
    )


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------


def in_free_space(domain: Domain, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether each position lies in some free-space box (closed boxes)."""
    x, y = np.asarray(x)[..., None], np.asarray(y)[..., None]
    b = domain.free_space
    return np.any((x >= b[:, 0]) & (x <= b[:, 1]) & (y >= b[:, 2]) & (y <= b[:, 3]), axis=-1)


def in_goal_set(domain: Domain, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    lo, hi = domain.goal_lower, domain.goal_upper
    return (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])


def _matches(region: dict[str, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    match = np.ones(np.broadcast(x, y).shape, dtype=bool)
    if "x_min" in region:
        match &= x >= region["x_min"]
    if "y_min" in region:
        match &= y >= region["y_min"]
    return match


def phase_index(domain: Domain, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The tree's region rule: index of the first phase whose region matches."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    index = np.full(np.broadcast(x, y).shape, len(domain.phase_regions) - 1)
    for i in reversed(range(len(domain.phase_regions))):
        index = np.where(_matches(domain.phase_regions[i], x, y), i, index)
    return index


# ---------------------------------------------------------------------------
# Plant
# ---------------------------------------------------------------------------


def plant_step(state: np.ndarray, control: np.ndarray, period: float, t: float | None = None) -> np.ndarray:
    """
    NAV's ODE solved exactly over one control period with the control held
    (the tree's environment_update). `t` in [0, period] gives the state at time t
    into the period instead of at its end. Works on (..., 4) arrays.
    """
    t = period if t is None else t
    x, y, v, th = np.moveaxis(np.asarray(state, dtype=float), -1, 0)
    u1, u2 = np.moveaxis(np.asarray(control, dtype=float), -1, 0)
    v1, th1 = v + u1 * t, th + u2 * t
    turning = np.abs(u2) >= TURN_RATE_TOL
    safe_u2 = np.where(turning, u2, 1.0)
    dx_exact = (v1 * np.sin(th1) - v * np.sin(th)) / safe_u2 + u1 * (np.cos(th1) - np.cos(th)) / safe_u2 ** 2
    dy_exact = -(v1 * np.cos(th1) - v * np.cos(th)) / safe_u2 + u1 * (np.sin(th1) - np.sin(th)) / safe_u2 ** 2
    straight = v * t + 0.5 * u1 * t ** 2
    bend = 0.5 * v * t ** 2 + u1 * t ** 3 / 3.0
    dx_small = np.cos(th) * straight - u2 * np.sin(th) * bend
    dy_small = np.sin(th) * straight + u2 * np.cos(th) * bend
    dx = np.where(turning, dx_exact, dx_small)
    dy = np.where(turning, dy_exact, dy_small)
    return np.stack([x + dx, y + dy, v1, th1], axis=-1)


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


def round_corners(waypoints: np.ndarray, radius: float) -> np.ndarray:
    """Replace each interior corner of the polyline by a circular arc of the given radius."""
    points = [waypoints[0]]
    for a, p, b in zip(waypoints[:-2], waypoints[1:-1], waypoints[2:]):
        d1, d2 = (p - a) / np.linalg.norm(p - a), (b - p) / np.linalg.norm(b - p)
        turn = math.acos(np.clip(np.dot(d1, d2), -1.0, 1.0))
        if turn < 1e-9:
            points.append(p)
            continue
        side = np.sign(d1[0] * d2[1] - d1[1] * d2[0])           # +1: left turn
        tangent = radius * math.tan(turn / 2)
        start = p - d1 * tangent
        center = start + side * radius * np.array([-d1[1], d1[0]])
        a0 = math.atan2(*(start - center)[::-1])
        for f in np.linspace(0.0, 1.0, ARC_POINTS):
            angle = a0 + side * f * turn
            points.append(center + radius * np.array([math.cos(angle), math.sin(angle)]))
    points.append(waypoints[-1])
    return np.asarray(points)


def speed_cap(domain: Domain, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The expert's speed limit at each position: the plant's max_speed, lowered inside the slow zones."""
    cap = np.full(np.broadcast(x, y).shape, domain.max_speed)
    for zone in domain.slow_zones:
        distance = np.hypot(np.asarray(x) - zone["center"][0], np.asarray(y) - zone["center"][1])
        ramp = np.clip((distance - zone["inner_radius"]) / (zone["outer_radius"] - zone["inner_radius"]), 0.0, 1.0)
        cap = np.minimum(cap, zone["max_speed"] + (domain.max_speed - zone["max_speed"]) * ramp)
    return cap


def route_headings(domain: Domain) -> np.ndarray:
    """Unwrapped heading of each route segment, continuous from the initial heading."""
    deltas = np.diff(domain.route, axis=0)
    headings = np.arctan2(deltas[:, 1], deltas[:, 0])
    start = domain.initial_lower[3]
    unwrapped = np.unwrap(np.concatenate([[start], headings]))
    return unwrapped[1:]


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi
