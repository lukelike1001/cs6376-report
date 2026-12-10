"""
train_two_rooms_networks.py

Train one controller network per sub-goal of the two-room NSBT and export them
to networks/<phase>.onnx.

Each network imitates the same smooth expert, pure pursuit along the route in
two_rooms_domain_config.yaml, on states around its own phase's stretch of the
route. The networks follow NAV's design (ARCH-COMP 2025): input the plant state
(x, y, v, theta), two ReLU layers of 64, tanh output (u1, u2) in [-1, 1]^2. Taking
theta directly (not cos, sin) keeps every input a coordinate of the plant state,
which reachability tools such as CORA handle without an input transformation.

Usage (from examples/two_rooms_NAV/):

  python train_two_rooms_networks.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import two_rooms_domain as dom

_HERE = Path(__file__).parent.resolve()

# expert gains
LOOKAHEAD = 0.35          # m, pure-pursuit lookahead along the route
TURN_GAIN = 1.2           # u2 per rad of heading error (gentle: rarely saturates at |u2| = 1)
SPEED_GAIN = 2.0          # u1 per m/s of speed error
STOP_GAIN = 0.6           # 1/s, final phase: v_ref <= STOP_GAIN * distance to the goal centre
STOP_RADIUS = 0.15        # m, final phase: turning fades out within this distance of the goal centre

# training data and network
SAMPLES_PER_PHASE = 40000
LATERAL_SPREAD = 0.3      # m, offset from the route
HEADING_SPREAD = 0.7      # rad, offset from the route's heading
SPEED_RANGE = (0.0, 0.6)  # m/s
REGION_MARGIN = 0.2       # m, sample this far beyond the phase's stretch of route
HIDDEN = 64
EPOCHS = 3000
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-5
SEED = 0


# ---------------------------------------------------------------------------
# Expert
# ---------------------------------------------------------------------------


def _route_arc(domain: dom.Domain) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(domain.route, axis=0), axis=1))])


def project_on_route(domain: dom.Domain, xy: np.ndarray) -> np.ndarray:
    """Arc length of the closest route point to each position."""
    a, b = domain.route[:-1], domain.route[1:]
    seg = b - a
    t = np.clip(np.einsum("nsk,sk->ns", xy[:, None, :] - a, seg) / np.sum(seg ** 2, axis=1), 0.0, 1.0)
    closest = a + t[..., None] * seg
    nearest = np.argmin(np.linalg.norm(xy[:, None, :] - closest, axis=2), axis=1)
    arc = _route_arc(domain)
    rows = np.arange(len(xy))
    return arc[nearest] + t[rows, nearest] * np.linalg.norm(seg[nearest], axis=1)


def route_point(domain: dom.Domain, s: np.ndarray) -> np.ndarray:
    """Position on the route at arc length s (clamped to the route)."""
    arc = _route_arc(domain)
    s = np.clip(s, 0.0, arc[-1])
    return np.stack([np.interp(s, arc, domain.route[:, k]) for k in range(2)], axis=-1)


def expert(domain: dom.Domain, states: np.ndarray) -> np.ndarray:
    """Pure pursuit along the route at max_speed (lower in slow zones), stopping at the goal centre. (n, 4) -> (n, 2)."""
    x, y, v, th = states.T
    xy = states[:, :2]
    target = route_point(domain, project_on_route(domain, xy) + LOOKAHEAD)
    error = dom.wrap_angle(np.arctan2(target[:, 1] - y, target[:, 0] - x) - th)
    goal = domain.route[-1]
    distance = np.hypot(goal[0] - x, goal[1] - y)
    in_last_phase = dom.phase_index(domain, x, y) == len(domain.phase_names) - 1
    fade = np.where(in_last_phase, np.clip(distance / STOP_RADIUS, 0.0, 1.0), 1.0)
    u2 = np.clip(TURN_GAIN * error, -1.0, 1.0) * fade
    v_ref = dom.speed_cap(domain, x, y) * np.clip(np.cos(error), 0.0, 1.0) ** 2
    v_ref = np.where(in_last_phase, np.minimum(v_ref, STOP_GAIN * distance), v_ref)
    u1 = np.clip(SPEED_GAIN * (v_ref - v), -1.0, 1.0)
    return np.stack([u1, u2], axis=1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def sample_phase_states(domain: dom.Domain, phase: int, rng: np.random.Generator) -> np.ndarray:
    """States around the phase's stretch of the route, in free space, near the phase's region."""
    arc = _route_arc(domain)
    dense = np.linspace(0.0, arc[-1], 4000)
    points = route_point(domain, dense)
    on_phase = dom.phase_index(domain, points[:, 0], points[:, 1]) == phase
    s_lo, s_hi = dense[on_phase].min() - REGION_MARGIN, dense[on_phase].max() + REGION_MARGIN
    headings = dom.route_headings(domain)
    segment_of = np.clip(np.searchsorted(arc, dense, side="right") - 1, 0, len(headings) - 1)

    samples = []
    while sum(len(s) for s in samples) < SAMPLES_PER_PHASE:
        s = rng.uniform(s_lo, s_hi, SAMPLES_PER_PHASE)
        xy = route_point(domain, s) + rng.uniform(-LATERAL_SPREAD, LATERAL_SPREAD, (len(s), 2))
        heading = headings[segment_of[np.clip(np.searchsorted(dense, s), 0, len(dense) - 1)]]
        theta = heading + rng.uniform(-HEADING_SPREAD, HEADING_SPREAD, len(s))
        v = rng.uniform(*SPEED_RANGE, len(s))
        keep = dom.in_free_space(domain, xy[:, 0], xy[:, 1])
        samples.append(np.column_stack([xy, v, theta])[keep])
    return np.concatenate(samples)[:SAMPLES_PER_PHASE]


def make_network() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(4, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, 2), torch.nn.Tanh(),
    )


def train_network(states: np.ndarray, controls: np.ndarray) -> tuple[torch.nn.Module, float]:
    """Full-batch MSE fit; returns the network and its final training MSE."""
    net = make_network()
    inputs = torch.as_tensor(states, dtype=torch.float32)
    targets = torch.as_tensor(controls, dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = torch.mean((net(inputs) - targets) ** 2)
        loss.backward()
        optimizer.step()
        schedule.step()
    return net, float(loss)


def export_network(net: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.zeros(1, 4), str(path), input_names=["state"], output_names=["u"], dynamo=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the two-room NSBT's sub-goal networks.")
    p.add_argument("--config", default=str(dom.DEFAULT_CONFIG), help="two_rooms_domain_config.yaml")
    p.add_argument("--out", default=str(_HERE / "networks"), help="output directory for <phase>.onnx")
    p.add_argument("--phases", nargs="+", default=None, help="train only these sub-goals (default: all)")
    args = p.parse_args()

    domain = dom.load_domain(args.config)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    for phase, name in enumerate(domain.phase_names):
        # every phase draws its samples, so a subset trains exactly as in a full run
        states = sample_phase_states(domain, phase, rng)
        if args.phases and name not in args.phases:
            continue
        net, mse = train_network(states, expert(domain, states))
        export_network(net, Path(args.out) / f"{name}.onnx")
        print(f"{name}: {len(states)} samples, training MSE {mse:.5f}")


if __name__ == "__main__":
    main()
