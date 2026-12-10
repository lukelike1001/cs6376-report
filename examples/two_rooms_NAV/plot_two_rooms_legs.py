"""
plot_two_rooms_legs.py

The two-room NAV example with its five CORA-verified legs (sub-goals), in the
style of the discrete two-room figure in the report (fonts,
colours, walls, sets, legend): each sub-goal's region shaded in its colour,
the merged CORA contracts' per-tick position boxes filled in it, the exit
lines dashed, and simulated runs (networks in float64, exact plant) in black.

Usage (from two_rooms_NAV/):
  python plot_two_rooms_legs.py [--contracts contracts/cora/two_rooms.json] [--output two_rooms_legs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import simulate_two_rooms as sim
import two_rooms_domain as dom

_HERE = Path(__file__).parent.resolve()

# Style of the discrete two-room figure, with five network colours
COLORS = {"room1": "#4c8be0", "corridor": "#2aa198", "doorway": "#f0a020", "room2_upper": "#d6608a",
          "room2_goal": "#8e6bc8"}
LABELS = {"room1": r"$\mathcal{N}_1$ (Room 1)", "corridor": r"$\mathcal{N}_2$ (corridor)",
          "doorway": r"$\mathcal{N}_3$ (doorway)", "room2_upper": r"$\mathcal{N}_4$ (Room 2, upper)",
          "room2_goal": r"$\mathcal{N}_5$ (Room 2, to goal)"}
REGION_ALPHA = 0.22
OBST, OBST_EDGE = "#f08a8a", "#b04a4a"
GOAL, GOAL_EDGE = "#74c476", "#3a8a3a"
INK = "#111111"
XLIM, YLIM = (0.9, 11.3), (0.9, 12.1)
FIGSIZE = (6.9, 7.2)
RES = 0.01          # m, raster for walls and regions
RUNS_SHOWN = 12     # the 4 corners of the initial set and 8 random runs
INNER = 10          # points per period on the exact plant solution


def _runs(pos: np.ndarray) -> list[tuple[float, float]]:
    """The contiguous stretches of sorted raster positions, as (start, end)."""
    if pos.size == 0:
        return []
    breaks = np.where(np.diff(pos) > 1.5 * RES)[0]
    starts = np.concatenate([[pos[0]], pos[breaks + 1]])
    ends = np.concatenate([pos[breaks], [pos[-1]]])
    return list(zip(starts, ends))


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 12, "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def rasters(domain: dom.Domain):
    xs = np.arange(XLIM[0], XLIM[1] + RES, RES)
    ys = np.arange(YLIM[0], YLIM[1] + RES, RES)
    X, Y = np.meshgrid(xs, ys)
    free = dom.in_free_space(domain, X.ravel(), Y.ravel()).reshape(X.shape)
    region = np.where(free, dom.phase_index(domain, X.ravel(), Y.ravel()).reshape(X.shape), -1)
    return xs, ys, free, region


def dense_paths(domain: dom.Domain, result: dict, runs: list[int]) -> np.ndarray:
    """Positions of the chosen runs at INNER points per period, on the exact plant solution."""
    net = sim.network_controller(domain, _HERE / "networks")
    states, phases = result["states"], result["phases"]
    pts = []
    for k in range(phases.shape[0]):
        s = states[k, runs]
        u = np.empty((len(runs), 2))
        for p in np.unique(phases[k, runs]):
            rows = phases[k, runs] == p
            u[rows] = net(p, s[rows])
        for t in np.linspace(0.0, domain.control_period, INNER, endpoint=False):
            pts.append(dom.plant_step(s, u, domain.control_period, t)[:, :2])
    pts.append(states[-1, runs, :2])
    return np.array(pts)                          # (points, runs, 2)


def draw_world(ax, domain: dom.Domain, contracts: list[dict], tube_alpha: float = 1.0, labels: bool = True,
               tube_color: str | None = None) -> None:
    """Regions, walls, hand-off lines, the contracts' per-tick boxes, the goal and initial sets, and the frame."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    names = domain.phase_names
    names = domain.phase_names
    xs, ys, free, region = rasters(domain)

    # where each network is used (the tree's region rule, first match wins)
    ax.imshow(np.ma.masked_less(region, 0), origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]),
              cmap=ListedColormap([COLORS[n] for n in names]), vmin=0, vmax=len(names) - 1,
              alpha=REGION_ALPHA, interpolation="nearest", zorder=0.5)
    # walls: everything that is not free space
    ax.contourf(xs, ys, free.astype(float), levels=[-1, 0.5], colors=[OBST], zorder=1)
    ax.contour(xs, ys, free.astype(float), levels=[0.5], colors=OBST_EDGE, linewidths=0.8, zorder=1.1)

    # each exit line where sub-goal i actually hands over to i + 1: sub-goal i on one side, i + 1 on the other
    for i, name in enumerate(names[:-1]):
        field = next(p for p in CFG["phases"] if p["name"] == name)["exits_through"]
        bound = domain.phase_regions[i][field]
        if field == "y_min":
            r = int(round((bound - ys[0]) / RES))
            on = (region[r + 2] == i) & (region[r - 2] == i + 1)
            pos = xs[on]
            segs = [([a, b], [bound, bound]) for a, b in _runs(pos)]
        else:
            c = int(round((bound - xs[0]) / RES))
            on = (region[:, c + 2] == i) & (region[:, c - 2] == i + 1)
            pos = ys[on]
            segs = [([bound, bound], [a, b]) for a, b in _runs(pos)]
        for sx, sy in segs:
            ax.plot(sx, sy, "--", color=INK, lw=0.9, zorder=5)

    # CORA: each contract's per-tick position boxes (merged over the 16 chains) and its hand-off box
    for c in contracts:
        color = tube_color or COLORS[c["name"]]
        for b in c["stay_positions"]:
            lo, hi = b["lower"], b["upper"]
            # an edge in the same colour keeps the thinnest boxes (a few mm) visible
            ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc=color, ec=color, lw=1.6,
                                   alpha=tube_alpha, zorder=4.5))
        if "exit_set" in c:
            lo, hi = c["exit_set"]["lower"], c["exit_set"]["upper"]
            ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc=color, ec=INK, lw=0.6,
                                   alpha=tube_alpha, zorder=4.6))

    # goal and initial sets
    g_lo, g_hi = domain.goal_lower, domain.goal_upper
    ax.add_patch(Rectangle((g_lo[0], g_lo[1]), g_hi[0] - g_lo[0], g_hi[1] - g_lo[1], fc=GOAL, ec=GOAL_EDGE, lw=0.9,
                           zorder=2))
    i_lo, i_hi = domain.initial_lower, domain.initial_upper
    ax.add_patch(Rectangle((i_lo[0], i_lo[1]), i_hi[0] - i_lo[0], i_hi[1] - i_lo[1], fc="none", ec=INK, lw=1.2,
                           zorder=6))

    if not labels:
        return
    ax.text(6.5, 11.45, "Room 1", ha="center", va="center", fontsize=17, style="italic", color="#333", zorder=7)
    ax.text(8.6, 6.55, "Room 2", ha="center", va="center", fontsize=17, style="italic", color="#333", zorder=7)
    ax.annotate("doorway", (6.175, 6.825), (3.3, 7.05), fontsize=15, color="#333", va="center",
                arrowprops=dict(arrowstyle="-", color="#555", lw=0.7), zorder=7)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")


def draw(domain: dom.Domain, contracts: list[dict], paths: np.ndarray, out: Path) -> None:
    from matplotlib.colors import ListedColormap
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    plt = setup()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    names = domain.phase_names
    draw_world(ax, domain, contracts)
    # simulated runs
    for i in range(paths.shape[1]):
        ax.plot(paths[:, i, 0], paths[:, i, 1], color=INK, lw=0.35, zorder=4.8)   # inside the boxes
        ax.plot(paths[0, i, 0], paths[0, i, 1], ".", color=INK, ms=2.5, zorder=6)


    pairs = [(Patch(fc=GOAL, ec=GOAL_EDGE), "Goal set"), (Patch(fc=OBST, ec=OBST_EDGE), "Obstacles")]
    pairs += [(Patch(fc=COLORS[n], alpha=min(1.0, REGION_ALPHA * 2.2)), LABELS[n] + " used") for n in names]
    pairs += [(tuple(Patch(fc=COLORS[n], lw=0) for n in names), "CORA contract (per tick)"),
              (Line2D([], [], color=INK, lw=0.8, ls="--"), "Hand-off line"),
              (Line2D([], [], color=INK, lw=0.8), "Simulations"),
              (Patch(fc="none", ec=INK), "Initial set")]
    ax.legend([h for h, _ in pairs], [label for _, label in pairs],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower right", fontsize=10.5,
              framealpha=1.0, edgecolor=INK, fancybox=False)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=220)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


CFG = json.loads(json.dumps(__import__("yaml").safe_load(open(_HERE / "two_rooms_domain_config.yaml",
                                                               encoding="utf-8"))))


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the two rooms with the five CORA-verified legs.")
    p.add_argument("--contracts", default=str(_HERE / "contracts" / "cora" / "two_rooms.json"))
    p.add_argument("--output", default=str(_HERE / "two_rooms_legs"))
    args = p.parse_args()
    domain = dom.load_domain()
    contracts = json.loads(Path(args.contracts).read_text(encoding="utf-8"))["contracts"]
    initial = sim.sample_initial_states(domain, np.random.default_rng(0))
    result = sim.simulate(domain, sim.network_controller(domain, _HERE / "networks"), initial)
    runs = list(range(RUNS_SHOWN))
    draw(domain, contracts, dense_paths(domain, result, runs), Path(args.output))
    print(f"wrote {args.output}.png and .pdf")


if __name__ == "__main__":
    main()
