"""
plot_perturbed_legs.py

The five-leg figure (plot_two_rooms_legs.py) under the faults the Simulink
study injects: one panel per fault, each with the same 12 runs simulated in
Simulink (simulink/export_perturbed_paths.m), coloured by the network the tree
ran at that moment, so a sub-goal flip shows as a colour change. The nominal
CORA contracts are the grey tube: a run outside it is no longer covered by the
proof. A cross marks where a run's centre enters a wall. Each panel's caption
gives the counts over all 204 runs of that setting (simulink/results/*.csv).

Usage (from two_rooms_NAV/):
  python plot_perturbed_legs.py [--output two_rooms_legs_perturbed]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import plot_two_rooms_legs as legs
import two_rooms_domain as dom

_HERE = Path(__file__).parent.resolve()
_RESULTS = _HERE / "simulink" / "results"
TUBE = "#7a7a7a"
ZOOM = ((5.55, 8.95), (6.25, 8.0))     # the corridor and the doorway turn, drawn as an inset

# panel label in export_perturbed_paths.m -> (results csv, family, value) for the 204-run counts
STATS = {
    "Ideal (verified model)": None,
    "Latency 0.3 s": ("long_latency.csv", "delay", 0.3),
    "Latency 0.6 s": ("long_latency.csv", "delay", 0.6),
    "Actuator lag \\tau = 0.5 s": ("sweep.csv", "tau", 0.5),
    "Position noise \\pm10 cm": ("sweep.csv", "pos_noise", 0.1),
    "Control disturbance \\pm0.25": ("udist.csv", "udist", 0.25),
}
TITLES = {
    "Ideal (verified model)": "Ideal (the verified model)",
    "Latency 0.3 s": "Latency 0.3 s",
    "Latency 0.6 s": "Latency 0.6 s",
    "Actuator lag \\tau = 0.5 s": r"Actuator lag $\tau$ = 0.5 s",
    "Position noise \\pm10 cm": r"Position noise $\pm$10 cm",
    "Control disturbance \\pm0.25": r"Control disturbance $\pm$0.25",
}


def counts(label: str) -> dict[str, int]:
    keys = ("centre_entered_wall", "contract_violations", "subgoal_order_violations", "runs")
    if STATS[label] is None:
        ideal = json.loads((_RESULTS / "ideal.json").read_text(encoding="utf-8"))
        return {k: int(ideal[k]) for k in keys}
    name, family, value = STATS[label]
    with open(_RESULTS / name, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["family"] == family and abs(float(row["value"]) - value) < 1e-12:
                return {k: int(float(row[k])) for k in keys}
    raise KeyError(label)


def main() -> None:
    from matplotlib.collections import LineCollection
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--paths", default=str(_RESULTS / "perturbed_paths.json"))
    p.add_argument("--output", default=str(_HERE / "two_rooms_legs_perturbed"))
    args = p.parse_args()

    domain = dom.load_domain()
    contracts = json.loads((_HERE / "contracts" / "cora" / "two_rooms.json").read_text(encoding="utf-8"))["contracts"]
    panels = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    names = domain.phase_names
    colors = [legs.COLORS[n] for n in names]

    def draw_runs(ax, runs, lw):
        for run in runs:
            xy = np.column_stack([run["x"], run["y"]])
            phase = np.asarray(run["phase"], dtype=int) - 1
            if run.get("crash"):
                # the simulation goes on through the wall; draw the run only up to where it enters it
                stop = int(np.argmin(np.hypot(xy[:, 0] - run["crash"][0], xy[:, 1] - run["crash"][1])))
                xy, phase = xy[:stop + 1], phase[:stop + 1]
            segs = np.stack([xy[:-1], xy[1:]], axis=1)
            ax.add_collection(LineCollection(segs, colors=[colors[k] for k in phase[:-1]], linewidths=lw,
                                             zorder=5.5))
            ax.plot(xy[0, 0], xy[0, 1], ".", color=legs.INK, ms=2.5, zorder=6)
            if run.get("crash"):
                ax.plot(run["crash"][0], run["crash"][1], "x", color="#b00000", ms=9, mew=2.2, zorder=8)

    plt = legs.setup()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.6))
    for ax, panel in zip(axes.ravel(), panels):
        runs = panel["runs"] if isinstance(panel["runs"], list) else [panel["runs"]]
        legs.draw_world(ax, domain, contracts, tube_alpha=0.55, labels=False, tube_color=TUBE)
        draw_runs(ax, runs, 1.1)
        ax.set_xlim(*legs.XLIM)
        ax.set_ylim(*legs.YLIM)
        ax.set_aspect("equal")
        # zoom on the corridor and the doorway turn, over the empty wall east of Room 2
        ins = ax.inset_axes([0.535, 0.035, 0.445, 0.40])
        legs.draw_world(ins, domain, contracts, tube_alpha=0.55, labels=False, tube_color=TUBE)
        draw_runs(ins, runs, 1.3)
        ins.set_xlim(*ZOOM[0])
        ins.set_ylim(*ZOOM[1])
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        for spine in ins.spines.values():
            spine.set_edgecolor(legs.INK)
            spine.set_linewidth(1.0)
        ax.indicate_inset_zoom(ins, edgecolor=legs.INK, lw=0.8, alpha=0.9)
        c = counts(panel["label"])
        n = c["runs"]
        ax.set_title(TITLES[panel["label"]], fontsize=15, pad=6)
        ax.text(0.02, 0.02, f"of {n} runs:\ncrash {c['centre_entered_wall']}\n"
                f"outside the proof {c['contract_violations']}\nsub-goal flips {c['subgoal_order_violations']}",
                transform=ax.transAxes, fontsize=11.5, va="bottom", ha="left", zorder=9,
                bbox=dict(fc="white", ec=legs.INK, lw=0.6))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=9)

    pairs = [(Patch(fc=legs.GOAL, ec=legs.GOAL_EDGE), "Goal set"),
             (Patch(fc=legs.OBST, ec=legs.OBST_EDGE), "Obstacles"),
             (Patch(fc=TUBE, alpha=0.55), "Nominal CORA contracts"),
             (tuple(Line2D([], [], color=c, lw=2.2) for c in colors), "Simulink runs, by the network in use"),
             (Line2D([], [], ls="none", marker="x", color="#b00000", ms=9, mew=2.2), "Centre enters a wall"),
             (Line2D([], [], color=legs.INK, lw=0.8, ls="--"), "Hand-off line")]
    fig.legend([h for h, _ in pairs], [label for _, label in pairs],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower center", ncol=6, fontsize=12.5,
               framealpha=1.0, edgecolor=legs.INK, fancybox=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=2.2)
    out = Path(args.output)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"wrote {out}.png and .pdf")


if __name__ == "__main__":
    main()
