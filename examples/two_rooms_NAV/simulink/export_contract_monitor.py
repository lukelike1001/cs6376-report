"""
export_contract_monitor.py

Writes contract_monitor.json for check_contracts.m: the merged CORA contracts
(../contracts/cora/two_rooms.json) plus each sub-goal's exit line (the region
bound named by exits_through in ../two_rooms_domain_config.yaml), so MATLAB can
check a simulated run against the contracts the way nuXmv's monitor does.

Usage (from two_rooms_NAV/simulink/):
  python export_contract_monitor.py
  python export_contract_monitor.py --contracts ../contracts/cora/two_rooms_dist.json --output contract_monitor_dist.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

_HERE = Path(__file__).parent.resolve()
_DIM = {"x_min": 1, "y_min": 2}           # 1-based, as in MATLAB


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--contracts", default=str(_HERE.parent / "contracts" / "cora" / "two_rooms.json"))
    p.add_argument("--output", default=str(_HERE / "contract_monitor.json"))
    args = p.parse_args()
    cfg = yaml.safe_load(open(_HERE.parent / "two_rooms_domain_config.yaml", encoding="utf-8"))
    contracts = json.load(open(args.contracts, encoding="utf-8"))
    if contracts["status"] != "VERIFIED":
        raise SystemExit(f"{args.contracts} is not VERIFIED: {contracts.get('failure')}")
    subgoals = []
    for phase, contract in zip(cfg["phases"], contracts["contracts"]):
        assert phase["name"] == contract["name"], (phase["name"], contract["name"])
        bound = phase.get("exits_through")
        subgoals.append({
            "name": phase["name"],
            "exit_dim": _DIM[bound] if bound else 0,
            "exit_bound": phase["region"][bound] if bound else 0.0,
            "contract": contract,
        })
    out = {"goal_lower": cfg["goal_set"]["lower"], "goal_upper": cfg["goal_set"]["upper"],
           "horizon_steps": cfg["plant"]["horizon_steps"], "subgoals": subgoals,
           "control_disturbance": contracts["contracts"][0].get("control_disturbance", [0.0, 0.0]),
           "contracts_file": Path(args.contracts).name}
    path = Path(args.output)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}: {len(subgoals)} sub-goal contracts")


if __name__ == "__main__":
    main()
