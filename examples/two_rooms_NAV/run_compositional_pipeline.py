"""
run_compositional_pipeline.py

End-to-end compositional verification pipeline for the two-room NSBT.

Stages:
  1. [CONTRACTS]  Prove one reach-avoid contract per sub-goal with CORA (network + plant)
  2. [SMV]        Convert two_rooms_nav.tree + contracts → contract-based nuXmv SMV
  3. [VERIFY]     Run nuXmv (MathSAT IC3) to check the tree's INVARSPEC
  4. [REPORT]     Write pipeline_report.json with per-step metrics and verdicts

Usage (from examples/two_rooms_NAV/):

  python run_compositional_pipeline.py \\
      --output results/compositional/cora \\
      --contracts contracts/cora/two_rooms.json [--skip-contracts] [--matlab /path/to/matlab]

All defaults are read from pipeline_filepaths_config.yaml.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).parent.resolve()
_TBA  = (_HERE / "../../").resolve()   # repository root

for path in (_TBA, _TBA / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import dsl_with_subgoal_contracts_to_nuxmv as conv  # noqa: E402
from pipeline.symbolic.nuxmv.run_nuxmv_verification import run_nuxmv  # noqa: E402
from pipeline.write_pipeline_report                import write_report  # noqa: E402
import verify_two_rooms_contracts as _vc  # noqa: E402

_POSITION_INDEX = {"x_min": 0, "y_min": 1}


def _load_pipeline_config(path: Path = _HERE / "pipeline_filepaths_config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_pcfg  = _load_pipeline_config()
_paths = _pcfg["paths"]


def _default_path(key: str) -> str:
    return str((_HERE / _paths[key]).resolve())


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compositional verification of the two-room NSBT.")
    p.add_argument("--output",    required=True, help="Output directory")
    p.add_argument("--contracts", default=None, help="Contracts JSON (default: output_dir/contracts.json)")
    p.add_argument("--skip-contracts", action="store_true", help="Skip Step 1 and use an existing contracts JSON")
    p.add_argument("--tree",      default=_default_path("tree"))
    p.add_argument("--config",    default=_default_path("domain_config"))
    p.add_argument("--networks",  default=_default_path("networks"))
    p.add_argument("--nuxmv",     default=_default_path("nuxmv_bin"))
    p.add_argument("--nuxmv-cmd", default=_default_path("nuxmv_cmd"), dest="nuxmv_cmd")
    p.add_argument("--metamodel", default=_default_path("metamodel"))
    p.add_argument("--matlab",    default=_paths["matlab_bin"])
    p.add_argument("--cora-dir",  default=_paths["cora_dir"], dest="cora_dir")
    return p


def setup(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "tree_path":      Path(args.tree).resolve(),
        "contracts_path": Path(args.contracts).resolve() if args.contracts else output_dir / "contracts.json",
        "smv_path":       output_dir / "two_rooms_contracts.smv",
        "nuxmv_out_path": output_dir / "nuxmv_output.txt",
        "report_path":    output_dir / "pipeline_report.json",
        "config_path":    Path(args.config).resolve(),
        "network_dir":    Path(args.networks).resolve(),
        "nuxmv_bin":      Path(args.nuxmv).resolve(),
        "nuxmv_cmd":      Path(args.nuxmv_cmd).resolve(),
        "metamodel":      Path(args.metamodel).resolve(),
        "matlab_bin":     args.matlab,
        "cora_dir":       args.cora_dir,
        "skip_contracts": args.skip_contracts,
    }


def sub_goals_from_config(domain_cfg: dict[str, Any]) -> list[conv.SubGoal]:
    sub_goals = []
    for phase in domain_cfg["phases"]:
        bound = phase.get("exits_through")
        sub_goals.append(conv.SubGoal(
            name=phase["name"],
            exit_dim=_POSITION_INDEX[bound] if bound else None,
            exit_bound=phase["region"][bound] if bound else None,
        ))
    return sub_goals


def specification_from_config(domain_cfg: dict[str, Any]) -> conv.Specification:
    return conv.Specification(
        initial_lower=domain_cfg["initial_set"]["lower"],
        initial_upper=domain_cfg["initial_set"]["upper"],
        goal_lower=domain_cfg["goal_set"]["lower"],
        goal_upper=domain_cfg["goal_set"]["upper"],
        free_space=domain_cfg["free_space"],
    )


def run_contract_stage(ctx: dict[str, Any], domain_cfg: dict[str, Any]) -> dict[str, Any]:
    if ctx["skip_contracts"]:
        print("\n[1/3] SUB-GOAL CONTRACTS — skipped (using existing JSON)")
        return {"wall_sec": 0.0, "skipped": True}
    return _vc.run_verification({"domain_config": domain_cfg, "network_dir": ctx["network_dir"],
                                 "output_path": ctx["contracts_path"], "matlab_bin": ctx["matlab_bin"],
                                 "cora_dir": ctx["cora_dir"]})


def run_smv_stage(ctx: dict[str, Any], domain_cfg: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 60)
    print("[2/3] SMV GENERATION")
    print("=" * 60)
    t0 = time.perf_counter()
    conv.dsl_with_subgoal_contracts_to_nuxmv(
        metamodel_file=str(ctx["metamodel"]),
        tree_file=str(ctx["tree_path"]),
        output_file=str(ctx["smv_path"]),
        contracts_file=str(ctx["contracts_path"]),
        sub_goals=sub_goals_from_config(domain_cfg),
        plant=conv.PlantInterface(**_pcfg["plant"]),
        spec=specification_from_config(domain_cfg),
    )
    return {"wall_sec": round(time.perf_counter() - t0, 3), "smv_bytes": ctx["smv_path"].stat().st_size}


def main() -> None:
    args = _build_parser().parse_args()
    start = time.perf_counter()
    ctx = setup(args)
    domain_cfg = _vc.load_config(ctx["config_path"])
    steps = {
        "contracts":          run_contract_stage(ctx, domain_cfg),
        "smv_generation":     run_smv_stage(ctx, domain_cfg),
        "nuxmv_verification": run_nuxmv(ctx),
    }
    write_report(ctx["report_path"], steps=steps, total_wall_sec=time.perf_counter() - start,
                 extra={"tree_path": str(ctx["tree_path"]), "contracts_path": str(ctx["contracts_path"])})


if __name__ == "__main__":
    main()
