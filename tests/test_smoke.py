"""
Smoke tests: does the code run end to end on this machine, without MATLAB/CORA or nuXmv?

- every module imports;
- the closed loop (five ONNX networks + exact plant) flies the initial set's corners safely into the goal;
- the committed CORA contracts load, cannot block, and turn both trees into nuXmv models;
- the committed nuXmv results all say INVAR=true;
- the figure and RQ2 scripts run on a few runs.

The deeper checks are in tests/two_rooms_NAV/. A real nuXmv run is in tests/two_rooms_NAV/test_contract_guards.py
(set BEHAVERIFY_SLOW=1 and put nuXmv at nuXmv_DL/bin/nuXmv), and test_smoke_nuxmv below runs it if nuXmv is there.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "two_rooms_NAV"
for _p in (EXAMPLE, ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_compositional_pipeline as rp  # noqa: E402
import simulate_two_rooms as sim  # noqa: E402
import two_rooms_domain as dom  # noqa: E402
import verify_two_rooms_contracts as vc  # noqa: E402

CONTRACTS = EXAMPLE / "contracts" / "cora" / "two_rooms.json"
CONTRACTS_DIST = EXAMPLE / "contracts" / "cora" / "two_rooms_dist_0.001.json"
TREES = [EXAMPLE / "two_rooms_nav.tree", EXAMPLE / "two_rooms_nav_hysteresis.tree"]
NUXMV = ROOT / "nuXmv_DL" / "bin" / "nuXmv"


def test_modules_import():
    from pipeline.symbolic.nuxmv.run_nuxmv_verification import run_nuxmv  # noqa: F401
    from pipeline.write_pipeline_report import write_report  # noqa: F401
    import plot_two_rooms_legs  # noqa: F401
    import plot_perturbed_legs  # noqa: F401
    import intertick_clearance  # noqa: F401
    assert callable(rp.conv.dsl_with_subgoal_contracts_to_nuxmv)


def test_closed_loop_corners_reach_goal_safely():
    domain = dom.load_domain()
    controller = sim.network_controller(domain, EXAMPLE / "networks")
    corners = sim.sample_initial_states(domain, np.random.default_rng(0))[:4]
    summary = sim.summarize(domain, sim.simulate(domain, controller, corners))
    assert summary["left_free_space"] == 0
    assert summary["phase_order_wrong"] == 0
    assert summary["not_in_goal_at_horizon"] == 0


@pytest.mark.parametrize("contracts", [CONTRACTS, CONTRACTS_DIST], ids=["nominal", "dist_0.001"])
def test_contracts_are_verified_and_cannot_block(contracts):
    data = json.loads(contracts.read_text(encoding="utf-8"))
    assert data["status"] == "VERIFIED"
    assert [c["name"] for c in data["contracts"]] == [p["name"] for p in vc.load_config()["phases"]]
    cfg = vc.load_config()
    assert rp.conv.check_guarantees_satisfiable(data["contracts"], rp.sub_goals_from_config(cfg),
                                                rp.specification_from_config(cfg)) == []


@pytest.mark.parametrize("tree", TREES, ids=lambda t: t.stem)
def test_smv_generation(tree, tmp_path):
    cfg = vc.load_config()
    smv = tmp_path / "model.smv"
    rp.conv.dsl_with_subgoal_contracts_to_nuxmv(
        str(ROOT / "metamodel" / "behaverify.tx"), str(tree), str(smv), str(CONTRACTS),
        rp.sub_goals_from_config(cfg), rp.conv.PlantInterface(**rp._pcfg["plant"]),
        rp.specification_from_config(cfg))
    text = smv.read_text(encoding="utf-8")
    assert "INVARSPEC" in text and "contract_phase" in text


def test_committed_nuxmv_results_are_true():
    reports = sorted((EXAMPLE / "results" / "compositional").glob("*/pipeline_report.json"))
    assert len(reports) == 4
    for report in reports:
        assert json.loads(report.read_text(encoding="utf-8"))["verdict"] == "INVAR=true", report


def test_intertick_script_runs():
    out = subprocess.run([sys.executable, "intertick_clearance.py", "--runs", "4", "--inner-points", "9",
                          "--latency-ticks", "1"], cwd=EXAMPLE, check=True, capture_output=True, text=True).stdout
    assert "smallest clearance" in out and "latency 1 ticks" in out


def test_figure_script_runs(tmp_path):
    subprocess.run([sys.executable, "plot_two_rooms_legs.py", "--output", str(tmp_path / "legs")],
                   cwd=EXAMPLE, check=True, capture_output=True)
    assert (tmp_path / "legs.png").stat().st_size > 0


@pytest.mark.skipif(not NUXMV.exists(), reason="nuXmv not found at nuXmv_DL/bin/nuXmv")
def test_smoke_nuxmv(tmp_path):
    """Full SMV generation + nuXmv (MathSAT IC3) from the committed contracts; about 5 minutes."""
    subprocess.run([sys.executable, "run_compositional_pipeline.py", "--output", str(tmp_path),
                    "--skip-contracts", "--contracts", str(CONTRACTS)], cwd=EXAMPLE, check=True)
    report = json.loads((tmp_path / "pipeline_report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "INVAR=true"
