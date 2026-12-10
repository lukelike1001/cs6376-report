"""
Regression tests for the guards that keep the two-room proof from passing
vacuously or on mismatched inputs:

- the nuXmv generator refuses contracts that can block (a state with no
  successor would make every INVARSPEC hold vacuously beyond it);
- the chain merge refuses chains that do not link up or do not cover the
  initial set;
- a hand-off box's upper face is open only where it lies on the exit line;
- the hysteresis tree differs from the verified tree only in the region rule.

The two nuXmv mutation tests (about 3 min each) run only with
BEHAVERIFY_SLOW=1: a goal moved off the contracts' goal must give false, and
the hysteresis tree must give true with the same contracts.
"""

from __future__ import annotations

import copy
import difflib
import json
import os
import sys
from pathlib import Path

import pytest

_TBA = Path(__file__).resolve().parents[2]
_EXAMPLE = _TBA / "examples" / "two_rooms_NAV"
for _p in (_EXAMPLE, _TBA / "src", _TBA):
    sys.path.insert(0, str(_p))

import run_compositional_pipeline as rp  # noqa: E402
import verify_two_rooms_contracts as vc  # noqa: E402

conv = rp.conv
CFG = vc.load_config()
CONTRACTS = json.loads((_EXAMPLE / "contracts" / "cora" / "two_rooms.json").read_text(encoding="utf-8"))["contracts"]
SUB_GOALS = rp.sub_goals_from_config(CFG)
SPEC = rp.specification_from_config(CFG)
CHAIN_DIR = _EXAMPLE / "contracts" / "cora" / "two_rooms_chains"


def _blocks(contracts):
    return conv.check_guarantees_satisfiable(contracts, SUB_GOALS, SPEC)


def test_verified_contracts_cannot_block():
    assert _blocks(CONTRACTS) == []


def test_handoff_on_the_wrong_side_of_the_exit_line_blocks():
    bad = copy.deepcopy(CONTRACTS)
    doorway = bad[2]                       # exits through y < 6.5
    doorway["exit_set"]["lower"][1], doorway["exit_set"]["upper"][1] = 6.6, 6.7
    assert _blocks(bad)
    with pytest.raises(ValueError, match="can block"):
        conv.patch_smv("", bad, SUB_GOALS, rp.conv.PlantInterface(**rp._pcfg["plant"]), SPEC)


def test_handoff_in_a_wall_blocks():
    bad = copy.deepcopy(CONTRACTS)
    bad[0]["exit_set"]["lower"][0], bad[0]["exit_set"]["upper"][0] = 0.1, 0.2
    assert _blocks(bad)


def test_last_stay_boxes_off_the_goal_block():
    bad = copy.deepcopy(CONTRACTS)
    for box in bad[-1]["stay_positions"]:
        box["lower"][0] += 1.0
        box["upper"][0] += 1.0
    assert _blocks(bad)


def _chains():
    chains = {}
    for label, _ in vc.split_initial_set(CFG):
        chain = json.loads((CHAIN_DIR / f"piece_{label}.json").read_text(encoding="utf-8"))
        chain["proof_sec"] = 0.0
        chains[label] = chain
    return chains


def test_merge_reproduces_the_committed_contracts():
    pieces = dict(vc.split_initial_set(CFG))
    merged = vc.merge_chains(_chains(), CFG, pieces)
    assert merged["status"] == vc.VERIFIED, merged["failure"]
    strip = lambda cs: [{k: v for k, v in c.items() if k != "wall_sec"} for c in cs]  # noqa: E731
    assert strip(merged["contracts"]) == strip(CONTRACTS)


def test_merge_rejects_a_chain_that_does_not_link_up():
    chains = _chains()
    vc._as_list(chains["1_1"]["contracts"])[1]["exit_set"]["upper"][0] += 0.5
    merged = vc.merge_chains(chains, CFG, dict(vc.split_initial_set(CFG)))
    assert merged["status"] != vc.VERIFIED and "hand-off" in merged["failure"]


def test_merge_rejects_a_missing_piece():
    chains = _chains()
    pieces = dict(vc.split_initial_set(CFG))
    del chains["2_2"], pieces["2_2"]
    merged = vc.merge_chains(chains, CFG, pieces)
    assert merged["status"] != vc.VERIFIED and "split" in merged["failure"]


def test_handoff_face_is_open_only_on_the_exit_line():
    regions = [p["region"] for p in CFG["phases"]]
    line = ("y_min", 7.8)                  # room1 -> corridor
    on_line = {"lower": [8.0, 7.6], "upper": [8.2, 7.8]}
    assert vc.possible_regions(on_line, regions, line) == {1}
    assert vc.possible_regions(on_line, regions) == {0, 1}   # closed: y = 7.8 is room1
    below = {"lower": [8.0, 7.6], "upper": [8.2, 7.79]}
    assert vc.possible_regions(below, regions, line) == {1}


def test_hysteresis_tree_changes_only_the_region_rule():
    plain = (_EXAMPLE / "two_rooms_nav.tree").read_text(encoding="utf-8").splitlines()
    hyst = (_EXAMPLE / "two_rooms_nav_hysteresis.tree").read_text(encoding="utf-8").splitlines()
    diff = [line for line in difflib.unified_diff(plain, hyst, lineterm="", n=0)
            if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    removed = [line[1:] for line in diff if line.startswith("-")]
    # only the region rule's cases go, and the last constant line (it gains a comma)
    assert all("case {" in line or "goal_y_max := 3.9" in line for line in removed), removed
    assert sum("case {" in line for line in removed) == 4
    assert any("region_hysteresis := " in line for line in diff)


def _nuxmv(tmp_path: Path, tree_text: str) -> str | None:
    from pipeline.symbolic.nuxmv.run_nuxmv_verification import run_nuxmv
    tree = _EXAMPLE / f"_test_{tmp_path.name}.tree"   # the tree names its networks relative to the example
    tree.write_text(tree_text, encoding="utf-8")
    try:
        smv = tmp_path / "model.smv"
        conv.dsl_with_subgoal_contracts_to_nuxmv(
            str(_TBA / "metamodel" / "behaverify.tx"), str(tree), str(smv),
            str(_EXAMPLE / "contracts" / "cora" / "two_rooms.json"), SUB_GOALS,
            conv.PlantInterface(**rp._pcfg["plant"]), SPEC)
    finally:
        tree.unlink()
    paths = rp._pcfg["paths"]
    result = run_nuxmv({"nuxmv_bin": (_EXAMPLE / paths["nuxmv_bin"]).resolve(),
                        "nuxmv_cmd": (_EXAMPLE / paths["nuxmv_cmd"]).resolve(),
                        "smv_path": smv, "nuxmv_out_path": tmp_path / "out.txt"})
    return result["invarspec"]


slow = pytest.mark.skipif(os.environ.get("BEHAVERIFY_SLOW") != "1", reason="nuXmv run; set BEHAVERIFY_SLOW=1")


@slow
def test_goal_off_the_contracts_is_false(tmp_path):
    tree = (_EXAMPLE / "two_rooms_nav.tree").read_text(encoding="utf-8")
    moved = tree.replace("goal_x_min := 3.25, goal_x_max := 3.9", "goal_x_min := 7.25, goal_x_max := 7.9")
    assert moved != tree
    assert _nuxmv(tmp_path, moved) == "false"


@slow
def test_hysteresis_tree_is_verified(tmp_path):
    assert _nuxmv(tmp_path, (_EXAMPLE / "two_rooms_nav_hysteresis.tree").read_text(encoding="utf-8")) == "true"
