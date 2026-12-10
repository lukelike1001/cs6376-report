"""
dsl_with_spec_contract_to_nuxmv.py

Replace the plant of a BehaVerify-generated nuXmv SMV with one verified
reach-avoid contract, producing a contract-based SMV for compositional
verification of NSBTs with continuous dynamics (e.g. the ARCH-COMP NAV
benchmark).

The contract covers the network and the plant together (nuXmv cannot represent
either); a closed-loop verifier such as CORA proves it:

    A: x(0) in initial set, and the network node ticks every control period
    G: position never in the obstacle, and in the goal set after the last period

Pipeline:
  1. Generate base SMV from the .tree file via dsl_to_nuxmv.
  2. Patch the SMV:
       a. Remove the placeholder init/next assignments of the plant variables
          (the plant becomes non-deterministic real variables).
       b. Inject INIT (initial set), a stutter TRANS when the network node is
          inactive, and the contract guarantee as TRANS constraints, enabled
          only if the start state satisfies the contract assumption.
       c. Evaluate the specifications on current-state (stage 0) values.

Soundness: every run of the closed loop satisfies the contract, so it is a run
of the patched SMV. An unverified contract, or an initial set outside its
assumption, leaves the plant unconstrained, so the specification fails rather
than holding vacuously.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

_SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SRC)

import dsl_to_nuxmv as _base  # noqa: E402 (intentional late import)

STAGE_0 = "_stage_0"
STAGE_1 = "_stage_1"
VERIFIED_STATUS = "VERIFIED"
ASSUMPTION_VAR = "contract_assumption_holds"

SPEC_START_MARKER = "--------------SPECIFICATIONS\n"
SPEC_END_MARKER = "--------------END OF SPECIFICATIONS\n"
NEXT_MODULE_MARKER = "\nMODULE define_nodes"


@dataclass(frozen=True)
class PlantInterface:
    """Names in the .tree model that the contract constrains."""

    state_vars: list[str]     # plant state, in contract coordinate order
    position_vars: list[str]  # state vars the obstacle and goal sets constrain
    step_var: str             # number of completed control periods
    active_node: str          # node whose tick applies one control period
    horizon_steps: int        # control periods until the goal must be reached


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_real(value: float) -> str:
    """Shortest decimal that round-trips the double (nuXmv reads it exactly)."""
    text = repr(float(value))
    return "0.0" if text == "-0.0" else text


def box_membership(variables: list[str], lower: list[float], upper: list[float]) -> str:
    """Componentwise lower <= variables <= upper."""
    bounds = []
    for var, lo, hi in zip(variables, lower, upper):
        if lo == hi:
            bounds.append(f"({var} = {format_real(lo)})")
        else:
            bounds.append(f"({var} >= {format_real(lo)}) & ({var} <= {format_real(hi)})")
    return " & ".join(bounds)


def _smv_names(names: list[str], use_next: bool = False) -> list[str]:
    return [f"next({n}{STAGE_0})" if use_next else f"{n}{STAGE_0}" for n in names]


# ---------------------------------------------------------------------------
# Contract constraints
# ---------------------------------------------------------------------------


def load_contract(path: str) -> dict[str, Any]:
    """Load a contract JSON written by verify_nav_spec_contract.m."""
    with open(path, encoding="utf-8") as f:
        contract = json.load(f)
    print(f"  Contract status: {contract['status']}")
    return contract


def build_constraints(contract: dict[str, Any], plant: PlantInterface,
                      initial_lower: list[float], initial_upper: list[float]) -> list[str]:
    """INIT, stutter TRANS, and the contract guarantee as TRANS constraints."""
    state = _smv_names(plant.state_vars)
    next_position = _smv_names(plant.position_vars, use_next=True)
    step = f"{plant.step_var}{STAGE_0}"
    active = f"{plant.active_node}.active"
    assumption = contract["assumption"]["initial_set"]
    guarantee = contract["guarantee"]

    # an unverified contract guarantees nothing
    assumption_holds = (box_membership(state, assumption["lower"], assumption["upper"])
                        if contract["status"] == VERIFIED_STATUS else "FALSE")
    obstacle = box_membership(next_position, guarantee["obstacle"]["lower"], guarantee["obstacle"]["upper"])
    goal = box_membership(next_position, guarantee["goal_set"]["lower"], guarantee["goal_set"]["upper"])
    unchanged = " & ".join(f"(next({v}) = {v})" for v in state)

    return [
        f"INIT {box_membership(state, initial_lower, initial_upper)};",
        f"INIT {ASSUMPTION_VAR} = ({assumption_holds});",
        f"TRANS !({active}) -> ({unchanged});",
        "-- contract guarantee: never in the obstacle ...",
        f"TRANS ({ASSUMPTION_VAR} & {active}) -> !({obstacle});",
        "-- ... and in the goal set after the last control period",
        f"TRANS ({ASSUMPTION_VAR} & {active} & ({step} = {plant.horizon_steps - 1})) -> ({goal});",
    ]


# ---------------------------------------------------------------------------
# SMV patch helpers
# ---------------------------------------------------------------------------


def remove_plant_assignments(smv: str, smv_var: str) -> str:
    """Remove the placeholder init(), next() and stage-1 DEFINE of one plant variable."""
    patterns = [
        r"        init\(" + re.escape(smv_var) + r"\) := [^\n]*;\n",
        r"        next\(" + re.escape(smv_var) + r"\) :=(?: [^\n]*;\n|\n            case\n.*?            esac;\n)",
    ]
    for pattern in patterns:
        smv, n = re.subn(pattern, "", smv, count=1, flags=re.DOTALL)
        if n == 0:
            raise ValueError(f"Placeholder assignment for '{smv_var}' not found (pattern {pattern!r}).")
    stage_1 = smv_var.replace(STAGE_0, STAGE_1)
    define = r"        " + re.escape(stage_1) + r" :=\n            case\n.*?            esac;\n"
    return re.sub(define, "", smv, count=1, flags=re.DOTALL)


def retarget_specifications(smv: str) -> str:
    """Evaluate specifications on current-state (stage 0) values."""
    start = smv.index(SPEC_START_MARKER)
    end = smv.index(SPEC_END_MARKER)
    specs = re.sub(r"(system\.\w+?)" + STAGE_1 + r"\b", r"\1" + STAGE_0, smv[start:end])
    return smv[:start] + specs + smv[end:]


def inject_contract_block(smv: str, constraints: list[str]) -> str:
    """Append the contract variable and constraints to system_module."""
    if NEXT_MODULE_MARKER not in smv:
        raise ValueError(f"Marker {NEXT_MODULE_MARKER.strip()!r} not found in SMV.")
    block = (
        "\n    -- A/G contract (verified by CORA):\n"
        f"    FROZENVAR\n        {ASSUMPTION_VAR} : boolean;\n"
        + "\n".join("    " + line for line in constraints) + "\n"
    )
    return smv.replace(NEXT_MODULE_MARKER, block + NEXT_MODULE_MARKER, 1)


def patch_smv(smv: str, contract: dict[str, Any], plant: PlantInterface,
              initial_lower: list[float], initial_upper: list[float]) -> str:
    """Apply all patches and return the patched SMV."""
    for name in plant.state_vars:
        smv = remove_plant_assignments(smv, name + STAGE_0)
    smv = retarget_specifications(smv)
    return inject_contract_block(smv, build_constraints(contract, plant, initial_lower, initial_upper))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def dsl_with_spec_contract_to_nuxmv(
    metamodel_file: str,
    tree_file: str,
    output_file: str,
    contract_file: str,
    plant: PlantInterface,
    initial_lower: list[float],
    initial_upper: list[float],
    skip_grammar_check: bool = False,
) -> None:
    """Full pipeline: .tree + contract JSON -> contract-based nuXmv SMV."""
    print(f"\n[1/3] Loading contract from {contract_file}")
    contract = load_contract(contract_file)

    print(f"\n[2/3] Generating base SMV from {tree_file}")
    tmp = tempfile.NamedTemporaryFile(suffix=".smv", delete=False, mode="w")
    tmp.close()
    try:
        _base.dsl_to_nuxmv(
            metamodel_file, tree_file, tmp.name,
            False, False, False, False, 0, False, skip_grammar_check, None,
        )
        with open(tmp.name, encoding="utf-8") as f:
            base_smv = f.read()
    finally:
        os.unlink(tmp.name)

    print("\n[3/3] Patching SMV: replace plant with the A/G contract")
    smv = patch_smv(base_smv, contract, plant, initial_lower, initial_upper)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(smv)
    print(f"  Output: {output_file}")
