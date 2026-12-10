"""
dsl_with_subgoal_contracts_to_nuxmv.py

Replace the networks and the plant of a BehaVerify NSBT with one verified
reach-avoid contract per sub-goal, producing a contract-based nuXmv SMV for
compositional verification of NSBTs that switch between networks (e.g. the
two-room NAV example).

Each sub-goal i has a network node `follow_<name>` in the tree. Its contract,
proved by a closed-loop verifier such as CORA, states that while the tree ticks
that node, starting in the sub-goal's start set:

    the position stays in the free space,
    while not exited, the position at relative tick k is in the box P_{i,k},
    it exits (crosses its exit line) at a relative tick in [a_i, b_i],
    on exiting, the state is in the exit box E_i (the next sub-goal's start set);

and for the last sub-goal: it never exits, and is in the goal set at every
relative tick in [g_lo, g_hi].

nuXmv sees the plant only through these contracts. A small monitor tracks which
contract is in force (`contract_phase`, 0 when none) and the ticks spent in it
(`contract_ticks`). A contract fires only if the monitor's phase and the tree's
active node agree, so nuXmv checks that the tree's region rule hands control to
the network whose contract applies. If no contract fires, the plant is
unconstrained and the specification fails rather than holding vacuously.

Pipeline:
  1. Replace the tree's NEURAL variables by placeholder arrays (nuXmv cannot
     encode the networks; their outputs only feed the plant, which is replaced).
  2. Generate base SMV via dsl_to_nuxmv.
  3. Remove the plant's placeholder assignments, read every plant value at
     stage 0, and inject the monitor and the contracts.
  4. Check that no contract can block (see check_guarantees_satisfiable).
  5. Conjoin the contract chain invariant to every INVARSPEC: in sub-goal i at
     relative tick k, the position is in that tick's box (at k = 0: just past
     the previous exit line, in the start set), and step - k lies in the
     sub-goal's entry window. Each guarantee establishes it at the next tick,
     so nuXmv can prove the specification by 1-induction instead of unrolling
     the whole horizon.

Vacuity. The contracts are TRANS constraints: a state whose contract admits no
next state has no successor, and an INVARSPEC holds vacuously on everything
beyond it (a mistranscribed hand-off box made nuXmv return true without ever
reaching the goal tick). Step 4 rules this out before nuXmv runs.

Contract boxes are widened outward by CONTRACT_WIDENING, which absorbs CORA's
floating-point error (its set arithmetic is not outward-rounded); a weaker
guarantee only adds behaviours, so this is always sound.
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
from dsl_with_spec_contract_to_nuxmv import (  # noqa: E402
    NEXT_MODULE_MARKER, STAGE_0, STAGE_1, box_membership, format_real,
    remove_plant_assignments, retarget_specifications,
)

VERIFIED_STATUS = "VERIFIED"
CHAIN_INVARIANT = "contract_chain_invariant"
PHASE_VAR = "contract_phase"
TICKS_VAR = "contract_ticks"
NO_CONTRACT = 0
CONTRACT_WIDENING = 1e-9

_NEURAL_DECLARATION = re.compile(
    r"variable \{ bl (\w+) NEURAL regression REAL inputs \{[^}]*\} num_outputs \{(\d+)\}"
    r"\s*config \{\s*\w+\s*\}\s*source \{\s*'[^']*'\s*\}\s*\}"
)


@dataclass(frozen=True)
class PlantInterface:
    """Names in the .tree model that the contracts constrain."""

    state_vars: list[str]     # plant state
    position_vars: list[str]  # (x, y): the state vars the sets constrain
    step_var: str             # number of completed control periods
    root_node: str            # the tree's root (inactive once the horizon is reached)
    node_prefix: str          # sub-goal `name` is ticked by node `<node_prefix><name>`


@dataclass(frozen=True)
class SubGoal:
    """One sub-goal of the specification's route, as configured."""

    name: str
    exit_dim: int | None      # 0 for x, 1 for y; None for the last sub-goal
    exit_bound: float | None  # exits when position[exit_dim] < exit_bound


@dataclass(frozen=True)
class Specification:
    """The sets the contracts are stated against."""

    initial_lower: list[float]
    initial_upper: list[float]
    goal_lower: list[float]
    goal_upper: list[float]
    free_space: list[list[float]]   # boxes [x_min, x_max, y_min, y_max]


# ---------------------------------------------------------------------------
# Verification view of the tree
# ---------------------------------------------------------------------------


def verification_view(tree_text: str) -> str:
    """Replace NEURAL regression variables by placeholder real arrays of the same size."""
    view, count = _NEURAL_DECLARATION.subn(
        lambda m: f"variable {{ bl {m.group(1)} VAR REAL array {m.group(2)} default{{assign{{result{{0.0}}}}}}}}",
        tree_text,
    )
    if count == 0:
        raise ValueError("No NEURAL regression variable found in the tree.")
    return view


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def _position(plant: PlantInterface, use_next: bool) -> list[str]:
    return [f"next({v}{STAGE_0})" if use_next else f"{v}{STAGE_0}" for v in plant.position_vars]


def free_space_membership(position: list[str], free_space: list[list[float]]) -> str:
    boxes = [box_membership(position, [b[0], b[2]], [b[1], b[3]]) for b in free_space]
    return "(" + " | ".join(f"({b})" for b in boxes) + ")"


def _widened(box: dict[str, list[float]]) -> tuple[list[float], list[float]]:
    """A contract box's position bounds, widened outward by CONTRACT_WIDENING."""
    return ([v - CONTRACT_WIDENING for v in box["lower"][:2]], [v + CONTRACT_WIDENING for v in box["upper"][:2]])


def _box(position: list[str], box: dict[str, list[float]]) -> str:
    return box_membership(position, *_widened(box))


def contract_guard(index: int, sub_goal: SubGoal, contract: dict[str, Any], plant: PlantInterface) -> str:
    """The monitor is in sub-goal `index`, the tree ticks its node, and the tick budget is not spent."""
    last_tick = contract["goal_ticks"][1] if sub_goal.exit_dim is None else contract["exit_ticks"][1]
    return f"({PHASE_VAR} = {index}) & {plant.node_prefix}{sub_goal.name}.active & ({TICKS_VAR} < {last_tick})"


def stay_positions(contract: dict[str, Any], position: list[str]) -> str:
    """The position at the next relative tick is in that tick's stay box."""
    return " & ".join(f"(({TICKS_VAR} + 1 = {box['tick']}) -> ({_box(position, box)}))"
                      for box in contract["stay_positions"])


def contract_guarantee(index: int, sub_goal: SubGoal, contract: dict[str, Any],
                       plant: PlantInterface, spec: Specification) -> str:
    """The next tick under contract `index`."""
    nxt = _position(plant, use_next=True)
    parts = [free_space_membership(nxt, spec.free_space)]
    stay = (f"({stay_positions(contract, nxt)} & next({PHASE_VAR}) = {index}"
            f" & next({TICKS_VAR}) = {TICKS_VAR} + 1")
    if sub_goal.exit_dim is None:
        goal = box_membership(nxt, spec.goal_lower, spec.goal_upper)
        g_lo = contract["goal_ticks"][0]
        parts.append(stay + ")")
        parts.append(f"(({TICKS_VAR} + 1 >= {g_lo}) -> ({goal}))")
        return "\n        & ".join(parts)
    a, b = contract["exit_ticks"]
    exits = f"({nxt[sub_goal.exit_dim]} < {format_real(sub_goal.exit_bound)})"
    parts.append(f"({exits} -> ({_box(nxt, contract['exit_set'])} & next({PHASE_VAR}) = {index + 1}"
                 f" & next({TICKS_VAR}) = 0 & ({TICKS_VAR} + 1 >= {a})))")
    parts.append(f"(!{exits} -> {stay} & ({TICKS_VAR} + 1 < {b})))")
    return "\n        & ".join(parts)


def _intersects(lower: list[float], upper: list[float], below: tuple[int, float] | None = None) -> bool:
    """Whether the box is nonempty, intersected with {p[dim] < bound} if below = (dim, bound)."""
    if any(lo > hi for lo, hi in zip(lower, upper)):
        return False
    return below is None or lower[below[0]] < below[1]


def check_guarantees_satisfiable(contracts: list[dict[str, Any]], sub_goals: list[SubGoal],
                                 spec: Specification) -> list[str]:
    """
    Every contract admits a next state at every relative tick its guard allows.

    A guarantee constrains only next(position), next(contract_phase) and
    next(contract_ticks), and reads the current state only through
    contract_ticks; the free space, stay, exit and goal sets are boxes. So
    whether a guarded state has a successor depends only on (i, contract_ticks),
    and is decided exactly here by box intersections: a state with no
    successor exists iff some (i, r) below fails. Returns the failures.
    """
    problems = []
    free = [([b[0], b[2]], [b[1], b[3]]) for b in spec.free_space]

    def meet(boxes: list[tuple[list[float], list[float]] | None]) -> list[tuple[list[float], list[float]]]:
        """Each free box intersected with the given boxes (None = no constraint)."""
        out = []
        for f_lo, f_hi in free:
            lo, hi = list(f_lo), list(f_hi)
            for b in boxes:
                if b is not None:
                    lo = [max(x, y) for x, y in zip(lo, b[0])]
                    hi = [min(x, y) for x, y in zip(hi, b[1])]
            out.append((lo, hi))
        return out

    for i, (goal, contract) in enumerate(zip(sub_goals, contracts), start=1):
        stays = {int(b["tick"]): _widened(b) for b in contract["stay_positions"]}
        if goal.exit_dim is None:
            g_lo, g_hi = contract["goal_ticks"]
            goal_box = (list(spec.goal_lower), list(spec.goal_upper))
            for r in range(g_hi):
                boxes = [stays.get(r + 1), goal_box if r + 1 >= g_lo else None]
                if not any(_intersects(lo, hi) for lo, hi in meet(boxes)):
                    problems.append(f"contract {i} ({goal.name}) admits no next state at relative tick {r}")
            continue
        a, b = contract["exit_ticks"]
        d, bound = goal.exit_dim, goal.exit_bound
        not_exited = ([-float("inf")] * 2, [float("inf")] * 2)
        not_exited[0][d] = bound
        exit_box = _widened(contract["exit_set"])
        for r in range(b):
            stay_ok = r + 1 < b and any(_intersects(lo, hi) for lo, hi in meet([stays.get(r + 1), not_exited]))
            exit_ok = r + 1 >= a and any(_intersects(lo, hi, (d, bound)) for lo, hi in meet([exit_box]))
            if not (stay_ok or exit_ok):
                problems.append(f"contract {i} ({goal.name}) admits no next state at relative tick {r}")
    return problems


def build_constraints(contracts: list[dict[str, Any]], sub_goals: list[SubGoal],
                      plant: PlantInterface, spec: Specification, max_ticks: int) -> list[str]:
    """INIT, stutter, one TRANS per sub-goal contract, and the no-contract fallback."""
    state = [f"{v}{STAGE_0}" for v in plant.state_vars]
    position = _position(plant, use_next=False)
    verified = [c for c in contracts if c["status"] == VERIFIED_STATUS]
    first_start = (_box(position, verified[0]["start_set"]) if verified else "FALSE")
    guards = [contract_guard(i, g, c, plant) for i, (g, c) in enumerate(zip(sub_goals, verified), start=1)]
    unchanged = " & ".join(f"(next({v}) = {v})" for v in state + [PHASE_VAR, TICKS_VAR])

    lines = [
        f"INIT {box_membership(state, spec.initial_lower, spec.initial_upper)};",
        f"INIT {PHASE_VAR} = (({first_start}) ? 1 : {NO_CONTRACT});",
        f"INIT {TICKS_VAR} = 0;",
        f"TRANS !({plant.root_node}.active) -> ({unchanged});",
    ]
    for i, (sub_goal, contract, guard) in enumerate(zip(sub_goals, verified, guards), start=1):
        lines.append(f"-- contract {i}: sub-goal {sub_goal.name}")
        lines.append(f"TRANS ({guard})\n    -> ({contract_guarantee(i, sub_goal, contract, plant, spec)});")
    any_guard = " | ".join(f"({g})" for g in guards) or "FALSE"
    lines.append("-- no contract applies: the plant is unconstrained from here on")
    lines.append(f"TRANS ({plant.root_node}.active & !({any_guard}))"
                 f" -> (next({PHASE_VAR}) = {NO_CONTRACT} & next({TICKS_VAR}) = 0);")
    return lines


def entry_windows(contracts: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Global ticks at which each sub-goal can be entered: sums of the earlier exit-tick ranges."""
    windows, lo, hi = [], 0, 0
    for contract in contracts:
        windows.append((lo, hi))
        if "exit_ticks" in contract:
            lo, hi = lo + contract["exit_ticks"][0], hi + contract["exit_ticks"][1]
    return windows


def build_chain_invariant(contracts: list[dict[str, Any]], sub_goals: list[SubGoal], plant: PlantInterface) -> str:
    """DEFINE of the contract chain invariant (see the module docstring)."""
    position = _position(plant, use_next=False)
    step = f"{plant.step_var}{STAGE_0}"
    verified = [c for c in contracts if c["status"] == VERIFIED_STATUS]
    clauses = [f"({PHASE_VAR} != {NO_CONTRACT})"]
    for i, (sub_goal, contract, (lo, hi)) in enumerate(zip(sub_goals, verified, entry_windows(verified)), start=1):
        facts = [f"({step} - {TICKS_VAR} >= {lo})", f"({step} - {TICKS_VAR} <= {hi})",
                 f"(({TICKS_VAR} = 0) -> ({_box(position, contract['start_set'])}))"]
        if i > 1:
            previous = sub_goals[i - 2]
            facts.append(f"(({TICKS_VAR} = 0) -> ({position[previous.exit_dim]} < {format_real(previous.exit_bound)}))")
        facts += [f"(({TICKS_VAR} = {box['tick']}) -> ({_box(position, box)}))" for box in contract["stay_positions"]]
        clauses.append(f"(({PHASE_VAR} = {i}) -> ({' & '.join(facts)}))")
    return f"DEFINE {CHAIN_INVARIANT} :=\n    " + "\n    & ".join(clauses) + ";"


def strengthen_invariants(smv: str) -> str:
    """Conjoin the chain invariant to every INVARSPEC."""
    return re.sub(r"^INVARSPEC (.*);$", rf"INVARSPEC (\1) & system.{CHAIN_INVARIANT};", smv, flags=re.MULTILINE)


# ---------------------------------------------------------------------------
# SMV patch
# ---------------------------------------------------------------------------


def read_plant_at_stage_0(smv: str, plant: PlantInterface) -> str:
    """Remove the plant's placeholders and point every remaining plant reference at stage 0."""
    for name in plant.state_vars:
        smv = remove_plant_assignments(smv, name + STAGE_0)
        smv = re.sub(rf"\b{name}{STAGE_1}\b", f"{name}{STAGE_0}", smv)
    return retarget_specifications(smv)


def inject_contract_block(smv: str, constraints: list[str], num_phases: int, max_ticks: int) -> str:
    block = (
        "\n    -- Sub-goal contracts (verified by CORA) and their monitor:\n"
        f"    VAR\n        {PHASE_VAR} : {NO_CONTRACT}..{num_phases};\n        {TICKS_VAR} : 0..{max_ticks};\n"
        + "\n".join("    " + line for line in constraints) + "\n"
    )
    if NEXT_MODULE_MARKER not in smv:
        raise ValueError(f"Marker {NEXT_MODULE_MARKER.strip()!r} not found in SMV.")
    return smv.replace(NEXT_MODULE_MARKER, block + NEXT_MODULE_MARKER, 1)


def patch_smv(smv: str, contracts: list[dict[str, Any]], sub_goals: list[SubGoal],
              plant: PlantInterface, spec: Specification) -> str:
    verified = [c for c in contracts if c["status"] == VERIFIED_STATUS]
    problems = check_guarantees_satisfiable(verified, sub_goals, spec)
    if problems:
        raise ValueError("A contract can block, which would make nuXmv's verdict vacuous:\n  " + "\n  ".join(problems))
    max_ticks = max([max(c.get("exit_ticks", c.get("goal_ticks"))) for c in verified], default=1)
    smv = strengthen_invariants(read_plant_at_stage_0(smv, plant))
    constraints = build_constraints(contracts, sub_goals, plant, spec, max_ticks)
    constraints.append(build_chain_invariant(contracts, sub_goals, plant))
    return inject_contract_block(smv, constraints, len(sub_goals), max_ticks)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def dsl_with_subgoal_contracts_to_nuxmv(
    metamodel_file: str,
    tree_file: str,
    output_file: str,
    contracts_file: str,
    sub_goals: list[SubGoal],
    plant: PlantInterface,
    spec: Specification,
) -> None:
    """Full pipeline: .tree + sub-goal contracts JSON -> contract-based nuXmv SMV."""
    print(f"\n[1/3] Loading contracts from {contracts_file}")
    with open(contracts_file, encoding="utf-8") as f:
        contracts = json.load(f)["contracts"]
    for contract in contracts:
        print(f"  {contract['name']}: {contract['status']}")

    print(f"\n[2/3] Generating base SMV from {tree_file} (networks as placeholders)")
    with open(tree_file, encoding="utf-8") as f:
        view = verification_view(f.read())
    with tempfile.TemporaryDirectory() as tmp:
        view_path, base_path = os.path.join(tmp, "view.tree"), os.path.join(tmp, "base.smv")
        with open(view_path, "w", encoding="utf-8") as f:
            f.write(view)
        # the grammar check rejects sin and cos, which only the replaced plant uses
        _base.dsl_to_nuxmv(metamodel_file, view_path, base_path,
                           False, False, False, False, 0, False, True, None)
        with open(base_path, encoding="utf-8") as f:
            base_smv = f.read()

    print("\n[3/3] Patching SMV: replace plant and networks with the sub-goal contracts")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(patch_smv(base_smv, contracts, sub_goals, plant, spec))
    print(f"  Output: {output_file}")
