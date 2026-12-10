# Two rooms, continuous (NAV-style NSBT)

The lab's two-room example in discrete time and continuous state, modelled on the ARCH-COMP 2025 AINNCS Navigation
Task (NAV) and built so that each sub-goal is a NAV-sized verification problem. **It is verified**: CORA proves one
contract per sub-goal, and nuXmv proves the tree's specification from those contracts
(see [Verification](#verification)).

- **The plant is NAV's, solved exactly.** The state is (x, y, v, θ), and the input is u ∈ [−1, 1]². The dynamics are
  ẋ = v cos θ, ẏ = v sin θ, v̇ = u₁, θ̇ = u₂. One tick is one 0.2 s control period with u held, and the horizon is
  180 ticks (36 s). With u held, v and θ are linear in time, so the tree's update is the ODE's closed-form solution
  over the period, not a numerical step: the state at every tick is the ODE's. (For |u₂| < 10⁻³ it uses the
  first-order expansion in u₂, because the exact formula divides by u₂²; its error is below 10⁻⁸ m.)
- **The sets are in metres** (from the 0.65 m lab grid), in `two_rooms_domain_config.yaml`:
  - initial set: x ∈ [9.0, 9.2], y ∈ [9.65, 9.85] (0.2 × 0.2 m, NAV's size), facing south, at rest;
  - goal set: [3.25, 3.9]²;
  - free space: the union of 16 boxes covering both rooms and the doorway.
- **Five sub-goals, one network each**, each 25–37 ticks (NAV's horizon is 30):

  | Sub-goal | Region (first match wins) | Network |
  |---|---|---|
  | Room 1 | y ≥ 7.8 | `networks/room1.onnx` |
  | Corridor | y ≥ 7.15 and x ≥ 7.15 | `networks/corridor.onnx` |
  | Doorway | y ≥ 6.5 | `networks/doorway.onnx` |
  | Room 2, upper | y ≥ 5.2 | `networks/room2_upper.onnx` |
  | Room 2, to the goal | otherwise | `networks/room2_goal.onnx` |

- **The networks are NAV's design**: input the plant state (x, y, v, θ), two ReLU layers of 64, tanh output (u₁, u₂).
  Taking θ directly, rather than (cos θ, sin θ), keeps every input a coordinate of the plant state, so CORA needs no
  input transformation. `train_two_rooms_networks.py` trains each one to imitate the same smooth expert: pure
  pursuit along the route in the config, whose corners are rounded (0.3 m radius), slowing to 0.25 m/s near the two
  turns into and out of the doorway, and stopping at the goal's centre.
- **The tree:** `Root` is a sequence of `Assign`, then the `Pick` selector. `Assign` reads the state and sets
  `region` by the rule above; `Pick` runs the matching network.
- **The specification** is NAV's reach-avoid property for the two rooms: always in the free space, and in the goal
  set at the horizon (tick 180).

## Verification

### Result (2026-11-03; re-verified 2026-12-01 and, with the hardened verifier, 2026-12-06)

| Step | Result | Time |
|---|---|---|
| CORA: 5 sub-goal contracts × 16 chains | all 80 VERIFIED; merged contracts VERIFIED | 2026-12-01, from scratch (`--fresh`): 31.7 min wall (4 in parallel), 114 min of proofs in total. (2026-11-03: 32.5 min wall, part of 4 chains from an earlier, interrupted run.) |
| nuXmv: the tree's INVARSPEC from the merged contracts | **true** (MathSAT IC3) | 277 s (2026-12-06); 193 s (2026-12-01); 133 s (2026-11-03) |
| nuXmv: `two_rooms_nav_hysteresis.tree`, same contracts | **true** | 298 s (2026-12-06) |

2026-12-06: from scratch with the hardened verifier (3 chains at a time, alongside other jobs): 46.5 min wall,
119 min of proofs; the merged contracts are identical to 2026-12-01's in every field but timings.

Merged contracts (`contracts/cora/two_rooms.json`):

| Sub-goal | Exit ticks | Branches (16 chains) | Hand-off box width (x, y, v, θ) |
|---|---|---|---|
| Room 1 | 24–27 | 16 | 0.043, 0.078, 0.034, 0.113 |
| Corridor | 25–27 | 28 | 0.069, 0.011, 0.008, 0.025 |
| Doorway | 36–37 | 44 | 0.016, 0.055, 0.026, 0.140 |
| Room 2, upper | 30–32 | 32 | 0.145, 0.092, 0.010, 0.030 |
| Room 2, to the goal | in the goal at relative ticks 40–80 | 48 | — |

So the last sub-goal is entered at ticks 115–123, and tick 180 falls at its relative ticks 57–65, inside the
verified window 40–80. The simulator agrees: it enters at ticks 116–122 and first reaches the goal at 137–139.
5016 simulated runs (corners and random points of the initial set) satisfy every merged contract: per-tick boxes,
exit ticks, and hand-off boxes.

### How it works

1. **Contract per sub-goal** (CORA, `cora/verify_two_rooms_subgoal_contracts.m`). Network i, started anywhere in its
   start set, ticked while the region rule selects it:
   - stays in the free space for all time (CORA's time-interval sets cover the gap between ticks). A tick whose
     reachability CORA stops early (`res = false`, e.g. a set explosion, which CORA returns instead of raising) fails
     the branch, so the wall check always covers the whole period;
   - at relative tick k, until it exits, is in the box P_{i,k}, where the rule selects i;
   - crosses its exit line at a relative tick in [a_i, b_i], into the hand-off box E_i, where the rule selects i + 1.

   E_i is the next sub-goal's start set. The last sub-goal instead stays in its region and is in the goal set at
   every relative tick in `chains.goal_ticks`. A failing start box is bisected (CORA's sensitivity heuristic). The
   hand-off is kept as one box per exit tick, and the next sub-goal verifies each piece on its own.
2. **Chains** (`verify_two_rooms_contracts.py`). The initial set is split 4 × 4, and the five contracts are proved
   from each piece separately (a *chain*). For nuXmv the chains' contracts are merged into their hulls, per sub-goal
   and per tick. This is sound because every trajectory starts in some piece, so it satisfies that chain's
   contracts and with them the hulls. The merge checks what nuXmv needs of the hulls: each stay box selects its own
   network, each hand-off box the next one's, and the horizon falls inside `goal_ticks` for every entry tick the
   merged exit ticks allow.
3. **nuXmv** (`../../src/dsl_with_subgoal_contracts_to_nuxmv.py`). The networks and the plant update are taken out
   of the tree's SMV. A monitor (`contract_phase`, `contract_ticks`) follows the sub-goals, and each contract is a
   TRANS guarded by "this sub-goal's node runs". If no contract applies, the monitor drops to phase 0 and the
   specification fails. A chain invariant (entry-tick windows, start boxes, per-tick boxes) is conjoined to the
   INVARSPEC so IC3 converges. nuXmv then checks the tree's logic: that the region rule picks the network whose
   contract applies, that the hand-offs compose, and that the goal holds at tick 180.

**Guards against a vacuous or mismatched proof** (2026-12-06):
- **No blocking contract.** Before writing the SMV, the generator checks that every contract admits a next state at
  every relative tick its guard allows (`check_guarantees_satisfiable`). A contract with no successor would make the
  INVARSPEC hold vacuously.
- **Outward widening.** Contract boxes are widened outward by 1e-9 in the SMV.
- **Chain checks.** The merge checks that each chain starts from its piece, proves the sub-goals in order, has every
  hand-off inside the next start set, and that the pieces are the configured split.
- **Verifier asserts.** The CORA verifier asserts that the initial set is in the first region, reuses a contract
  only under the same CORA version, and refuses `num_generators` (with it set, CORA's polynomial-zonotope
  reduction `reducePolyZono` can shift the set's centre and lose soundness).

**Hysteresis variant.** `two_rooms_nav_hysteresis.tree` changes only `Assign`: going back to an earlier sub-goal
needs its bounds to hold with a 0.2 m margin, so sensor noise at a boundary cannot flip the sub-goal back and forth.
Going forward is unchanged, so on every run that follows the contracts it picks the same networks, and the same
contracts verify it.

**Control disturbance** (`--disturbance e1 e2`). The contracts are proved for dv = u1 + w1, dθ = u2 + w2 with any
|w| ≤ e. Proved on all 16 chains for e = 0.001 (`contracts/cora/two_rooms_dist_0.001.json`; nuXmv: true for both
trees, `results/compositional/cora_dist_0.001*/`).

Why chains: a single chain from the whole initial set verified the first four sub-goals but not the last. Each
hand-off hull, over branches and exit ticks, mixes states from different points of a turn, and the losses compound.
Its hand-off box into the last sub-goal was 1.36 m × 0.73 rad, against a true 0.05 m × 0.01 rad, and the last
sub-goal could not be verified from it. Started from the true hand-off set, the last sub-goal verifies in one branch
in 58 s; with chains, each piece's hand-offs stay close to that.

### Running it

```bash
# 1. CORA (MATLAB + CORA v2026.1.0): 16 chains, 4 at a time; reuses finished chains unless --fresh
python verify_two_rooms_contracts.py --output contracts/cora/two_rooms.json --matlab /path/to/matlab

# 2–3. SMV generation and nuXmv
python run_compositional_pipeline.py --output results/compositional/cora \
    --skip-contracts --contracts contracts/cora/two_rooms.json
```

Each chain writes `contracts/cora/two_rooms_chains/piece_<ix>_<iy>.json` (and `.log`) after every sub-goal. A rerun
reuses a chain's contracts whose fingerprint matches: the settings, the verifier, the networks up to that sub-goal,
and the horizon for the last one.

## Layout

```
two_rooms_NAV/
├── two_rooms_nav.tree               # the NSBT and its specification
├── two_rooms_nav_hysteresis.tree    # the same with region-rule hysteresis (verified with the same contracts)
├── two_rooms_domain_config.yaml     # plant, sets, free space, route, sub-goal regions, CORA and chain settings
├── two_rooms_domain.py              # the world in Python: region rule, free space, exact plant step, route
├── train_two_rooms_networks.py      # trains networks/<sub-goal>.onnx (about 25 min on CPU)
├── simulate_two_rooms.py            # closed-loop simulation from the initial set, with safety and timing checks
├── verify_two_rooms_contracts.py    # step 1: CORA chains, merge, checks
├── cora/                            # the MATLAB contract verifier
├── run_compositional_pipeline.py    # steps 1–3
├── contracts/cora/                  # the merged contracts and the chains
├── results/compositional/cora/      # the SMV, nuXmv's output, pipeline_report.json
└── networks/                        # the five networks
```

## Simulation and tests

```bash
python simulate_two_rooms.py        # 204 runs from the initial set (corners + random), networks in float64

behaverify python two_rooms_nav.tree out/ --max_iter 190 --no_checks
# then add "import math" to the top of the generated out/python/*.py (see below)
cd out/python && python two_rooms_nav_runner.py
```

`simulate_two_rooms.py` (2026-11-03), 204 runs: none left the free space (checked at the ticks and at 20 points per
period on the exact solution). All visited the sub-goals in order, with ticks per sub-goal Room 1 24–27, corridor
25–26, doorway 36–37, Room 2 upper 31–32. All were in the goal set at the horizon, first reaching it at ticks 137–139.

Tests (from the repository root): `python -m pytest tests/two_rooms_NAV`. They check:
- that the generated plant update and `two_rooms_domain.plant_step` match a high-accuracy ODE solution;
- that the config states the same world as the tree;
- the proof guards (`test_contract_guards.py`), with mutated contracts and chains.

`BEHAVERIFY_SLOW=1` adds two nuXmv runs: a goal moved off the contracts must give false, and the hysteresis tree true.

## Caveats

- **What is proved.** The closed loop of the tree, the exact plant and the networks in real arithmetic, from the
  whole initial set, satisfies the specification. CORA's proofs are over-approximations, so they are sound, and
  nuXmv's proof is exact over the contracts. As for ARCH-COMP, floating point is not modelled: neither the networks' evaluation nor CORA's own set arithmetic (no outward rounding).
- **BehaVerify's grammar check rejects `sin` and `cos`** ("not yet supported"). Their checks are commented out in
  `check_grammar.py`, even though the grammar and the Python generator have both functions. So generation needs
  `--no_checks`. The verification view replaces the networks before nuXmv, so sin and cos never reach it.
- **The generated Python calls `math.cos` without `import math`.** That's an upstream generator bug.
- **Parallel MATLAB.** CORA's startup (`tbxmanager restorepath`) rewrites `tbxmanager/tbxenabled.txt`, and MATLABs
  starting at once corrupt it. The driver starts them one at a time. If a run reports
  `Toolbox "l::" is not installed`, restore the file (`yalmip:R20230609:all`, `sedumi:1.3:glnxa64`).
- **The networks were retrained here** (2026-11-03) and replace three earlier illustration networks (Room 1,
  doorway, Room 2, with cos θ and sin θ as input).
