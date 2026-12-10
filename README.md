# Verifying a Neuro-Symbolic Behavior Tree in Continuous Space and Time

Code for the CS 6376 course project report *Verifying a Neuro-Symbolic Behavior Tree in Continuous Space and Time:
Compositional Contracts and Perturbation Testing* (Luke Nam, Vanderbilt University, 2026).

A drone flies through two rooms of a lab under a behavior tree that picks one of five neural network controllers by
region. The drone moves continuously (ARCH-COMP AINNCS NAV dynamics, state $(x, y, v, \theta)$, 0.2 s ticks, 36 s
horizon). We prove that it never hits a wall and is in the goal at 36 s:

1. **CORA** proves one assume–guarantee contract per network over sets of continuous states, including the motion
   between ticks (MATLAB, `examples/two_rooms_NAV/cora/`).
2. **nuXmv** proves the tree's specification from those contracts (`src/dsl_with_subgoal_contracts_to_nuxmv.py`,
   built on BehaVerify's nuXmv generator).
3. **Simulink** rebuilds the same closed loop and perturbs it with latency, actuator lag, sensor noise and control
   disturbances (`examples/two_rooms_NAV/simulink/`).

See [`examples/two_rooms_NAV/README.md`](examples/two_rooms_NAV/README.md) for the full description and results, and
[`examples/two_rooms_NAV/simulink/README.md`](examples/two_rooms_NAV/simulink/README.md) for the Simulink study.

## Layout

```
examples/two_rooms_NAV/     the example: tree, networks, domain, CORA verifier, contracts, Simulink, results
  two_rooms_nav.tree              the NSBT and its specification (BehaVerify DSL)
  two_rooms_nav_hysteresis.tree   the same with region-rule hysteresis
  contracts/cora/                 the CORA-verified contracts (nominal and ±0.001 control disturbance)
  results/compositional/          nuXmv verdicts and logs for both trees and both contract sets
  simulink/                       Simulink model builder, fault sweeps, and their results
  intertick_clearance.py          wall clearance at ticks vs. between ticks (RQ2 in the report)
src/                        BehaVerify's nuXmv generator (trimmed copy) and the contract-based converter
pipeline/                   nuXmv runner and report writer
metamodel/behaverify.tx     the BehaVerify DSL grammar
commands/                   nuXmv command file (MathSAT IC3)
tests/                      smoke tests and the example's tests
```

## Setup

Python 3.10+:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests          # about 10 s; nuXmv tests are skipped unless nuXmv is installed
```

Not included (licences do not allow redistribution); install them yourself if you want to re-run those steps:

- **nuXmv 2.1.0** (<https://nuxmv.fbk.eu/>): put the binary at `nuXmv_DL/bin/nuXmv`, or pass `--nuxmv`.
- **MATLAB R2025b + CORA v2026.1.0** (<https://tumcps.github.io/CORA/>): only for re-proving the contracts.
- **Simulink and Stateflow**: only for the perturbation study.
- **BehaVerify CLI** (<https://github.com/verivital/behaverify>): optional; one test uses it to check the tree's
  generated plant update against an ODE solver and is skipped without it.

## Reproducing the results

From `examples/two_rooms_NAV/`:

```bash
# Closed-loop simulation of 204 runs from the initial set (no external tools)
python simulate_two_rooms.py

# Wall clearance at ticks vs. between ticks, and crashes a tick-only check misses (about 3 min)
python intertick_clearance.py

# nuXmv from the committed contracts (about 5 min; needs nuXmv)
python run_compositional_pipeline.py --output results/compositional/cora \
    --skip-contracts --contracts contracts/cora/two_rooms.json
python run_compositional_pipeline.py --output results/compositional/cora_hysteresis \
    --skip-contracts --contracts contracts/cora/two_rooms.json --tree two_rooms_nav_hysteresis.tree

# Re-prove the contracts with CORA (about 2 h of computation; needs MATLAB + CORA)
python verify_two_rooms_contracts.py --output contracts/cora/two_rooms.json --matlab /path/to/matlab --fresh

# Figures
python plot_two_rooms_legs.py
```

The Simulink steps are in [`simulink/README.md`](examples/two_rooms_NAV/simulink/README.md).

| Step | Result |
|---|---|
| CORA, 5 contracts × 16 chains | all 80 verified; 119 min of computation (46.5 min wall, 3 in parallel) |
| nuXmv, original tree | true (277 s) |
| nuXmv, hysteresis tree, same contracts | true (298 s) |
| CORA + nuXmv with a ±0.001 control disturbance | all 80 verified (378 min); nuXmv true for both trees |

## Tests

- `tests/test_smoke.py`: modules import; the closed loop flies the initial set's corners safely into the goal; the
  committed contracts are verified and cannot block nuXmv; both trees convert to nuXmv models; the committed nuXmv
  verdicts are true; the figure and clearance scripts run. If nuXmv is installed, it also re-runs the full nuXmv check.
- `tests/two_rooms_NAV/`: the config matches the tree; the plant update matches a high-accuracy ODE solution; the
  guards against vacuous or mismatched proofs reject mutated contracts and chains. `BEHAVERIFY_SLOW=1` adds two nuXmv
  runs (a goal moved off the contracts must give false; the hysteresis tree must give true).

## Credits and licence

The code in `src/`, `metamodel/` and parts of `pipeline/` is adapted from
[BehaVerify](https://github.com/verivital/behaverify) (Serbinowska and Johnson, SEFM 2022; NeuS 2025), released under
the MIT licence by the VeriVITAL lab. This repository keeps that licence (`LICENSE`). The network dynamics follow the
ARCH-COMP AINNCS Navigation benchmark.
