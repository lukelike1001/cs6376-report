# Two rooms in Simulink: how far do the contracts' assumptions stretch?

The CORA contracts and nuXmv prove the two-room NSBT safe (never in a wall, in the goal at tick 180) for an **ideal**
closed loop: the robot is a point, each tick's control reaches the plant instantly and is held for exactly 0.2 s, the
tree reads the exact state, and the plant is NAV's ODE. This folder builds that closed loop in Simulink and Stateflow,
checks that it reproduces the verified system, and then relaxes one assumption at a time to find where safety, the
sub-goal order, or the goal fails.

## The model (`two_rooms_nav_sim.slx`, built by `build_two_rooms_model.m`)

| Part | Block | What it models |
|---|---|---|
| Plant | MATLAB Function + Integrator, ode45 (tolerances 1e-9, max step 2 ms) | ẋ = v cos θ, ẏ = v sin θ, v̇ = u₁, θ̇ = u₂; optional first-order actuator lag `tau` |
| NSBT tick | Zero-Order Hold (T = 0.2 s) + MATLAB Function | the tree's `Assign` (region rule) and `Pick` (that sub-goal's network), on the sampled state plus optional sensor noise; optional region-rule hysteresis (`two_rooms_nav_hysteresis.tree`, verified) and control disturbance |
| Actuation | Switch with zero-crossing detection | tick k's control reaches the plant `delay` s after the tick (up to 10 ticks, plus optional jitter); until then the previous control is held |
| Sub-goal order monitor | Stateflow chart | Room 1 → Corridor → Doorway → Room 2 upper → Room 2 goal; any other change → `Fault`. This only checks the order; nuXmv's monitor also checks the contracts' boxes and tick windows, which `check_contracts.m` does |

The networks run in float64 from weights exported by `export_simulink_data.py`, so MATLAB needs no ONNX importer.

**Safety is measured as clearance**: the distance from the robot's centre to the nearest wall cell, over every solver
step (the wall cells are built as in the CORA verifier). A robot of radius r touches a wall iff its clearance falls
below r, so the smallest clearance over all runs is the largest radius the run set tolerates; no separate radius
sweep is needed. Between solver steps the clearance can be lower by at most half a step at the top speed
(`clearance_resolution_m` in the output).

**Contract conformance** (`check_contracts.m`, data from `export_contract_monitor.py`): each run is walked like
nuXmv's `contract_phase`/`contract_ticks` monitor, on the true state: per-tick stay boxes, exit-tick windows, the
hand-off box (all four state dimensions, since the next CORA contract assumes its 4-D start set), the goal window,
and that the tree runs the network of the contract that applies. A run that leaves a contract is no longer covered
by the proof, whatever happens physically.

## Check against the verified system

With no faults the model is the system CORA verified. On the 204 initial states of `simulate_two_rooms.py`, the
states at the ticks must match the Python simulator's (exact plant solution) to within the ODE solver's tolerance,
and the sub-goal chosen at every tick must be the same, and no run may leave a contract. Result: max tick
difference 1.3e-9 m, identical sub-goals, 0 of 204 runs leave a contract (`results/ideal.json`).

## Results

The sweeps are in `results/` (one CSV/JSON per family) and are summarized in the report. In short: no run
crashes until about 0.55 s of latency or 1 s of actuator lag (ideal clearance 15.9 cm). The contracts are tight
bounds on the ideal loop, so they cover deviations up to about 20 ms of latency or a few millimetres of sensor
noise.

## Running it

```bash
python export_simulink_data.py            # networks, world, initial states, Python reference -> .mat
python export_contract_monitor.py         # merged CORA contracts + exit lines -> contract_monitor.json
# other contracts: --contracts <json> --output <monitor json>, then run_two_rooms_simulink(..., 'monitor', <file>)
```

```matlab
build_two_rooms_model                     % -> two_rooms_nav_sim.slx
run_two_rooms_simulink('output', 'results/ideal.json')          % ideal: the verified system
run_two_rooms_simulink('delay', 0.05, 'jitter', 0.04)           % one setting
run_two_rooms_simulink('noise', [0.05 0.05 0 0.02], 'parallel', true)
sweep_two_rooms_faults                    % every family -> results/sweep.{json,csv}
```

Requires MATLAB R2025b with Simulink and Stateflow; `parallel` uses the Parallel Computing Toolbox.

## Fault families (`sweep_two_rooms_faults.m`)

| Family | Assumption relaxed | Values |
|---|---|---|
| `delay` | control applied at the tick | fixed latency 0.02–0.19 s (beyond one tick: `long_latency` runs, 0.2–2 s) |
| `jitter` | constant timing | latency uniform in [0, J], J up to 0.19 s |
| `pos_noise` | tree reads the exact position | uniform noise on x, y up to ±0.2 m |
| `head_noise` | network reads the exact heading | uniform noise on θ up to ±0.2 rad |
| `tau` | controls act instantly | first-order actuator lag 0.05–1 s |
| `udist` | the network's control is applied exactly | ±e added to u₁ and u₂ each tick (random signs), e up to 0.5 (not in the default families) |
| (radius) | robot is a point | read off the clearance of every run |

`sweep_hysteresis.m` crosses position noise with region-rule hysteresis, and `locate_failures.m` finds where the
first failures happen and draws `results/two_rooms_failures.png`. Latency may be up to 10 control periods; its
fractional part plus the jitter must stay below one period. `locate_failures.m` assumes all 204 runs (run r is
output r).
