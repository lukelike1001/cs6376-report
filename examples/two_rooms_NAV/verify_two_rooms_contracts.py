"""
verify_two_rooms_contracts.py

Step 1 of the two-room compositional pipeline: prove one reach-avoid contract
per sub-goal with CORA (MATLAB, cora/verify_two_rooms_subgoal_contracts.m) and
write them to JSON. Each contract covers one network and the continuous plant
while the tree's region rule selects that network; see the MATLAB file for the
contract's exact statement.

Chains. The initial set is split into a grid of pieces (chains.initial_split),
and the five contracts are proven from each piece separately, a chain per
piece, one MATLAB process each. The contracts written for nuXmv are the hulls
of the chains' contracts, per sub-goal:

  start set, exit set   hull over the chains
  stay box at tick k    hull over the chains of their tick-k boxes
  exit ticks            [min a, max b] over the chains
  goal ticks            chains.goal_ticks, which every chain checks

Every closed-loop trajectory starts in some piece, so it satisfies that chain's
contracts, and with them the hulls. Before merging, each chain is checked to be
the one asked for: its first start set is its piece, its contracts are the
configured sub-goals in order, and each hand-off lies in the next start set. The merge then checks what nuXmv needs of
the hulls: each stay box selects its own sub-goal's network, each hand-off box
the next one's, and the horizon falls inside goal_ticks for every entry tick
into the last sub-goal that the hull exit ticks allow.

Usage (from examples/two_rooms_NAV/):

  python verify_two_rooms_contracts.py --output contracts/cora/two_rooms.json --matlab /path/to/matlab

With --disturbance e1 e2 the contracts hold for the plant dv = u1 + w1,
dtheta = u2 + w2 under any |w1| <= e1, |w2| <= e2 (see the MATLAB file).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_HERE = Path(__file__).parent.resolve()
_VERIFY_FUNCTION = "verify_two_rooms_subgoal_contracts"
_CORA_SCRIPT_DIR = _HERE / "cora"
_DEFAULT_DOMAIN_CONFIG = _HERE / "two_rooms_domain_config.yaml"
_POSITION_DIM = {"x_min": 1, "y_min": 2}   # 1-based, as in MATLAB
VERIFIED = "VERIFIED"
# CORA's startup (tbxmanager restorepath) rewrites a shared file, and two MATLABs
# starting at once corrupt it: chains start MATLAB one at a time.
_STARTUP_LOCK = threading.Lock()
_STARTUP_DONE = "added to the Matlab path"
_STARTUP_TIMEOUT_SEC = 300


def load_config(path: str | Path = _DEFAULT_DOMAIN_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def add_fingerprints(request: dict[str, Any]) -> None:
    """
    Fingerprint each sub-goal by everything its contract depends on: the shared
    settings and the MATLAB verifier itself, its own and all earlier networks
    (they fix its start set), and, for the last sub-goal, the horizon. A contract
    of an earlier run is reused only if its fingerprint matches.
    """
    shared = {k: v for k, v in request.items() if k not in ("phases", "horizon_steps", "resume_file")}
    shared["verifier"] = _sha256((_CORA_SCRIPT_DIR / f"{_VERIFY_FUNCTION}.m").read_bytes())
    shared["phases"] = [{k: p[k] for k in ("name", "exit_dim", "exit_bound")} for p in request["phases"]]
    digest = _sha256(json.dumps(shared, sort_keys=True).encode())
    for i, phase in enumerate(request["phases"]):
        digest = _sha256((digest + _sha256(Path(phase["network"]).read_bytes())).encode())
        last = i == len(request["phases"]) - 1
        phase["fingerprint"] = _sha256(f"{digest}:{request['horizon_steps']}".encode()) if last else digest


def build_request(cfg: dict[str, Any], network_dir: Path, initial_set: dict[str, list[float]] | None = None,
                  resume_file: Path | None = None) -> dict[str, Any]:
    """The JSON request read by verify_two_rooms_subgoal_contracts.m, for one chain."""
    phases = []
    for phase in cfg["phases"]:
        entry = {"name": phase["name"], "network": str((network_dir / f"{phase['name']}.onnx").resolve()),
                 "exit_dim": 0, "exit_bound": 0.0}
        if "exits_through" in phase:
            bound = phase["exits_through"]
            entry["exit_dim"] = _POSITION_DIM[bound]
            entry["exit_bound"] = phase["region"][bound]
        phases.append(entry)
    request = {
        "control_period":  cfg["plant"]["control_period"],
        "horizon_steps":   cfg["plant"]["horizon_steps"],
        "initial_set":     initial_set or cfg["initial_set"],
        "goal_set":        cfg["goal_set"],
        "goal_ticks":      cfg["chains"]["goal_ticks"],
        "free_space":      cfg["free_space"],
        "grid_cell":       cfg["grid_cell"],
        "regions":         [phase["region"] for phase in cfg["phases"]],
        "phases":          phases,
        "max_phase_ticks": cfg["cora"]["max_phase_ticks"],
        "max_split_depth": cfg["cora"]["max_split_depth"],
        "cora_options":    {k: cfg["cora"][k] for k in
                            ("alg", "tensor_order", "taylor_terms", "zonotope_order", "time_step", "poly_method",
                             "error_order", "intermediate_order", "poly_zono")},
        "control_disturbance": list(cfg["cora"].get("control_disturbance", [0.0, 0.0])),
        "resume_file":     str(resume_file) if resume_file and resume_file.exists() else "",
    }
    add_fingerprints(request)
    return request


def split_initial_set(cfg: dict[str, Any]) -> list[tuple[str, dict[str, list[float]]]]:
    """The initial set's grid pieces (along x and y), labelled by grid index."""
    lower, upper = cfg["initial_set"]["lower"], cfg["initial_set"]["upper"]
    nx, ny = cfg["chains"]["initial_split"]
    xs, ys = np.linspace(lower[0], upper[0], nx + 1), np.linspace(lower[1], upper[1], ny + 1)
    pieces = []
    for ix, iy in itertools.product(range(nx), range(ny)):
        lo, hi = list(lower), list(upper)
        lo[0], hi[0], lo[1], hi[1] = float(xs[ix]), float(xs[ix + 1]), float(ys[iy]), float(ys[iy + 1])
        pieces.append((f"{ix}_{iy}", {"lower": lo, "upper": hi}))
    return pieces


def matlab_command(request_path: Path, output_path: Path, cora_dir: str | None) -> str:
    statements = []
    if cora_dir:
        statements.append(f"addpath(genpath('{Path(cora_dir).resolve()}'))")
    statements.append(f"addpath('{_CORA_SCRIPT_DIR}')")
    statements.append(f"{_VERIFY_FUNCTION}('{request_path}', '{output_path}')")
    return "; ".join(statements)


# ---------------------------------------------------------------------------
# One chain
# ---------------------------------------------------------------------------


def _wait_for_startup(process: subprocess.Popen, log_path: Path) -> None:
    """Until MATLAB has put CORA on its path (or exited, or the timeout)."""
    deadline = time.monotonic() + _STARTUP_TIMEOUT_SEC
    while process.poll() is None and time.monotonic() < deadline:
        if _STARTUP_DONE in log_path.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(1)


def run_chain(cfg: dict[str, Any], label: str, initial_set: dict[str, list[float]], chain_path: Path,
              attempts: int = 2) -> dict[str, Any]:
    """
    Prove the five contracts from one initial piece; writes chain_path (and its
    .log). Reuses chain_path's contracts unless cfg["fresh"]. A MATLAB crash
    (not a failed proof) is retried, resuming from what was written.
    """
    for attempt in range(1, attempts + 1):
        with tempfile.TemporaryDirectory() as tmp:
            resume_file = None
            if not (cfg.get("fresh") and attempt == 1) and chain_path.exists():
                # the MATLAB side rewrites chain_path as it goes, so it resumes from a copy
                resume_file = Path(tmp) / "previous.json"
                resume_file.write_bytes(chain_path.read_bytes())
            request = build_request(cfg["domain_config"], Path(cfg["network_dir"]), initial_set, resume_file)
            request_path = Path(tmp) / "request.json"
            request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
            cmd = [str(cfg["matlab_bin"]), "-batch", matlab_command(request_path, chain_path, cfg.get("cora_dir"))]
            log_path = chain_path.with_suffix(".log")
            with open(log_path, "w", encoding="utf-8") as log:
                with _STARTUP_LOCK:
                    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
                    _wait_for_startup(process, log_path)
                returncode = process.wait()
        stdout = log_path.read_text(encoding="utf-8")
        finished = returncode == 0 and chain_path.exists() and "overall:" in stdout
        if finished:
            break
        print(f"  chain {label}: MATLAB exited with {returncode} (attempt {attempt}), see {log_path}")
    if not finished:
        raise RuntimeError(f"CORA failed on chain {label}, see {log_path}:\n{stdout[-3000:]}")
    chain = json.loads(chain_path.read_text(encoding="utf-8"))
    # CORA time of the chain's proofs, including those reused from an earlier run
    chain["proof_sec"] = sum(c["wall_sec"] for c in _as_list(chain["contracts"]))
    summary = ", ".join(f"{c['name']} {c['status']} ({c['branches']})" for c in _as_list(chain["contracts"]))
    print(f"  chain {label}: {chain['status']}, proofs {chain['proof_sec']:.0f} s: {summary}", flush=True)
    return chain


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _hull(boxes: list[dict[str, list[float]]]) -> dict[str, list[float]]:
    return {"lower": np.min([b["lower"] for b in boxes], axis=0).tolist(),
            "upper": np.max([b["upper"] for b in boxes], axis=0).tolist()}


def _as_list(value: Any) -> list[Any]:
    """MATLAB's jsonencode writes a one-element list as the element itself."""
    return value if isinstance(value, list) else [value]


def merge_phase(name: str, contracts: list[dict[str, Any]], goal_ticks: list[int]) -> dict[str, Any]:
    """The hull of one sub-goal's contracts over the chains (all VERIFIED)."""
    stays: dict[int, list[dict[str, list[float]]]] = {}
    for c in contracts:
        for box in _as_list(c["stay_positions"]):
            stays.setdefault(int(box["tick"]), []).append(box)
    merged = {
        "name": name, "status": VERIFIED,
        "branches": sum(c["branches"] for c in contracts),
        "wall_sec": sum(c["wall_sec"] for c in contracts),
        "start_set": _hull([c["start_set"] for c in contracts]),
        "stay_positions": [{"tick": k, **_hull(stays[k])} for k in sorted(stays)],
    }
    if "exit_ticks" in contracts[0]:
        merged["exit_ticks"] = [min(c["exit_ticks"][0] for c in contracts), max(c["exit_ticks"][1] for c in contracts)]
        merged["exit_set"] = _hull([c["exit_set"] for c in contracts])
    else:
        merged["goal_ticks"] = list(goal_ticks)
    return merged


def _candidates(lo: float, hi: float, regions: list[dict[str, float]], field: str) -> list[float]:
    """A point on every face of the region rule's threshold arrangement within [lo, hi]."""
    cuts = sorted({lo, hi, *(r[field] for r in regions if field in r and lo < r[field] < hi)})
    return sorted(set(cuts) | {(a + b) / 2 for a, b in zip(cuts, cuts[1:])})


def _rule_at(x: float, y: float, regions: list[dict[str, float]]) -> int:
    for i, r in enumerate(regions):
        if x >= r.get("x_min", -np.inf) and y >= r.get("y_min", -np.inf):
            return i
    return len(regions) - 1


def possible_regions(box: dict[str, list[float]], regions: list[dict[str, float]],
                     exit_line: tuple[str, float] | None = None) -> set[int]:
    """
    Indices (0-based) of the sub-goals the region rule can select in the box,
    as aux_possibleRegions in the MATLAB file. exit_line = (field, bound) marks a
    hand-off box, whose points are strictly below the line: if its upper face in
    that coordinate lies on the line, the face is open and not a candidate (the
    midpoint below it stands for the open interval, where the rule is constant).
    """
    lo, hi = box["lower"], box["upper"]
    xs = _candidates(lo[0], hi[0], regions, "x_min")
    ys = _candidates(lo[1], hi[1], regions, "y_min")
    if exit_line is not None:
        field, bound = exit_line
        d = _POSITION_DIM[field] - 1
        if hi[d] == bound and lo[d] < hi[d]:
            if d == 0:
                xs = [x for x in xs if x != hi[0]]
            else:
                ys = [y for y in ys if y != hi[1]]
    return {_rule_at(x, y, regions) for x in xs for y in ys}


def check_merged(merged: list[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    """What nuXmv needs of the hull contracts; returns the violations."""
    regions = [p["region"] for p in cfg["phases"]]
    problems = []
    for i, (phase, contract) in enumerate(zip(cfg["phases"], merged)):
        for box in contract["stay_positions"]:
            if possible_regions(box, regions) != {i}:
                problems.append(f"{phase['name']}: stay box at tick {box['tick']} leaves its region")
        exit_line = (phase["exits_through"], phase["region"][phase["exits_through"]]) if "exits_through" in phase else None
        if "exit_set" in contract and possible_regions(contract["exit_set"], regions, exit_line) != {i + 1}:
            problems.append(f"{phase['name']}: hand-off box leaves the next region")
    entry_lo = sum(c["exit_ticks"][0] for c in merged[:-1])
    entry_hi = sum(c["exit_ticks"][1] for c in merged[:-1])
    horizon = cfg["plant"]["horizon_steps"]
    g_lo, g_hi = cfg["chains"]["goal_ticks"]
    if not (g_lo <= horizon - entry_hi and horizon - entry_lo <= g_hi):
        problems.append(f"the horizon falls at relative ticks [{horizon - entry_hi}, {horizon - entry_lo}] of the last "
                        f"sub-goal, outside goal_ticks [{g_lo}, {g_hi}]")
    return problems


def _box_in(inner: dict[str, list[float]], outer: dict[str, list[float]], tol: float = 0.0) -> bool:
    return all(o - tol <= i for i, o in zip(inner["lower"], outer["lower"])) and \
        all(i <= o + tol for i, o in zip(inner["upper"], outer["upper"]))


def check_chain(label: str, chain: dict[str, Any], piece: dict[str, list[float]] | None,
                names: list[str]) -> list[str]:
    """
    That a chain is the one asked for and its contracts link up: it starts from its
    initial piece, proves the configured sub-goals in order, and every hand-off box
    lies in the next sub-goal's start set. Returns the problems.
    """
    contracts = _as_list(chain["contracts"])
    problems = []
    got = [c["name"] for c in contracts]
    if got != names:
        problems.append(f"chain {label}: sub-goals {got}, expected {names}")
        return problems
    if piece is not None and not (_box_in(piece, contracts[0]["start_set"]) and _box_in(contracts[0]["start_set"], piece)):
        problems.append(f"chain {label}: first start set {contracts[0]['start_set']} is not its piece {piece}")
    for i in range(len(contracts) - 1):
        if not _box_in(contracts[i]["exit_set"], contracts[i + 1]["start_set"]):
            problems.append(f"chain {label}: {names[i]}'s hand-off box is not in {names[i + 1]}'s start set")
    return problems


def merge_chains(chains: dict[str, dict[str, Any]], cfg: dict[str, Any],
                 pieces: dict[str, dict[str, list[float]]] | None = None) -> dict[str, Any]:
    """
    The hull contracts nuXmv gets. pieces (label -> initial piece) must be the
    chains' pieces; they are checked to cover the configured initial set.
    """
    names = [p["name"] for p in cfg["phases"]]
    result: dict[str, Any] = {
        "cora_version": next(iter(chains.values()))["cora_version"],
        "proof_sec": sum(c["proof_sec"] for c in chains.values()),
        "chains": [{"piece": label, "initial_set": _as_list(c["contracts"])[0]["start_set"], "status": c["status"],
                    "proof_sec": c["proof_sec"]} for label, c in chains.items()],
        "contracts": [], "status": "UNKNOWN", "failure": "",
    }
    failed = [label for label, c in chains.items() if c["status"] != VERIFIED]
    if failed:
        result["failure"] = f"chains not verified: {', '.join(failed)}"
        return result
    if pieces is not None:
        expected = dict(split_initial_set(cfg))
        if set(pieces) != set(expected) or set(chains) != set(expected) or \
                any(pieces[k] != expected[k] for k in expected):
            result["failure"] = "the chains' pieces are not the configured split of the initial set"
            return result
    problems = [p for label, c in chains.items()
                for p in check_chain(label, c, pieces.get(label) if pieces else None, names)]
    if problems:
        result["failure"] = "; ".join(problems)
        return result
    per_phase = [[_as_list(c["contracts"])[i] for c in chains.values()] for i in range(len(names))]
    stale = [label for label, c in chains.items()
             if list(_as_list(c["contracts"])[-1]["goal_ticks"]) != list(cfg["chains"]["goal_ticks"])]
    if stale:
        result["failure"] = f"chains checked other goal ticks than {cfg['chains']['goal_ticks']}: {', '.join(stale)}"
        return result
    result["contracts"] = [merge_phase(n, cs, cfg["chains"]["goal_ticks"]) for n, cs in zip(names, per_phase)]
    problems = check_merged(result["contracts"], cfg)
    if problems:
        result["failure"] = "; ".join(problems)
    else:
        result["status"] = VERIFIED
    return result


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


def run_verification(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Run CORA on every chain, merge, and write the contracts JSON.

    cfg keys: domain_config (parsed YAML), network_dir, output_path, matlab_bin, cora_dir (or None),
    and optionally fresh (True: re-prove every contract instead of reusing the chains' earlier output).
    Returns metrics for pipeline_report.json.
    """
    print("\n" + "=" * 60)
    print("[1/3] SUB-GOAL CONTRACTS (CORA)")
    print("=" * 60)
    domain = cfg["domain_config"]
    output_path = Path(cfg["output_path"]).resolve()
    chain_dir = output_path.parent / f"{output_path.stem}_chains"
    chain_dir.mkdir(parents=True, exist_ok=True)
    pieces = split_initial_set(domain)
    only = cfg.get("only_pieces")
    if only:
        pieces = [(label, piece) for label, piece in pieces if label in only]
    print(f"  {len(pieces)} chains, {domain['chains']['workers']} at a time -> {chain_dir}", flush=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=domain["chains"]["workers"]) as pool:
        futures = {label: pool.submit(run_chain, cfg, label, piece, chain_dir / f"piece_{label}.json")
                   for label, piece in pieces}
        chains = {label: f.result() for label, f in futures.items()}
    wall_sec = time.perf_counter() - t0
    if only:
        print(f"  [{wall_sec:.1f}s]  probed chains: " + ", ".join(f"{k} {c['status']}" for k, c in chains.items()))
        return {"wall_sec": round(wall_sec, 3), "status": "PROBE", "chains": len(chains), "skipped": False}

    result = merge_chains(chains, domain, dict(pieces))
    result["elapsed_sec"] = wall_sec
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"  [{wall_sec:.1f}s]  {result['status']}  {result['failure']}  ->  {output_path}")
    return {
        "wall_sec":  round(wall_sec, 3),
        "status":    result["status"],
        "chains":    len(chains),
        "contracts": [{"name": c["name"], "status": c["status"], "branches": c["branches"]}
                      for c in result["contracts"]],
        "skipped":   False,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Prove the two-room NSBT's sub-goal contracts with CORA.")
    p.add_argument("--output", required=True, help="Destination contracts JSON (chains go next to it)")
    p.add_argument("--config", default=str(_DEFAULT_DOMAIN_CONFIG))
    p.add_argument("--networks", default=str(_HERE / "networks"))
    p.add_argument("--matlab", default="matlab")
    p.add_argument("--cora-dir", default=None, help="CORA root (omit if CORA is already on the MATLAB path)")
    p.add_argument("--fresh", action="store_true", help="re-prove every contract (default: reuse earlier chains)")
    p.add_argument("--disturbance", type=float, nargs=2, metavar=("E1", "E2"), default=None,
                   help="bound on the disturbance of u1 and u2 (overrides the config's cora.control_disturbance)")
    p.add_argument("--pieces", nargs="*", default=None,
                   help="only these chains (labels like 0_0); the result is not merged (for probing)")
    p.add_argument("--workers", type=int, default=None, help="chains at a time (overrides the config's chains.workers)")
    args = p.parse_args()
    domain = load_config(args.config)
    if args.workers:
        domain["chains"]["workers"] = args.workers
    if args.disturbance is not None:
        domain["cora"]["control_disturbance"] = list(args.disturbance)
    run_verification({"domain_config": domain, "only_pieces": args.pieces, "network_dir": args.networks,
                      "output_path": args.output, "matlab_bin": args.matlab, "cora_dir": args.cora_dir,
                      "fresh": args.fresh})


if __name__ == "__main__":
    main()
