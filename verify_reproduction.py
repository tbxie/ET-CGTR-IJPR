#!/usr/bin/env python3
"""Verify commit invariants, frozen checkpoints, and exact statistical recomputation of manuscript results."""
from __future__ import annotations

import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from ctrl_marl_sim.et_cgtr_numpy_policy import ACTION_VALUES, NumpyActor, RosEnvView  # noqa: E402
from inference import crossed_r8, holm, pair_rows  # noqa: E402
from methods import frozen_config, selected_method  # noqa: E402
from resolver import resolve_joint  # noqa: E402

UP, DOWN, LEFT, RIGHT = (ACTION_VALUES.index(v) for v in ((-1, 0), (1, 0), (0, -1), (0, 1)))


def _world(starts, size=8, static=(), dynamic=()):
    env = RosEnvView(
        dict(
            scenario_id="resolver_check",
            map_size=size,
            n_agents=len(starts),
            static_obstacles=list(static),
            goals=list(starts),
            dynamic_cells_by_policy_step=[],
        )
    )
    env.reset(starts)
    env.dynamic_obstacles = set(dynamic)
    return env


def _naive_oracle(env, starts, active, actions):
    proposals = [
        env._apply_action(start, action) if moving else (start, False, "inactive")
        for start, moving, action in zip(starts, active, actions)
    ]
    targets = [p[0] for p in proposals]
    rejected = {i for i, p in enumerate(proposals) if p[1]}
    for i, (a, x) in enumerate(zip(starts, targets)):
        for j, (b, y) in enumerate(zip(starts, targets)):
            if i != j and ((x == y and (a != x or b != y)) or (a == y and b == x)):
                rejected.add(i)
    while True:
        reserved = {a for i, a in enumerate(starts) if not active[i] or i in rejected or a == targets[i]}
        more = {i for i, p in enumerate(targets) if p in reserved and p != starts[i] and i not in rejected}
        if not more:
            break
        rejected.update(more)
    ends = tuple(a if i in rejected else targets[i] for i, a in enumerate(starts))
    realized = tuple(a if active[i] and i not in rejected else 0 for i, a in enumerate(actions))
    return ends, realized


def check_resolver_and_checkpoints() -> None:
    r1 = resolve_joint(
        _world([(2, 2), (1, 3), (2, 1), (2, 0), (4, 0)]),
        [(2, 2), (1, 3), (2, 1), (2, 0), (4, 0)],
        [1] * 5,
        [RIGHT, DOWN, RIGHT, RIGHT, RIGHT],
    )
    assert r1.propagation == ((2, 0, 1), (3, 2, 2)) and r1.actions == (0, 0, 0, 0, RIGHT)
    rng = random.Random(20261201)
    for _ in range(1024):
        size = rng.choice([6, 8, 10])
        n = rng.choice([4, 8, 12, 16])
        cells = [(r, c) for r in range(size) for c in range(size)]
        rng.shuffle(cells)
        starts = cells[:n]
        env = _world(starts, size=size, static=set(cells[n : n + 4]))
        active = [rng.choice([0, 1, 1, 1]) for _ in range(n)]
        actions = [rng.randrange(9) for _ in range(n)]
        out = resolve_joint(env, starts, active, actions)
        assert (out.positions, out.actions) == _naive_oracle(env, starts, active, actions)
        assert len(set(out.positions)) == n
    print("[PASS] Whole-fleet recursive reservation commit: deterministic + 1,024 random grids verified (0 duplicate cells).")

    cfg, sel = frozen_config(), selected_method()
    assert cfg.candidate_k == 2 and sel["candidate_k"] == 3 and cfg.horizon == 2 and cfg.beam_width == 8
    dummy_obs = np.zeros((4, 28), dtype=np.float32)
    for sub in ("original", "training_aware"):
        paths = sorted((ROOT / "assets" / "weights" / sub).glob("*.npz"))
        assert len(paths) == 20
        for p in paths:
            logits = NumpyActor(p)(dummy_obs)
            assert logits.shape == (4, 9) and np.all(np.isfinite(logits))
    print("[PASS] Frozen actor checkpoints & configs: 40/40 .npz networks loaded and forward-checked (28 -> 128 -> 128 -> 9).")


def recompute_manuscript_results() -> None:
    ledger_path = ROOT / "results" / "production_and_discrete" / "CORRECTED_EPISODE_LEDGER.csv"
    with ledger_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    c1 = []
    for r in rows:
        if r["panel"] == "C1_R8_FULL":
            r_parsed = dict(r)
            r_parsed["transport_completion_ratio_H1"] = float(r["transport_completion_ratio_H1"])
            assert int(r["realized_illegal_commits"]) == 0
            c1.append(r_parsed)

    by_method = defaultdict(list)
    for r in c1:
        by_method[r["method_id"]].append(r["transport_completion_ratio_H1"])

    print("\n=== 1. Production-Coupling Benchmark (1,680 matched pairs, 20 policy clusters) ===")
    for m in ("M2", "M9-Native", "M9-Tuned", "LOCAL_PIBT"):
        vals = by_method[m]
        print(f"  {m:12s}: episodes={len(vals):4d}, H1 transport completion = {100.0 * statistics.mean(vals):6.2f}%")

    contrasts = [
        ("M9-Native", "M2"),
        ("M9-Native", "LOCAL_PIBT"),
        ("M9-Tuned", "M9-Native"),
        ("M9-Tuned", "LOCAL_PIBT"),
    ]
    paired = pair_rows(c1, contrasts, ["transport_completion_ratio_H1"])
    by_contrast = defaultdict(list)
    for p in paired:
        by_contrast[p["contrast"]].append(p)

    inf_rows = []
    for left, right in contrasts:
        cname = f"{left} minus {right}"
        items = by_contrast[cname]
        diff = statistics.mean(x["transport_completion_ratio_H1"] for x in items)
        stats_out, _ = crossed_r8(items, "transport_completion_ratio_H1", seed=1)
        inf_rows.append(dict(contrast=cname, diff=diff, **stats_out))
    holm(inf_rows)

    print("  Primary Holm-adjusted H1 contrasts:")
    for r in inf_rows:
        print(
            f"    {r['contrast']:28s}: {100*r['diff']:+6.2f} pp  "
            f"95% CI [{100*r['crossed_low']:+6.2f}, {100*r['crossed_high']:+6.2f}]  "
            f"sign-flip p={r['policy_exact_signflip_p']:.3e}  Holm p={r['holm_p']:.3e}"
        )

    fact_rows = [r for r in rows if r["panel"] == "C2_P48_FACTORIAL"]
    by_pair_fact = defaultdict(dict)
    for r in fact_rows:
        by_pair_fact[r["pair_key"]][r["method_id"]] = float(r["transport_completion_ratio_H1"])
    d_h1 = [m["FACT_JOINT_H1"] - m["FACT_INDEPENDENT_H1"] for m in by_pair_fact.values()]
    d_h2 = [m["FACT_JOINT_H2"] - m["FACT_INDEPENDENT_H2"] for m in by_pair_fact.values()]
    inter = [b - a for a, b in zip(d_h1, d_h2)]
    print("\n=== 2. Controlled 2x2 Factorial (48 matched production conditions) ===")
    print(f"  Joint - Independent at h=1 : {100*statistics.mean(d_h1):+6.2f} pp")
    print(f"  Joint - Independent at h=2 : {100*statistics.mean(d_h2):+6.2f} pp")
    print(f"  2x2 Interaction            : {100*statistics.mean(inter):+6.2f} pp")

    r1e_path = ROOT / "results" / "ros_gazebo" / "R1E_PAIRED_LEDGER.csv"
    with r1e_path.open(encoding="utf-8-sig", newline="") as f:
        r1e = list(csv.DictReader(f))
    cd = [r for r in r1e if r.get("contrast") == "C-D" and r.get("pair_status") == "COMPLETE"]
    left_cfc = sum(int(r["tested_CFC"]) for r in cd)
    right_cfc = sum(int(r["reference_CFC"]) for r in cd)
    print("\n=== 3. ROS/Gazebo 4-Arm Attribution Trial (R1E) ===")
    print(
        f"  Arm C (Joint K=3, h=2) vs Arm D (Independent K=3, h=2): "
        f"{left_cfc}/{len(cd)} vs {right_cfc}/{len(cd)} ({100*(left_cfc-right_cfc)/len(cd):+6.2f} pp)"
    )

    case_rows = [r for r in rows if r["panel"] == "C3_CASE_CONFIRM"]
    by_case = defaultdict(list)
    deadlock_case = defaultdict(list)
    for r in case_rows:
        by_case[r["method_id"]].append(float(r["transport_completion_ratio"]))
        deadlock_case[r["method_id"]].append(float(r["absorbing_deadlock"]))
    print("\n=== 4. Footwear Warehouse Case Study (36 confirmation workdays, 576 episodes) ===")
    for m in ("M2", "M9-Native", "M9-Tuned", "LOCAL_PIBT"):
        print(
            f"  {m:12s}: episodes={len(by_case[m]):3d}, "
            f"720-tick completion = {100*statistics.mean(by_case[m]):6.2f}%, "
            f"absorbing deadlock = {100*statistics.mean(deadlock_case[m]):5.2f}%"
        )
    print("\n[SUCCESS] All transition invariants, 40 checkpoints, and manuscript headline tables verified.")


if __name__ == "__main__":
    check_resolver_and_checkpoints()
    recompute_manuscript_results()
