#!/usr/bin/env python3
"""Run closed-loop ET-CGTR simulations from frozen checkpoints and scenario manifests."""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from common import write_csv  # noqa: E402
from navigation import run_navigation  # noqa: E402
from production import run_production  # noqa: E402


def _load_manifest() -> list[dict[str, str]]:
    manifest = ROOT / "assets" / "scenarios" / "SCENARIO_MANIFEST.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _find_pair(rows: list[dict[str, str]], panel: str, predicate) -> dict[str, dict[str, str]]:
    for r in rows:
        if r["panel"] == panel and predicate(r):
            pk = r["pair_key"]
            return {x["method_id"]: x for x in rows if x["pair_key"] == pk}
    raise RuntimeError(f"No matching scenario found in panel {panel}")


def run_demo(rows: list[dict[str, str]]) -> None:
    print("Running live closed-loop ET-CGTR simulations with frozen actor checkpoints...\n")

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        # 1. Production-Coupling Benchmark
        prod_arms = _find_pair(
            rows,
            "C1_R8_FULL",
            lambda r: r["instance_id"] == "layout_1__job_set_2"
            and r["scenario_id"] == "mdv2_s2_staggered_double_junction"
            and r["backbone"] == "IPPO-Local"
            and r["training_seed"] == "1003",
        )
        print("1) Production-Coupling Benchmark (layout_1__job_set_2, IPPO-Local_seed1003, 4 AGVs):")
        for method in ("M2", "M9-Native", "M9-Tuned", "LOCAL_PIBT"):
            unit = dict(prod_arms[method])
            res, _, _, _ = run_production(unit, out_dir / f"prod_{method}")
            assert int(res["discrete_realized_collision_count"]) == 0
            print(
                f"   {method:12s} -> H1 completion = {100*float(res['transport_completion_ratio_H1']):6.2f}% "
                f"({res['transport_completed_H1']}/{res['transport_request_count']}), "
                f"p95 latency = {float(res['decision_latency_p95_ms']):5.2f} ms, "
                f"illegal/overlap commits = {res['discrete_realized_collision_count']}"
            )

        # 2. 16-AGV Route-Overlap Scale Navigation
        scale_arms = _find_pair(
            rows,
            "C4_SCALE",
            lambda r: r["fleet_size"] == "16" and r["offered_load"] == "low" and r["backbone"] == "IPPO-Local",
        )
        print(f"\n2) 16-AGV Route-Overlap Navigation ({scale_arms['M2']['scenario_id']}, group cap = 4):")
        for method in ("M2", "M9-Tuned", "LOCAL_PIBT"):
            unit = dict(scale_arms[method])
            res, _, _, _ = run_navigation(unit, out_dir / f"scale_{method}")
            assert int(res["realized_overlap_pairs"]) == 0
            print(
                f"   {method:12s} -> completion = {100*float(res['transport_completion_ratio']):6.2f}% "
                f"({res['transport_completed']}/{res['transport_total']}), "
                f"p95 latency = {float(res['decision_latency_p95_ms']):5.2f} ms, "
                f"illegal/overlap commits = {res['realized_overlap_pairs']}"
            )

        # 3. Footwear Manufacturer Warehouse Case Study
        case_arms = _find_pair(
            rows,
            "C3_CASE_CONFIRM",
            lambda r: r["workload"] == "2023-08-08" and r["offered_load"] == "overlap" and r["backbone"] == "IPPO-Local",
        )
        print("\n3) Footwear Warehouse Case Study (Workday 2023-08-08, overlap load, 4 AGVs):")
        for method in ("M2", "M9-Tuned", "LOCAL_PIBT"):
            unit = dict(case_arms[method])
            res, _, _, _ = run_navigation(unit, out_dir / f"case_{method}")
            assert int(res["realized_overlap_pairs"]) == 0
            print(
                f"   {method:12s} -> 720-tick completion = {100*float(res['transport_completion_ratio']):6.2f}% "
                f"({res['transport_completed']}/{res['transport_total']}), "
                f"deadlock = {res['absorbing_deadlock']}, "
                f"p95 latency = {float(res['decision_latency_p95_ms']):5.2f} ms"
            )

    print("\n[SUCCESS] Quickstart closed-loop simulations finished with 0 occupancy violations.")


def run_panel_batch(rows: list[dict[str, str]], panel: str, limit: int | None, out_csv: Path) -> None:
    selected = [r for r in rows if r["panel"] == panel]
    if not selected:
        valid = sorted({r["panel"] for r in rows})
        raise ValueError(f"Unknown panel {panel!r}. Available panels: {valid}")
    if limit is not None:
        selected = selected[:limit]

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        for idx, unit in enumerate(selected, 1):
            runner = run_navigation if unit["suite"] in {"E2", "E6"} else run_production
            res, _, _, _ = runner(dict(unit), out_dir / unit["unit_id"])
            merged = dict(unit)
            merged.update(res)
            results.append(merged)
            if idx % 10 == 0 or idx == len(selected):
                print(f"[{idx}/{len(selected)}] finished {unit['unit_id']} ({unit['method_id']})")

    write_csv(out_csv, results)
    print(f"Saved {len(results)} episode outcomes to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ET-CGTR closed-loop simulations from SCENARIO_MANIFEST.csv.")
    parser.add_argument("--panel", type=str, default="", help="Optional benchmark panel ID (e.g., C1_R8_FULL, C2_P48_FACTORIAL, C4_SCALE, C3_CASE_CONFIRM).")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of episodes to execute.")
    parser.add_argument("--out", type=Path, default=Path("reproduced_episodes.csv"), help="Output CSV path when --panel is specified.")
    args = parser.parse_args()

    rows = _load_manifest()
    if not args.panel:
        run_demo(rows)
    else:
        run_panel_batch(rows, args.panel, args.limit, args.out)


if __name__ == "__main__":
    main()
