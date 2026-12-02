from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import signal
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


VERSION = "NOT_APPLICABLE_NO_GIT"
METHODS = ("M2", "M9", "M11", "M12", "M16")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def run_checked(command: Sequence[str], log_path: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True, timeout=timeout, check=True)


def wait_service(name: str, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        probe = subprocess.run(["ros2", "service", "list"], capture_output=True, text=True, timeout=10)
        if probe.returncode == 0 and name in probe.stdout.splitlines():
            return
        time.sleep(1.0)
    raise TimeoutError(name)


def stop_owned_process(process: subprocess.Popen[str], token: str) -> None:
    if process.poll() is not None:
        return
    if token not in " ".join(map(str, process.args)):
        raise RuntimeError("refusing to stop process without v12 ownership token")
    for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 10), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def resource_snapshot(root: Path) -> Dict[str, float]:
    memory_gb = 0.0
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            memory_gb = float(line.split()[1]) / 1024.0 / 1024.0
            break
    stat = os.statvfs(root)
    return {
        "memory_available_gb": memory_gb,
        "disk_available_gb": stat.f_bavail * stat.f_frsize / 1024.0 ** 3,
        "normalized_load1": os.getloadavg()[0] / max(1, os.cpu_count() or 1),
    }


def wait_for_resources(root: Path, log_path: Path) -> None:
    while True:
        row = resource_snapshot(root)
        if row["memory_available_gb"] >= 16.0 and row["disk_available_gb"] >= 100.0 and row["normalized_load1"] <= 0.70:
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.time(), "status": "PAUSED_FOR_FOREIGN_RESOURCE_LOAD", **row}) + "\n")
        time.sleep(30.0)


def start_world(root: Path, scenario: Dict[str, Any], logs: Path, token: str) -> subprocess.Popen[str]:
    logs.mkdir(parents=True, exist_ok=True)
    world = root / "generated" / "worlds" / f"{scenario['world_group']}.world"
    handle = (logs / f"gazebo_{scenario['world_group']}.log").open("w", encoding="utf-8")
    # Keep the exported V2 GAZEBO_MASTER_URI. gazebo_ros/gzserver.launch.py
    # replaces the environment and silently reverts to the default master.
    command = [
        "gzserver", str(world), "-slibgazebo_ros_init.so", "-slibgazebo_ros_factory.so", "-slibgazebo_ros_force_system.so",
        "--ros-args", "--params-file", str(root / "configs" / "gazebo_clock_v12.yaml"), "--",
    ]
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    process.args = [*command, token]
    process._v12_log_handle = handle
    try:
        wait_service("/spawn_entity", 120.0)
        wait_service("/gazebo/set_entity_state", 60.0)
        size, resolution = int(scenario["map_size"]), float(scenario["cell_resolution_m"])
        center = (size - 1) / 2.0
        for index, cell in enumerate(scenario["starts"]):
            row, col = cell
            x, y = (col - center) * resolution, (row - center) * resolution
            run_checked([
                "ros2", "run", "gazebo_ros", "spawn_entity.py",
                "-entity", f"ctrl_agv_{index}",
                "-file", str(root / "generated" / "robots" / f"agent_{index}" / "model.sdf"),
                "-x", str(x), "-y", str(y), "-z", "0.01", "-timeout", "60.0",
            ], logs / f"spawn_{scenario['world_group']}_agent{index}.log", 90.0)
        required = {"/gazebo/model_states"}
        required.update(f"/agent_{i}/cmd_vel" for i in range(int(scenario["n_agents"])))
        required.update(f"/agent_{i}/contacts" for i in range(int(scenario["n_agents"])))
        deadline = time.monotonic() + 30.0
        missing = sorted(required)
        while time.monotonic() < deadline:
            topics = subprocess.run(["ros2", "topic", "list"], capture_output=True, text=True, timeout=30, check=True).stdout.splitlines()
            missing = sorted(required - set(topics))
            if not missing:
                break
            time.sleep(0.5)
        if missing:
            raise RuntimeError(f"missing topics: {missing}")
        return process
    except Exception:
        stop_owned_process(process, token)
        handle.close()
        raise


def command_for(root: Path, study: Path, scenario_file: Path, row: Dict[str, str], output: Path) -> list[str]:
    kind = "training_aware" if row["method_id"] == "M16" else "original"
    weights = study / "weights" / kind / f"{row['backbone'].replace('/', '-')}_seed{row['repeat_seed']}.npz"
    return [
        "ros2", "run", "ctrl_marl_sim", "et_cgtr_paper_episode",
        "--scenario-file", str(scenario_file), "--scenario-id", row["scenario_id"],
        "--method", row["method_id"], "--backbone", row["backbone"],
        "--repeat-seed", row["repeat_seed"], "--weights", str(weights),
        "--config", str(study / "configs" / "FROZEN_BEST_CONFIG.json"),
        "--controller-config", str(study / row.get("controller_config_path", "configs/FROZEN_CONTROLLER_V11.json")),
        "--output-dir", str(output),
    ]


def engineering_accepted(summary: Dict[str, Any]) -> bool:
    return (
        int(summary.get("runtime_failure", 1)) == 0
        and 19.0 - 1e-9 <= float(summary.get("controller_frequency_hz", 0.0)) <= 21.0 + 1e-9
        and float(summary.get("controller_time_gap_p95_s", 99.0)) <= 0.075 + 1e-9
        and float(summary.get("controller_time_gap_max_s", 99.0)) <= 0.20 + 1e-9
    )


def accepted_path(output: Path, row: Dict[str, str]) -> Path:
    return output / "runs" / row["run_id"] / "accepted_summary.json"


def load_completed_unit(output: Path, rows: Sequence[Dict[str, str]]) -> list[Dict[str, Any]] | None:
    paths = [accepted_path(output, row) for row in rows]
    if all(path.exists() for path in paths):
        return [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return None


def next_attempt(output: Path, rows: Sequence[Dict[str, str]]) -> int:
    values = [0]
    for row in rows:
        run_root = output / "runs" / row["run_id"]
        if run_root.exists():
            for item in run_root.glob("attempt*"):
                try:
                    values.append(int(item.name.replace("attempt", "")))
                except ValueError:
                    pass
    return max(values) + 1


def run_unit(root: Path, study: Path, scenario_file: Path, output: Path,
             rows: Sequence[Dict[str, str]], logs: Path) -> list[Dict[str, Any]]:
    completed = load_completed_unit(output, rows)
    if completed is not None:
        return completed
    first_attempt = next_attempt(output, rows)
    pairing_id = rows[0]["pairing_unit_id"]
    for attempt in range(first_attempt, 4):
        results: list[Dict[str, Any]] = []
        unit_ok = True
        for row in rows:
            attempt_dir = output / "runs" / row["run_id"] / f"attempt{attempt}"
            command = command_for(root, study, scenario_file, row, attempt_dir)
            try:
                run_checked(command, logs / f"{row['run_id']}_attempt{attempt}.log", 900.0)
                result = json.loads((attempt_dir / "summary.json").read_text(encoding="utf-8"))
                result["attempt"] = attempt
                result["engineering_acceptance"] = int(engineering_accepted(result))
            except Exception as exc:
                result = {
                    "schema": "ETCGTRRosPaperRunRecordV12", "run_id": row["run_id"],
                    "scenario_id": row["scenario_id"], "method_id": row["method_id"],
                    "backbone": row["backbone"], "repeat_seed": int(row["repeat_seed"]),
                    "runtime_failure": 1, "runtime_error": repr(exc), "attempt": attempt,
                    "engineering_acceptance": 0, "version_control": VERSION,
                }
                attempt_dir.mkdir(parents=True, exist_ok=True)
                (attempt_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            results.append(result)
            if not int(result["engineering_acceptance"]):
                unit_ok = False
                break
        if unit_ok and len(results) == len(rows):
            for row, result in zip(rows, results):
                path = accepted_path(output, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                temporary.replace(path)
            marker = output / "paired_units" / f"{pairing_id}.complete.json"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({
                "pairing_unit_id": pairing_id, "attempt": attempt,
                "run_ids": [row["run_id"] for row in rows],
                "method_ids": [row["method_id"] for row in rows],
                "version_control": VERSION,
            }, indent=2), encoding="utf-8")
            return results
    raise RuntimeError(f"engineering gate failed after three atomic-unit attempts: {pairing_id}")


def group_units(rows: Iterable[Dict[str, str]]) -> list[list[Dict[str, str]]]:
    grouped: dict[str, list[Dict[str, str]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        key = row["pairing_unit_id"]
        if key not in grouped:
            order.append(key)
        grouped[key].append(row)
    return [grouped[key] for key in order]


def update_progress(output: Path, matrix: Sequence[Dict[str, str]]) -> None:
    completed = sum(int(accepted_path(output, row).exists()) for row in matrix)
    payload = {
        "schema": "ETCGTRRosPaperSuiteV12", "expected_runs": len(matrix),
        "completed_records": completed, "remaining_runs": len(matrix) - completed,
        "updated_unix": time.time(), "host": {
            "platform": platform.platform(), "python": platform.python_version(),
        }, "version_control": VERSION,
    }
    temporary = output / "suite_progress.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(output / "suite_progress.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--scenario-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-sentinel", type=Path)
    args = parser.parse_args()
    root, study = args.root.resolve(), args.study_root.resolve()
    matrix = read_csv(args.matrix)
    scenarios = json.loads(args.scenario_file.read_text(encoding="utf-8"))
    scenario_map = {row["scenario_id"]: row for row in scenarios}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    token = f"ETCGTR_MAP_DIVERSITY_V2_{int(time.time())}_{os.getpid()}"
    (output / "runtime_context.json").write_text(json.dumps({
        "token": token, "pid": os.getpid(), "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "gazebo_master_uri": os.environ.get("GAZEBO_MASTER_URI"),
        "ign_partition": os.environ.get("IGN_PARTITION"),
        "foreign_gazebo": "CONCURRENT_VOLATILE_READ_ONLY",
        "version_control": VERSION,
    }, indent=2), encoding="utf-8")
    update_progress(output, matrix)
    for world_group in dict.fromkeys(row["world_group"] for row in matrix):
        world_rows = [row for row in matrix if row["world_group"] == world_group]
        representative = scenario_map[world_rows[0]["scenario_id"]]
        wait_for_resources(root, logs / "resource_wait.jsonl")
        gazebo = start_world(root, representative, logs, token)
        try:
            for unit_rows in group_units(world_rows):
                if args.stop_sentinel and args.stop_sentinel.exists():
                    update_progress(output, matrix)
                    return
                wait_for_resources(root, logs / "resource_wait.jsonl")
                run_unit(root, study, args.scenario_file.resolve(), output, unit_rows, logs)
                update_progress(output, matrix)
        finally:
            stop_owned_process(gazebo, token)
            gazebo._v12_log_handle.close()
    update_progress(output, matrix)


if __name__ == "__main__":
    main()
