from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


VERSION = "NOT_APPLICABLE_NO_GIT"
BACKBONES = ("IPPO-Local", "MAPPO/Base")
METHODS = ("M2", "M9")
SEEDS = tuple(range(1001, 1011))

BASE = Path(__file__).resolve().parents[1]
PRODUCTION = BASE / "assets" / "production"
V2 = BASE / "assets"
V2_PACKAGE = BASE
sys.path.insert(0, str(V2_PACKAGE))

from ctrl_marl_sim.et_cgtr_core import ETCGTRConfig  # noqa: E402
from ctrl_marl_sim.et_cgtr_numpy_policy import NumpyActor  # noqa: E402
from ctrl_marl_sim.et_cgtr_policy_v11 import DeterministicETCGTRRosAdapter  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=32)
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # Event records are intentionally sparse and later event types may add
    # fields (for example ``agv_id``).  Build a deterministic first-seen union
    # instead of assuming that the first event contains the complete schema.
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fieldnames.append(field)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def stable_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()


def natural_job_key(job_id: str) -> tuple[int, str]:
    digits = "".join(character for character in job_id if character.isdigit())
    return (int(digits) if digits else 10**9, job_id)


@lru_cache(maxsize=1)
def source_scenarios() -> dict[str, dict[str, Any]]:
    payload = json.loads((V2 / "generated" / "scenarios.json").read_text(encoding="utf-8"))
    values = payload if isinstance(payload, list) else payload.get("scenarios", [])
    return {row["scenario_id"]: row for row in values}


@lru_cache(maxsize=1)
def load_config() -> ETCGTRConfig:
    path = V2 / "configs" / "FROZEN_BEST_CONFIG.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("config_sha256", None)
    return ETCGTRConfig(**payload)


def checkpoint_path(backbone: str, method: str, seed: int) -> Path:
    kind = "training_aware" if method == "M16" else "original"
    label = backbone.replace("/", "-")
    return V2 / "weights" / kind / f"{label}_seed{seed}.npz"


@lru_cache(maxsize=40)
def load_actor(path: Path) -> NumpyActor:
    return NumpyActor(path)


def shortest_distance(static_obstacles: set[tuple[int, int]], map_size: int, start: tuple[int, int], goal: tuple[int, int]) -> float:
    if start == goal:
        return 0.0
    actions = ((-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1))
    queue: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    best = {start: 0.0}
    while queue:
        distance, cell = heapq.heappop(queue)
        if distance > best[cell] + 1e-12:
            continue
        if cell == goal:
            return distance
        for dr, dc in actions:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < map_size and 0 <= nxt[1] < map_size) or nxt in static_obstacles:
                continue
            if dr and dc and ((cell[0] + dr, cell[1]) in static_obstacles or (cell[0], cell[1] + dc) in static_obstacles):
                continue
            candidate = distance + (math.sqrt(2.0) if dr and dc else 1.0)
            if candidate + 1e-12 < best.get(nxt, float("inf")):
                best[nxt] = candidate
                heapq.heappush(queue, (candidate, nxt))
    return float("inf")


def jain(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    denominator = len(array) * float(np.square(array).sum())
    return float(array.sum() ** 2 / denominator) if denominator > 0 else 1.0


class ProductionEpisode:
    def __init__(self, unit: dict[str, str], output_dir: Path) -> None:
        self.unit = unit
        self.output_dir = output_dir
        self.instance_id = unit["instance_id"]
        self.map_id = unit["scenario_id"]
        self.backbone = unit["backbone"]
        self.method = unit["method_id"]
        self.seed = int(unit["training_seed"])
        self.evaluation_seed = int(unit["evaluation_seed"])
        self.h1 = float(unit["H1_u_b"])
        self.h2 = float(unit["H2_u_b"])
        self.horizon = self.h2
        self.kappa = float(unit["kappa_u_b_per_sim_time_s"])
        self.action_time_sim_s = float(unit["action_time_sim_s"])
        self.move_step_u_b = self.kappa * self.action_time_sim_s
        self.stay_step_u_b = self.kappa * 0.5
        self.runtime_start = time.monotonic()

        scenarios = source_scenarios()
        if self.map_id not in scenarios:
            raise RuntimeError(f"frozen map absent from V2 scenario source: {self.map_id}")
        self.scenario = json.loads(json.dumps(scenarios[self.map_id]))
        self.scenario["scenario_id"] = unit["paired_scenario_id"]
        self.scenario["n_agents"] = 4
        self.static_obstacles = {tuple(value) for value in self.scenario["static_obstacles"]}
        self.map_size = int(self.scenario["map_size"])

        mapping = read_csv(PRODUCTION / "02_MAPPING_AND_CLOCK" / "STATION_MAPPING_FREEZE_R7.csv")
        self.station = {
            row["node_id"]: (int(row["cell_row"]), int(row["cell_col"]))
            for row in mapping if row["scenario_id"] == self.map_id
        }
        for node in ("L", "U", "M1", "M2", "M3", "M4", "H0", "H1", "H2", "H3"):
            if node not in self.station:
                raise RuntimeError(f"station mapping missing {self.map_id}/{node}")
        self.positions = [self.station[f"H{index}"] for index in range(4)]
        if len(set(self.positions)) != 4:
            raise RuntimeError(f"AGV home cells are not unique on {self.map_id}")
        self.scenario["starts"] = [list(cell) for cell in self.positions]
        self.scenario["goals"] = [list(cell) for cell in self.positions]
        self.scenario["start_yaws_rad"] = [0.0] * 4

        weight_path = Path(unit["checkpoint_path"])
        if sha256(weight_path) != unit["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch: {weight_path}")
        self.actor = load_actor(weight_path)
        self.adapter = DeterministicETCGTRRosAdapter(
            self.actor, self.scenario, self.method, load_config(), self.evaluation_seed
        )
        self.adapter.reset(self.positions)
        self.distance_cache: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}

        nominal_ops = read_csv(PRODUCTION / "03_NOMINAL_AND_NEUTRAL" / "NOMINAL_PRODUCTION_OPERATIONS_ALL_OFFICIAL.csv")
        nominal_transport = read_csv(PRODUCTION / "03_NOMINAL_AND_NEUTRAL" / "NOMINAL_PRODUCTION_TRANSPORT_PLAN_ALL_OFFICIAL.csv")
        self.operations = [row for row in nominal_ops if row["instance_id"] == self.instance_id]
        self.requests = [row for row in nominal_transport if row["instance_id"] == self.instance_id]
        if not self.operations or not self.requests:
            raise RuntimeError(f"nominal production input missing for {self.instance_id}")
        self.request_by_job_index = {
            (row["job_id"], int(row["request_index_1based"])): row for row in self.requests
        }
        self.operation_by_job_index = {
            (row["job_id"], int(row["operation_index"])): row for row in self.operations
        }
        self.machine_order: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for row in sorted(self.operations, key=lambda item: (item["machine_id"], int(item["machine_sequence_rank_1based"]))):
            self.machine_order[row["machine_id"]].append((row["job_id"], int(row["operation_index"])))
        self.jobs = sorted({row["job_id"] for row in self.requests}, key=natural_job_key)

        self.time_u_b = 0.0
        self.request_queue: list[dict[str, Any]] = []
        self.request_release: dict[str, float] = {}
        self.request_delivery: dict[str, float] = {}
        self.material_arrival: dict[tuple[str, int], float] = {}
        self.operation_started: dict[tuple[str, int], float] = {}
        self.operation_completed: dict[tuple[str, int], float] = {}
        self.operation_heap: list[tuple[float, str, int]] = []
        self.machine_cursor = {machine: 0 for machine in self.machine_order}
        self.machine_busy_until = {machine: 0.0 for machine in self.machine_order}
        self.machine_processing = {machine: 0.0 for machine in self.machine_order}
        self.machine_starvation_integral = {machine: 0.0 for machine in self.machine_order}
        self.job_completion: dict[str, float] = {}
        self.agv_task: list[dict[str, Any] | None] = [None] * 4
        self.agv_transport_count = [0] * 4
        self.agv_wait_steps = [0] * 4
        self.events: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.policy_steps = 0
        self.no_progress_steps = 0
        self.deadlock_check_count = 0
        self.deadlock_deferred_for_future_event_count = 0
        self.pending_operation_at_first_deadlock_check: int | None = None
        self.time_to_next_production_event: float | None = None
        self.absorbing_deadlock = 0
        self.absorbing_deadlock_time_u_b: float | None = None
        self.deadlock_cycle_signatures: list[str] = []
        self.active_agent_decision_count = 0
        self.h1_snapshot: dict[str, Any] | None = None
        self.h1_wip_integral: float | None = None
        self.h1_machine_starvation_integral: float | None = None
        self.attempt_vertex = 0
        self.attempt_swap = 0
        self.transition_rejection = 0
        self.selected_executed_mismatch = 0
        self.action_flip_count = 0
        self.triggered_group_count = 0
        self.group_repair_count = 0
        self.decision_latencies: list[float] = []
        self.actor_latencies: list[float] = []
        self.discrete_realized_collision = 0
        self.wip_integral = 0.0
        self.last_progress_signature = (0, 0, 0)
        self.termination = "timeout"

        for job_id in self.jobs:
            self.release_request(self.request_by_job_index[(job_id, 1)], 0.0, "initial_inbound_release")

    def log_event(self, kind: str, **values: Any) -> None:
        self.events.append({
            "unit_id": self.unit["unit_id"],
            "event_sequence": len(self.events) + 1,
            "time_u_b": f"{self.time_u_b:.6f}",
            "event_kind": kind,
            "instance_id": self.instance_id,
            "scenario_id": self.map_id,
            "backbone": self.backbone,
            "method_id": self.method,
            "training_seed": self.seed,
            **values,
            "version_control": VERSION,
        })

    def release_request(self, request: dict[str, str], release: float, reason: str) -> None:
        request_id = request["transport_request_id"]
        if request_id in self.request_release:
            raise RuntimeError(f"transport request released twice: {request_id}")
        self.request_release[request_id] = release
        self.request_queue.append({"request": request, "release_u_b": release})
        self.log_event(
            "transport_request_release",
            transport_request_id=request_id,
            job_id=request["job_id"],
            operation_index=int(request["request_index_1based"]),
            origin_node=request["origin_node"],
            destination_node=request["destination_node"],
            details=reason,
        )

    def _integrate_segment(self, new_time: float) -> None:
        dt = new_time - self.time_u_b
        if dt <= 0.0:
            return
        incomplete_jobs = len(self.jobs) - len(self.job_completion)
        self.wip_integral += incomplete_jobs * dt
        for machine, order in self.machine_order.items():
            cursor = self.machine_cursor[machine]
            if cursor >= len(order) or self.machine_busy_until[machine] > self.time_u_b + 1e-12:
                continue
            head = order[cursor]
            if head not in self.material_arrival:
                self.machine_starvation_integral[machine] += dt
        self.time_u_b = new_time

    def snapshot(self, horizon_label: str) -> dict[str, Any]:
        duration = self.h1 if horizon_label == "H1" else self.h2
        requests = len(self.requests)
        operations = len(self.operations)
        jobs = len(self.jobs)
        completed_transport = sum(value <= duration + 1e-9 for value in self.request_delivery.values())
        completed_operations = sum(value <= duration + 1e-9 for value in self.operation_completed.values())
        completed_jobs = sum(value <= duration + 1e-9 for value in self.job_completion.values())
        steps = [row for row in self.steps if float(row["time_u_b"]) < duration - 1e-9]
        active_decisions = sum(sum(json.loads(row["active_agents_json"])) for row in steps)
        vertex = sum(int(row["attempt_vertex_conflict"]) for row in steps)
        swap = sum(int(row["attempt_swap_conflict"]) for row in steps)
        rejection = sum(int(row["transition_rejection_count"]) for row in steps)
        mismatch = sum(
            sum(int(a != b) for a, b in zip(json.loads(row["selected_actions_json"]), json.loads(row["executed_actions_json"])))
            for row in steps
        )
        repairs = sum(int(row["group_repair_count"]) for row in steps)
        triggers = sum(int(row["triggered_group_count"]) for row in steps)
        scale = max(active_decisions, 1)
        return {
            f"transport_completed_{horizon_label}": completed_transport,
            f"transport_completion_ratio_{horizon_label}": completed_transport / requests,
            f"operation_completed_{horizon_label}": completed_operations,
            f"operation_completion_ratio_{horizon_label}": completed_operations / operations,
            f"job_completed_{horizon_label}": completed_jobs,
            f"job_completion_fraction_{horizon_label}": completed_jobs / jobs,
            f"production_progress_ratio_{horizon_label}": (completed_transport + completed_operations) / max(1, requests + operations),
            f"active_agent_decision_count_{horizon_label}": active_decisions,
            f"attempted_vertex_conflicts_{horizon_label}": vertex,
            f"attempted_swap_conflicts_{horizon_label}": swap,
            f"transition_rejection_count_{horizon_label}": rejection,
            f"selected_executed_action_mismatch_count_{horizon_label}": mismatch,
            f"mechanism_triggered_group_count_{horizon_label}": triggers,
            f"group_repair_count_{horizon_label}": repairs,
            f"vertex_conflicts_per_1000_active_decisions_{horizon_label}": 1000.0 * vertex / scale,
            f"swap_conflicts_per_1000_active_decisions_{horizon_label}": 1000.0 * swap / scale,
            f"transition_rejections_per_1000_active_decisions_{horizon_label}": 1000.0 * rejection / scale,
            f"selected_executed_mismatch_per_1000_active_decisions_{horizon_label}": 1000.0 * mismatch / scale,
            f"group_repairs_per_1000_active_decisions_{horizon_label}": 1000.0 * repairs / scale,
        }

    def integrate_to(self, new_time: float) -> None:
        if new_time < self.time_u_b - 1e-12:
            raise RuntimeError("production clock moved backwards")
        if self.time_u_b < self.h1 < new_time - 1e-12:
            self._integrate_segment(self.h1)
            self.h1_snapshot = self.snapshot("H1")
            self.h1_wip_integral = self.wip_integral
            self.h1_machine_starvation_integral = sum(self.machine_starvation_integral.values())
        self._integrate_segment(new_time)
        if self.h1_snapshot is None and self.time_u_b >= self.h1 - 1e-12:
            self.h1_snapshot = self.snapshot("H1")
            self.h1_wip_integral = self.wip_integral
            self.h1_machine_starvation_integral = sum(self.machine_starvation_integral.values())

    def complete_operations(self) -> int:
        count = 0
        while self.operation_heap and self.operation_heap[0][0] <= self.time_u_b + 1e-9:
            completion, job_id, index = heapq.heappop(self.operation_heap)
            key = (job_id, index)
            if key in self.operation_completed:
                continue
            self.operation_completed[key] = completion
            operation = self.operation_by_job_index[key]
            machine = operation["machine_id"]
            self.machine_cursor[machine] += 1
            self.log_event(
                "operation_complete",
                job_id=job_id,
                operation_index=index,
                machine_id=machine,
                completion_time_u_b=f"{completion:.6f}",
            )
            self.release_request(self.request_by_job_index[(job_id, index + 1)], completion, "actual_predecessor_operation_complete")
            count += 1
        return count

    def start_operations(self) -> int:
        count = 0
        changed = True
        while changed:
            changed = False
            for machine, order in self.machine_order.items():
                cursor = self.machine_cursor[machine]
                if cursor >= len(order) or self.machine_busy_until[machine] > self.time_u_b + 1e-9:
                    continue
                key = order[cursor]
                if key in self.operation_started or key not in self.material_arrival:
                    continue
                operation = self.operation_by_job_index[key]
                start = max(self.time_u_b, self.material_arrival[key], self.machine_busy_until[machine])
                processing = float(operation["processing_time_u_b"])
                completion = start + processing
                self.operation_started[key] = start
                self.machine_busy_until[machine] = completion
                self.machine_processing[machine] += processing
                heapq.heappush(self.operation_heap, (completion, key[0], key[1]))
                self.log_event(
                    "operation_start",
                    job_id=key[0],
                    operation_index=key[1],
                    machine_id=machine,
                    planned_start_u_b=operation["planned_start_u_b"],
                    actual_start_u_b=f"{start:.6f}",
                    completion_time_u_b=f"{completion:.6f}",
                )
                count += 1
                changed = True
        return count

    def assign_requests(self) -> int:
        assigned = 0
        self.request_queue.sort(key=lambda item: (
            float(item["request"]["planned_release_u_b"]),
            natural_job_key(item["request"]["job_id"]),
            int(item["request"]["request_index_1based"]),
            item["request"]["transport_request_id"],
        ))
        while self.request_queue:
            idle = [index for index, task in enumerate(self.agv_task) if task is None]
            if not idle:
                break
            item = self.request_queue.pop(0)
            request = item["request"]
            origin = self.station[request["origin_node"]]
            choices = []
            for index in idle:
                distance_key = (self.positions[index], origin)
                if distance_key not in self.distance_cache:
                    self.distance_cache[distance_key] = shortest_distance(
                        self.static_obstacles, self.map_size, self.positions[index], origin
                    )
                choices.append((self.distance_cache[distance_key], index))
            distance, agent = min(choices, key=lambda value: (value[0], value[1]))
            if not math.isfinite(distance):
                raise RuntimeError(f"idle AGV cannot reach request origin: {request['transport_request_id']}")
            task = {
                "request": request,
                "leg": "empty",
                "target_node": request["origin_node"],
                "dispatch_time_u_b": self.time_u_b,
                "empty_distance_cells": distance,
            }
            self.agv_task[agent] = task
            self.log_event(
                "empty_reposition_start",
                agv_id=f"A{agent}",
                transport_request_id=request["transport_request_id"],
                job_id=request["job_id"],
                operation_index=int(request["request_index_1based"]),
                origin_node=request["origin_node"],
                destination_node=request["destination_node"],
            )
            self.advance_arrivals(agent)
            assigned += 1
        return assigned

    def advance_arrivals(self, agent: int) -> int:
        completed = 0
        while self.agv_task[agent] is not None:
            task = self.agv_task[agent]
            assert task is not None
            target = self.station[task["target_node"]]
            if self.positions[agent] != target:
                break
            request = task["request"]
            if task["leg"] == "empty":
                self.log_event(
                    "empty_reposition_end",
                    agv_id=f"A{agent}",
                    transport_request_id=request["transport_request_id"],
                    node=request["origin_node"],
                )
                task["leg"] = "loaded"
                task["target_node"] = request["destination_node"]
                task["loaded_start_u_b"] = self.time_u_b
                self.log_event(
                    "loaded_transport_start",
                    agv_id=f"A{agent}",
                    transport_request_id=request["transport_request_id"],
                    origin_node=request["origin_node"],
                    destination_node=request["destination_node"],
                )
                if self.positions[agent] != self.station[task["target_node"]]:
                    break
            if task["leg"] == "loaded" and self.positions[agent] == self.station[task["target_node"]]:
                request_id = request["transport_request_id"]
                self.request_delivery[request_id] = self.time_u_b
                self.agv_transport_count[agent] += 1
                self.log_event(
                    "loaded_transport_end",
                    agv_id=f"A{agent}",
                    transport_request_id=request_id,
                    job_id=request["job_id"],
                    operation_index=int(request["request_index_1based"]),
                    destination_node=request["destination_node"],
                )
                request_index = int(request["request_index_1based"])
                job_id = request["job_id"]
                if (job_id, request_index) in self.operation_by_job_index:
                    self.material_arrival[(job_id, request_index)] = self.time_u_b
                else:
                    self.job_completion[job_id] = self.time_u_b
                    self.log_event("job_complete", agv_id=f"A{agent}", job_id=job_id, node="U")
                self.agv_task[agent] = None
                completed += 1
        return completed

    def process_instantaneous(self) -> int:
        total = 0
        changed = True
        while changed:
            changed = False
            value = self.complete_operations()
            total += value
            changed |= value > 0
            value = self.start_operations()
            total += value
            changed |= value > 0
            value = self.assign_requests()
            total += value
            changed |= value > 0
            for agent in range(4):
                value = self.advance_arrivals(agent)
                total += value
                changed |= value > 0
        return total

    def resolve_transition(self, selected: list[int], raw: list[int]) -> tuple[list[tuple[int, int]], list[int], int, int, int]:
        active = [task is not None for task in self.agv_task]
        proposals = list(self.positions)
        invalid = [False] * 4
        for agent, action in enumerate(selected):
            if not active[agent]:
                continue
            target, rejected, _ = self.adapter.env._apply_action(self.positions[agent], int(action))
            proposals[agent] = target
            invalid[agent] = bool(rejected)
        vertex_agents: set[int] = set()
        swap_agents: set[int] = set()
        for left in range(4):
            for right in range(left + 1, 4):
                if not active[left] and not active[right]:
                    continue
                if proposals[left] == proposals[right] and (
                    proposals[left] != self.positions[left] or proposals[right] != self.positions[right]
                ):
                    vertex_agents.update((left, right))
                if (
                    proposals[left] == self.positions[right]
                    and proposals[right] == self.positions[left]
                    and self.positions[left] != self.positions[right]
                ):
                    swap_agents.update((left, right))
        rejected_agents = {index for index, value in enumerate(invalid) if value} | vertex_agents | swap_agents
        executed = list(selected)
        next_positions = list(proposals)
        for agent in rejected_agents:
            executed[agent] = 0
            next_positions[agent] = self.positions[agent]
        for agent in range(4):
            if not active[agent]:
                executed[agent] = 0
                next_positions[agent] = self.positions[agent]
        vertex = 1 if vertex_agents else 0
        swap = 1 if swap_agents else 0
        rejection = len(rejected_agents)
        return next_positions, executed, vertex, swap, rejection

    def policy_step(self) -> int:
        goals = [
            self.station[task["target_node"]] if task is not None else self.positions[index]
            for index, task in enumerate(self.agv_task)
        ]
        done = [task is None for task in self.agv_task]
        self.adapter.env.agent_goals = list(goals)
        self.adapter.update(self.positions, done)
        selected, diagnostics = self.adapter.decide(capture_trace=False)
        raw = list(diagnostics["raw_actor_actions"])
        next_positions, executed, vertex, swap, rejected = self.resolve_transition(selected, raw)
        self.attempt_vertex += int(diagnostics.get("vertex_conflicts", vertex))
        self.attempt_swap += int(diagnostics.get("swap_conflicts", swap))
        self.transition_rejection += rejected
        self.selected_executed_mismatch += sum(int(left != right) for left, right in zip(selected, executed))
        self.action_flip_count += int(diagnostics.get("action_flips", 0))
        plugin = diagnostics.get("plugin", {})
        self.triggered_group_count += len(plugin.get("triggered_groups", []))
        self.group_repair_count += len(plugin.get("group_repairs", []))
        latency = diagnostics.get("latency_ms", {})
        self.decision_latencies.append(float(latency.get("total", 0.0)))
        self.actor_latencies.append(float(latency.get("actor", 0.0)))
        active = [int(task is not None) for task in self.agv_task]
        self.active_agent_decision_count += sum(active)
        self.steps.append({
            "unit_id": self.unit["unit_id"],
            "policy_step": self.policy_steps,
            "time_u_b": f"{self.time_u_b:.6f}",
            "instance_id": self.instance_id,
            "scenario_id": self.map_id,
            "backbone": self.backbone,
            "method_id": self.method,
            "training_seed": self.seed,
            "positions_before_json": json.dumps(self.positions, separators=(",", ":")),
            "goals_json": json.dumps(goals, separators=(",", ":")),
            "active_agents_json": json.dumps(active, separators=(",", ":")),
            "raw_actor_actions_json": json.dumps(raw, separators=(",", ":")),
            "selected_actions_json": json.dumps(selected, separators=(",", ":")),
            "executed_actions_json": json.dumps(executed, separators=(",", ":")),
            "positions_after_json": json.dumps(next_positions, separators=(",", ":")),
            "attempt_vertex_conflict": vertex,
            "attempt_swap_conflict": swap,
            "transition_rejection_count": rejected,
            "action_flip_count": int(diagnostics.get("action_flips", 0)),
            "triggered_group_count": len(plugin.get("triggered_groups", [])),
            "group_repair_count": len(plugin.get("group_repairs", [])),
            "decision_latency_ms": f"{float(latency.get('total', 0.0)):.9f}",
            "actor_latency_ms": f"{float(latency.get('actor', 0.0)):.9f}",
            "config_sha256": diagnostics.get("config_sha256", ""),
            "version_control": VERSION,
        })
        moved = sum(int(left != right) for left, right in zip(self.positions, next_positions))
        for index in range(4):
            if self.agv_task[index] is not None and next_positions[index] == self.positions[index]:
                self.agv_wait_steps[index] += 1
        self.positions = next_positions
        self.policy_steps += 1
        joint_has_move = any(action != 0 for index, action in enumerate(executed) if self.agv_task[index] is not None)
        dt = self.move_step_u_b if joint_has_move else self.stay_step_u_b
        self.integrate_to(min(self.horizon, self.time_u_b + dt))
        return moved

    def joint_cycle_signature(self) -> str:
        latest = self.steps[-1]
        task_signature = [
            None if task is None else (
                task["request"]["transport_request_id"], task["leg"], task["target_node"]
            )
            for task in self.agv_task
        ]
        payload = {
            "positions": self.positions,
            "goals": json.loads(latest["goals_json"]),
            "selected": json.loads(latest["selected_actions_json"]),
            "executed": json.loads(latest["executed_actions_json"]),
            "tasks": task_signature,
            "queue": [item["request"]["transport_request_id"] for item in self.request_queue],
            "deliveries": len(self.request_delivery),
            "operations": len(self.operation_completed),
            "jobs": len(self.job_completion),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def cycle_confirmed(self) -> bool:
        values = self.deadlock_cycle_signatures[-16:]
        if len(values) < 16:
            return False
        for period in range(1, 9):
            if all(values[index] == values[index % period] for index in range(len(values))):
                return True
        return False

    def defer_or_absorb_deadlock(self) -> bool:
        self.deadlock_check_count += 1
        pending = int(bool(self.operation_heap))
        if self.pending_operation_at_first_deadlock_check is None:
            self.pending_operation_at_first_deadlock_check = pending
            self.time_to_next_production_event = (
                max(0.0, self.operation_heap[0][0] - self.time_u_b) if self.operation_heap else None
            )
        if self.operation_heap:
            next_event = float(self.operation_heap[0][0])
            if next_event <= self.h2 + 1e-9:
                self.deadlock_deferred_for_future_event_count += 1
                self.log_event(
                    "DEADLOCK_DEFERRED_PENDING_PRODUCTION_EVENT",
                    next_operation_completion_u_b=f"{next_event:.6f}",
                    deferred_wait_u_b=f"{max(0.0, next_event - self.time_u_b):.6f}",
                    details="event_consistent_fast_forward_with_complete_wait_accounting",
                )
                self.integrate_to(next_event)
                self.process_instantaneous()
                self.no_progress_steps = 0
                self.deadlock_cycle_signatures.clear()
                return False
            self.log_event(
                "DEADLOCK_CHECK_FUTURE_EVENT_AFTER_H2",
                next_operation_completion_u_b=f"{next_event:.6f}",
                details="fixed_horizon_incomplete_not_deadlock",
            )
            self.integrate_to(self.h2)
            self.termination = "timeout"
            return True
        if self.cycle_confirmed():
            self.absorbing_deadlock = 1
            self.absorbing_deadlock_time_u_b = self.time_u_b
            self.termination = "ABSORBING_NAVIGATION_DEADLOCK"
            self.log_event(
                "ABSORBING_NAVIGATION_DEADLOCK",
                details="confirmed_joint_state_action_cycle_and_no_future_production_event_before_H2",
            )
            self.integrate_to(self.h2)
            return True
        self.log_event(
            "DEADLOCK_CHECK_CYCLE_NOT_CONFIRMED",
            details="continue_16_step_cycle_confirmation_without_threshold_inflation",
        )
        self.no_progress_steps = 15
        return False

    def run(self) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        while self.time_u_b < self.horizon - 1e-9 and len(self.job_completion) < len(self.jobs):
            before_signature = (
                len(self.request_delivery), len(self.operation_completed), len(self.job_completion)
            )
            instantaneous = self.process_instantaneous()
            if len(self.job_completion) == len(self.jobs):
                self.termination = "success"
                break
            if any(task is not None for task in self.agv_task):
                moved = self.policy_step()
                self.process_instantaneous()
                after_signature = (
                    len(self.request_delivery), len(self.operation_completed), len(self.job_completion)
                )
                if moved == 0 and after_signature == before_signature and instantaneous == 0:
                    self.no_progress_steps += 1
                    self.deadlock_cycle_signatures.append(self.joint_cycle_signature())
                else:
                    self.no_progress_steps = 0
                    self.deadlock_cycle_signatures.clear()
                if self.no_progress_steps >= 16:
                    if self.defer_or_absorb_deadlock():
                        break
                continue
            if self.operation_heap:
                self.integrate_to(min(self.horizon, self.operation_heap[0][0]))
                continue
            self.absorbing_deadlock = 1
            self.absorbing_deadlock_time_u_b = self.time_u_b
            self.termination = "ABSORBING_NAVIGATION_DEADLOCK"
            self.log_event(
                "ABSORBING_NAVIGATION_DEADLOCK",
                details="no_active_transport_no_pending_operation_no_state_changing_future_event",
            )
            self.integrate_to(self.h2)
            break

        self.process_instantaneous()
        completed = len(self.job_completion) == len(self.jobs)
        if completed:
            self.termination = "success"
            completion_time = max(self.job_completion.values())
            self.integrate_to(self.h2)
        else:
            completion_time = None
        if not completed and self.time_u_b >= self.horizon - 1e-9 and self.termination == "timeout":
            self.termination = "timeout"
        observed = completion_time
        rmst = observed if observed is not None else self.h2
        duration = max(self.time_u_b, observed or 0.0, 1e-9)
        tardiness = []
        for request in self.requests:
            request_id = request["transport_request_id"]
            if request_id in self.request_delivery:
                tardiness.append(self.request_delivery[request_id] - float(request["planned_arrival_u_b"]))
        start_deviation = [
            self.operation_started[key] - float(row["planned_start_u_b"])
            for key, row in self.operation_by_job_index.items() if key in self.operation_started
        ]
        h1_values = self.snapshot("H1")
        h2_values = self.snapshot("H2")
        h1_starvation = float(self.h1_machine_starvation_integral or 0.0)
        h1_wip = float(self.h1_wip_integral or 0.0)
        result = {
            "schema": "ETCGTRProductionCouplingR8HeldoutEpisodeV1",
            "unit_id": self.unit["unit_id"],
            "stage": self.unit["stage"],
            "pair_key": self.unit["pair_key"],
            "instance_id": self.instance_id,
            "layout_id": self.unit["layout_id"],
            "job_set_id": self.unit["job_set_id"],
            "scenario_id": self.map_id,
            "backbone": self.backbone,
            "method_id": self.method,
            "training_seed": self.seed,
            "evaluation_seed": self.evaluation_seed,
            "checkpoint_path": self.unit["checkpoint_path"],
            "checkpoint_sha256": self.unit["checkpoint_sha256"],
            "config_sha256": self.unit["config_sha256"],
            "manifest_sha256": self.unit["manifest_sha256"],
            "execution_mode": "R8_EVENT_CONSISTENT_FROZEN_CHECKPOINT_DISCRETE_CLOSED_LOOP_PHYSICALLY_ANCHORED_BY_R7_EXACT_EDGE_TIMING",
            "physical_contact_measurement_scope": "NOT_MEASURED_IN_METHOD_STAGE; SEE_R7_126_EDGE_GATE",
            "production_completion_by_H2": int(completed),
            "H1_u_b": self.h1,
            "H2_u_b": self.h2,
            "observed_makespan_u_b": observed if observed is not None else "RIGHT_CENSORED",
            "completion_time_u_b": observed if observed is not None else "RIGHT_CENSORED",
            "rmst_time_H2_u_b": rmst,
            "termination_reason": self.termination,
            "absorbing_deadlock": self.absorbing_deadlock,
            "absorbing_deadlock_time_u_b": self.absorbing_deadlock_time_u_b if self.absorbing_deadlock_time_u_b is not None else "NOT_OBSERVED",
            "timeout": int(not completed and self.termination == "timeout"),
            "job_count": len(self.jobs),
            "job_completion_count": len(self.job_completion),
            "operation_count": len(self.operations),
            "operation_completion_count": len(self.operation_completed),
            "transport_request_count": len(self.requests),
            "transport_request_completion_count": len(self.request_delivery),
            "throughput_jobs_per_u_b": len(self.job_completion) / duration,
            "mean_job_flow_time_u_b": statistics.mean(self.job_completion.values()) if self.job_completion else "NOT_OBSERVED",
            "time_averaged_wip_H1": h1_wip / self.h1,
            "time_averaged_wip_H2": self.wip_integral / self.h2,
            "machine_starvation_time_H1_u_b": h1_starvation,
            "machine_starvation_time_H2_u_b": sum(self.machine_starvation_integral.values()),
            "machine_starvation_fraction_H1": h1_starvation / (len(self.machine_order) * self.h1),
            "machine_starvation_fraction_H2": sum(self.machine_starvation_integral.values()) / (len(self.machine_order) * self.h2),
            "machine_utilization_mean": statistics.mean(
                min(1.0, value / duration) for value in self.machine_processing.values()
            ),
            "operation_start_deviation_mean_u_b": statistics.mean(start_deviation) if start_deviation else "NOT_OBSERVED",
            "material_delivery_tardiness_mean_u_b": statistics.mean(tardiness) if tardiness else "NOT_OBSERVED",
            "transport_completion_ratio": len(self.request_delivery) / len(self.requests),
            "progress_ratio": (
                len(self.request_delivery) + len(self.operation_completed)
            ) / max(1, len(self.requests) + len(self.operations)),
            "policy_steps": self.policy_steps,
            "actor_call_count": self.policy_steps,
            "active_agent_decision_count": self.active_agent_decision_count,
            "attempted_vertex_conflicts": self.attempt_vertex,
            "attempted_swap_conflicts": self.attempt_swap,
            "transition_rejection_count": self.transition_rejection,
            "discrete_realized_collision_count": self.discrete_realized_collision,
            "realized_contact_events": "NOT_MEASURED_METHOD_STAGE",
            "minimum_signed_clearance_m": "NOT_MEASURED_METHOD_STAGE",
            "negative_clearance_duration_s": "NOT_MEASURED_METHOD_STAGE",
            "selected_executed_action_mismatch_count": self.selected_executed_mismatch,
            "action_flip_count": self.action_flip_count,
            "mechanism_triggered_group_count": self.triggered_group_count,
            "group_repair_count": self.group_repair_count,
            "vertex_conflicts_per_1000_active_decisions": 1000.0 * self.attempt_vertex / max(1, self.active_agent_decision_count),
            "swap_conflicts_per_1000_active_decisions": 1000.0 * self.attempt_swap / max(1, self.active_agent_decision_count),
            "transition_rejections_per_1000_active_decisions": 1000.0 * self.transition_rejection / max(1, self.active_agent_decision_count),
            "selected_executed_mismatch_per_1000_active_decisions": 1000.0 * self.selected_executed_mismatch / max(1, self.active_agent_decision_count),
            "group_repairs_per_1000_active_decisions": 1000.0 * self.group_repair_count / max(1, self.active_agent_decision_count),
            "deadlock_check_count": self.deadlock_check_count,
            "deadlock_deferred_for_future_event_count": self.deadlock_deferred_for_future_event_count,
            "pending_operation_at_first_deadlock_check": self.pending_operation_at_first_deadlock_check if self.pending_operation_at_first_deadlock_check is not None else "NOT_CHECKED",
            "time_to_next_production_event": self.time_to_next_production_event if self.time_to_next_production_event is not None else "NOT_OBSERVED",
            "agv_transport_fairness_jain": jain([float(value) for value in self.agv_transport_count]),
            "max_agent_wait_steps": max(self.agv_wait_steps),
            "decision_latency_mean_ms": statistics.mean(self.decision_latencies) if self.decision_latencies else 0.0,
            "decision_latency_p95_ms": float(np.percentile(self.decision_latencies, 95)) if self.decision_latencies else 0.0,
            "actor_latency_mean_ms": statistics.mean(self.actor_latencies) if self.actor_latencies else 0.0,
            "kappa_u_b_per_sim_time_s": self.kappa,
            "action_time_sim_s": self.action_time_sim_s,
            "runtime_failure": 0,
            "runtime_error": "",
            "wall_clock_runtime_s": time.monotonic() - self.runtime_start,
            "version_control": VERSION,
            **h1_values,
            **h2_values,
        }
        return result, self.events, self.steps


def failure_record(unit: dict[str, str], exc: BaseException, runtime_s: float) -> dict[str, Any]:
    return {
        "schema": "ETCGTRProductionCouplingR8HeldoutEpisodeV1",
        "unit_id": unit["unit_id"],
        "stage": unit["stage"],
        "pair_key": unit["pair_key"],
        "instance_id": unit["instance_id"],
        "layout_id": unit["layout_id"],
        "job_set_id": unit["job_set_id"],
        "scenario_id": unit["scenario_id"],
        "backbone": unit["backbone"],
        "method_id": unit["method_id"],
        "training_seed": unit["training_seed"],
        "evaluation_seed": unit["evaluation_seed"],
        "checkpoint_path": unit["checkpoint_path"],
        "checkpoint_sha256": unit["checkpoint_sha256"],
        "config_sha256": unit["config_sha256"],
        "manifest_sha256": unit["manifest_sha256"],
        "execution_mode": "R8_EVENT_CONSISTENT_FROZEN_CHECKPOINT_DISCRETE_CLOSED_LOOP_PHYSICALLY_ANCHORED_BY_R7_EXACT_EDGE_TIMING",
        "production_completion_by_H2": "NOT_OBSERVED_RUNTIME_FAILURE",
        "H1_u_b": unit["H1_u_b"],
        "H2_u_b": unit["H2_u_b"],
        "observed_makespan_u_b": "NOT_OBSERVED_RUNTIME_FAILURE",
        "rmst_time_H2_u_b": "NOT_OBSERVED_RUNTIME_FAILURE",
        "termination_reason": "runtime_failure",
        "runtime_failure": 1,
        "runtime_error": repr(exc),
        "wall_clock_runtime_s": runtime_s,
        "version_control": VERSION,
    }


def run_unit(unit: dict[str, str], stage_dir: Path) -> dict[str, Any]:
    output = stage_dir / "raw" / unit["unit_id"]
    summary_path = output / "summary.json"
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("unit_id") == unit["unit_id"] and existing.get("manifest_sha256") == unit["manifest_sha256"]:
            return existing
        raise RuntimeError(f"existing unit output identity mismatch: {output}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        result, events, steps = ProductionEpisode(unit, output).run()
        if not events or not steps:
            raise RuntimeError("production episode did not generate event/step records")
        write_csv(output / "production_events.csv", events)
        write_csv(output / "agv_steps.csv", steps)
    except BaseException as exc:
        result = failure_record(unit, exc, time.monotonic() - started)
    write_json(summary_path, result)
    return result


def aggregate(stage: str, manifest: list[dict[str, str]], results: list[dict[str, Any]]) -> Path:
    if len(results) != len(manifest) or len({row["unit_id"] for row in results}) != len(manifest):
        raise RuntimeError(f"{stage} aggregate is incomplete")
    stage_dir = PRODUCTION / ({"parity": "02_TRACE_PREFIX_PARITY", "smoke": "05_SMOKE", "formal": "06_FORMAL"}[stage])
    result_path = stage_dir / f"R8_{stage.upper()}_RESULTS.csv"
    write_csv(result_path, results)
    write_csv(ROOT / f"R8_{stage.upper()}_RESULTS.csv", results)
    write_json(stage_dir / f"R8_{stage.upper()}_STATUS.json", {
        "status": f"COMPLETE_{len(results)}_OF_{len(manifest)}" if not any(int(row.get("runtime_failure", 0)) for row in results) else "COMPLETE_WITH_RUNTIME_FAILURE_RECORDS",
        "expected": len(manifest),
        "actual": len(results),
        "runtime_failures": sum(int(row.get("runtime_failure", 0)) for row in results),
        "all_pair_keys_complete": int(stage == "parity" or all(
            len([row for row in results if row["pair_key"] == pair]) == 2
            for pair in {row["pair_key"] for row in results}
        )),
        "version_control": VERSION,
    })
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("parity", "smoke", "formal"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--unit-id")
    args = parser.parse_args()
    manifest = read_csv(args.manifest)
    expected = {"parity": 24, "smoke": 12, "formal": 3360}[args.stage]
    if (args.stage == "parity" and not (1 <= len(manifest) <= expected)) or (args.stage != "parity" and len(manifest) != expected):
        raise RuntimeError(f"{args.stage} manifest must contain {expected} rows, found {len(manifest)}")
    if args.unit_id:
        selected = [row for row in manifest if row["unit_id"] == args.unit_id]
        if len(selected) != 1:
            raise RuntimeError(f"unit ID is not unique: {args.unit_id}")
    else:
        selected = manifest
    stage_dir = PRODUCTION / ({"parity": "02_TRACE_PREFIX_PARITY", "smoke": "05_SMOKE", "formal": "06_FORMAL"}[args.stage])
    results = []
    for index, unit in enumerate(selected, start=1):
        result = run_unit(unit, stage_dir)
        results.append(result)
        print(json.dumps({
            "stage": args.stage,
            "completed_in_invocation": index,
            "selected_in_invocation": len(selected),
            "unit_id": unit["unit_id"],
            "runtime_failure": result.get("runtime_failure"),
            "transport_completion_ratio_H1": result.get("transport_completion_ratio_H1"),
        }, ensure_ascii=False), flush=True)
        if args.stage == "smoke" and int(result.get("runtime_failure", 0)) != 0:
            raise RuntimeError(f"smoke unit failed infrastructure/runtime gate: {unit['unit_id']}")
    if not args.unit_id:
        aggregate(args.stage, manifest, results)


if __name__ == "__main__":
    main()
