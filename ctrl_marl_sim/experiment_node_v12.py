from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import rclpy

from . import experiment_node_v10 as base
from .action_executor_v11 import (
    ActionExecutionState,
    ActionExecutorV11,
    ControllerConfigV11,
    clip,
)
from .et_cgtr_core import ETCGTRConfig
from .et_cgtr_policy_v11 import DeterministicETCGTRRosAdapter
from .experiment_node_v10_runtime2 import ETCGTRExperimentRuntime2


VERSION = "NOT_APPLICABLE_NO_GIT"


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


class ETCGTRPaperExperimentV12(ETCGTRExperimentRuntime2):
    def __init__(self, scenario: Dict[str, Any], method: str, backbone: str,
                 repeat_seed: int, weights: Path, config_path: Path,
                 controller_path: Path, output_dir: Path) -> None:
        super().__init__(scenario, method if method != "SCRIPTED" else "M2", backbone,
                         repeat_seed, weights, config_path, output_dir)
        self.method = method
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
        config_payload.pop("config_sha256", None)
        frozen = ETCGTRConfig(**config_payload)
        self.adapter = DeterministicETCGTRRosAdapter(
            self.actor, scenario, method if method != "SCRIPTED" else "M2", frozen, repeat_seed
        )
        payload = json.loads(controller_path.read_text(encoding="utf-8"))
        self.controller_config = ControllerConfigV11(**payload["controller"])
        self.safety_config = payload["safety_filter"]
        self.executors = [ActionExecutorV11(i, self.controller_config) for i in range(self.n_agents)]

    def _inside_mechanism_region(self, x: float, y: float) -> bool:
        region = self.scenario.get("mechanism_region")
        if not region:
            return False
        return (
            float(region["xmin_m"]) <= x <= float(region["xmax_m"])
            and float(region["ymin_m"]) <= y <= float(region["ymax_m"])
        )

    def _safety_filter_v11(
        self,
        index: int,
        linear: float,
        angular: float,
        states: Sequence[Tuple[float, float, float]],
        elapsed: float,
    ) -> Tuple[float, float, str, float]:
        cfg = self.controller_config
        linear = clip(linear, cfg.max_linear_mps)
        angular = clip(angular, cfg.max_angular_radps)
        x, y, yaw = states[index]
        vx, vy, measured_angular = self.model_twists.get(self.robot_names[index], (0.0, 0.0, 0.0))
        measured_linear = clip(vx * math.cos(yaw) + vy * math.sin(yaw), cfg.max_linear_mps)
        measured_angular = clip(measured_angular, cfg.max_angular_radps)
        projected_linear = measured_linear if abs(measured_linear) > abs(linear) else linear
        projected_angular = measured_angular if abs(measured_angular) > abs(angular) else angular
        braking = float(self.safety_config["braking_deceleration_mps2"])
        angular_braking = float(self.safety_config.get("angular_braking_deceleration_radps2", 2.5))
        stopping = abs(projected_linear) * cfg.control_dt_s + projected_linear ** 2 / (2.0 * braking)
        angular_stopping = abs(projected_angular) * cfg.control_dt_s + projected_angular ** 2 / (2.0 * angular_braking)
        horizon = max(
            float(self.safety_config["prediction_horizon_s"]),
            stopping / max(abs(projected_linear), 1e-12),
            angular_stopping / max(abs(projected_angular), 1e-12),
        )
        sample_dt = float(self.safety_config.get("sample_dt_s", 0.025))
        count = max(1, int(math.ceil(horizon / sample_dt)))
        predicted = float("inf")
        for sample in range(count + 1):
            offset = horizon * sample / count
            pyaw = base.wrap_angle(yaw + projected_angular * offset)
            if abs(projected_angular) < 1e-9:
                px = x + projected_linear * math.cos(yaw) * offset
                py = y + projected_linear * math.sin(yaw) * offset
            else:
                radius = projected_linear / projected_angular
                px = x + radius * (math.sin(yaw + projected_angular * offset) - math.sin(yaw))
                py = y - radius * (math.cos(yaw + projected_angular * offset) - math.cos(yaw))
            candidate = list(states)
            candidate[index] = (px, py, pyaw)
            predicted = min(predicted, *self._clearances(index, candidate, self._dynamic_centers(elapsed + offset)))
        margin = float(self.safety_config["margin_m"])
        if predicted < margin:
            return 0.0, 0.0, "swept_clearance_below_margin", predicted
        if predicted < 2.0 * margin:
            scale = max(0.0, min(1.0, (predicted - margin) / max(margin, 1e-9)))
            return linear * scale, angular * scale, "near_obstacle_speed_scaled", predicted
        return linear, angular, "pass", predicted

    def _scripted_actions(self, step: int) -> List[int] | None:
        sequences = self.scenario.get("scripted_actions")
        if sequences is None:
            return None
        if step >= max((len(row) for row in sequences), default=0):
            return []
        return [int(row[step]) if step < len(row) else 0 for row in sequences]

    def run(self) -> Dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._reset()
        while self._sim_time() <= 0.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        start_time = self._sim_time()
        runtime_start = time.monotonic()
        states = [self.model_states[name] for name in self.robot_names]
        starts_xy = [self.cell_to_world(tuple(cell)) for cell in self.scenario["starts"]]
        goals_xy = [self.cell_to_world(tuple(cell)) for cell in self.scenario["goals"]]
        self.adapter.reset([self.world_to_cell(x, y) for x, y, _ in states])
        done = [False] * self.n_agents
        completion_times: List[float | None] = [None] * self.n_agents
        previous_xy = [(s[0], s[1]) for s in states]
        path_lengths = [0.0] * self.n_agents
        control_times: List[float] = []
        command_linear: List[float] = []
        command_angular: List[float] = []
        action_rows: List[Dict[str, Any]] = []
        action_logged_step = -1
        decision_latencies: List[float] = []
        component_latencies: List[Dict[str, float]] = []
        region_enabled = bool(self.scenario.get("mechanism_region"))
        region_expected = set(int(value) for value in self.scenario.get(
            "mechanism_expected_agents", list(range(self.n_agents))
        ))
        region_seen: set[int] = set()
        region_inside_previous: set[int] = set()
        region_first_enter_s: float | None = None
        region_clearance_complete_s: float | None = None
        region_events: List[Dict[str, Any]] = []
        raw_actions = [0] * self.n_agents
        actions = [0] * self.n_agents
        decision_count = 0
        vertex_conflicts = swap_conflicts = action_flips = 0
        safety_count = override_count = saturation_count = mismatch_count = 0
        safety_duration = 0.0
        safety_active = [False] * self.n_agents
        contact_durations = {"static_environment": 0.0, "inter_robot": 0.0, "dynamic_obstacle": 0.0}
        min_wall = min_robot = min_dynamic = float("inf")
        negative_duration = current_negative = maximum_negative = 0.0
        penetration_segments = 0
        previous_any_negative = False
        best_total_distance = sum(math.hypot(states[i][0] - goals_xy[i][0], states[i][1] - goals_xy[i][1]) for i in range(self.n_agents))
        no_progress_steps = 0
        termination = "timeout"
        engineering_failure = ""
        next_control = start_time
        last_dynamic_update = -1.0

        trace_handle = (self.output_dir / "decision_trace.jsonl").open("w", encoding="utf-8")
        step_handle = (self.output_dir / "step_log.csv").open("w", newline="", encoding="utf-8-sig")
        safety_handle = (self.output_dir / "safety_interventions.csv").open("w", newline="", encoding="utf-8-sig")
        step_fields = [
            "timestamp", "run_id", "method_id", "backbone", "agent_id", "policy_step",
            "action_state", "pose_x", "pose_y", "yaw", "goal_x", "goal_y", "distance_to_goal",
            "raw_actor_action", "final_action", "local_subgoal_x", "local_subgoal_y",
            "raw_linear", "raw_angular", "limited_linear", "limited_angular",
            "final_linear", "final_angular", "safety_override", "safety_reason",
            "wall_clearance", "inter_robot_clearance", "dynamic_clearance", "contact_state",
            "mechanism_region_inside", "mechanism_region_occupancy",
        ]
        step_writer = csv.DictWriter(step_handle, fieldnames=step_fields)
        step_writer.writeheader()
        safety_fields = [
            "timestamp", "agent_id", "method_id", "pre_linear", "pre_angular",
            "post_linear", "post_angular", "unsafe_reason", "predicted_clearance",
            "intervention_duration_s", "cmd_vel_mux_source", "goal_takeover_bypassed_filter",
        ]
        safety_writer = csv.DictWriter(safety_handle, fieldnames=safety_fields)
        safety_writer.writeheader()

        def log_terminal_actions(current_states: Sequence[Tuple[float, float, float]]) -> None:
            nonlocal action_logged_step
            if decision_count <= 0 or action_logged_step == decision_count - 1:
                return
            for executor, pose in zip(self.executors, current_states):
                action_rows.append(executor.record(pose).to_dict())
            action_logged_step = decision_count - 1

        try:
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.002)
                now = self._sim_time()
                if now + 1e-9 < next_control:
                    continue
                if control_times:
                    interval = now - control_times[-1]
                    if interval > 0.20 + 1e-9:
                        engineering_failure = f"controller_clock_gap_{interval:.6f}s"
                        termination = "controller_clock_violation"
                        break
                control_times.append(now)
                next_control = now + self.controller_config.control_dt_s
                elapsed = now - start_time
                if elapsed - last_dynamic_update >= 0.20:
                    for i, trajectory in enumerate(self.scenario["dynamic_trajectories"]):
                        x, y = base.interpolate_trajectory(trajectory, elapsed)
                        self._set_entity(self.dynamic_names[i], x, y, 0.45, 0.0, wait=False)
                    last_dynamic_update = elapsed
                states = [self.model_states[name] for name in self.robot_names]
                dynamics = self._dynamic_centers(elapsed)
                region_inside = {
                    index for index, state in enumerate(states)
                    if region_enabled and self._inside_mechanism_region(state[0], state[1])
                }
                for index in sorted(region_inside - region_inside_previous):
                    region_events.append({"timestamp_s": elapsed, "agent_id": index, "event": "ENTER"})
                for index in sorted(region_inside_previous - region_inside):
                    region_events.append({"timestamp_s": elapsed, "agent_id": index, "event": "EXIT"})
                if region_inside and region_first_enter_s is None:
                    region_first_enter_s = elapsed
                region_seen.update(region_inside)
                if (
                    region_first_enter_s is not None
                    and region_clearance_complete_s is None
                    and region_expected.issubset(region_seen)
                    and not region_inside
                ):
                    region_clearance_complete_s = elapsed
                    region_events.append({"timestamp_s": elapsed, "agent_id": -1, "event": "REGION_CLEARED"})
                region_inside_previous = region_inside
                clearances = []
                for i, state in enumerate(states):
                    path_lengths[i] += math.hypot(state[0] - previous_xy[i][0], state[1] - previous_xy[i][1])
                    previous_xy[i] = (state[0], state[1])
                    wall, robot, dynamic = self._clearances(i, states, dynamics)
                    clearances.append((wall, robot, dynamic))
                    min_wall, min_robot, min_dynamic = min(min_wall, wall), min(min_robot, robot), min(min_dynamic, dynamic)
                    distance = math.hypot(state[0] - goals_xy[i][0], state[1] - goals_xy[i][1])
                    # ``SCRIPTED`` retains its frozen v12 contract by default.  The
                    # V2 neutral-reference gate is the sole opt-in exception: it
                    # uses precomputed shortest-route commands, a single spawned
                    # robot, and the identical physical execution stack, so its
                    # reaching the original goal must be recorded as completion.
                    if (self.method != "SCRIPTED" or bool(self.scenario.get("neutral_reference", False))) and not done[i] and distance <= float(self.scenario.get("goal_tolerance_m", 0.15)):
                        done[i] = True
                        completion_times[i] = elapsed
                any_negative = any(min(row) < -1e-9 for row in clearances)
                if any_negative:
                    negative_duration += self.controller_config.control_dt_s
                    current_negative += self.controller_config.control_dt_s
                    if not previous_any_negative:
                        penetration_segments += 1
                else:
                    maximum_negative = max(maximum_negative, current_negative)
                    current_negative = 0.0
                previous_any_negative = any_negative
                for _, kind in self.contact_last_seen.values():
                    if kind in contact_durations:
                        contact_durations[kind] += self.controller_config.control_dt_s
                self.contact_last_seen = {p: r for p, r in self.contact_last_seen.items() if now - r[0] <= 0.10}

                if all(done):
                    log_terminal_actions(states)
                    termination = "success"
                    break
                if elapsed >= float(self.scenario["timeout_sim_s"]):
                    termination = "timeout"
                    break

                barrier = all(done[i] or self.executors[i].terminal for i in range(self.n_agents))
                if barrier:
                    log_terminal_actions(states)
                    if decision_count >= int(self.scenario["max_policy_steps"]):
                        termination = "policy_step_limit"
                        break
                    scripted = self._scripted_actions(decision_count)
                    if scripted == []:
                        termination = "script_complete"
                        break
                    cells = [self.world_to_cell(s[0], s[1]) for s in states]
                    total_distance = sum(math.hypot(states[i][0] - goals_xy[i][0], states[i][1] - goals_xy[i][1]) for i in range(self.n_agents) if not done[i])
                    if total_distance < best_total_distance - 0.05:
                        best_total_distance, no_progress_steps = total_distance, 0
                    else:
                        no_progress_steps += 1
                    if no_progress_steps >= 16 and scripted is None:
                        termination = "deadlock"
                        break
                    if scripted is None:
                        self.adapter.update(cells, done)
                        actions, diagnostics = self.adapter.decide(capture_trace=True)
                        raw_actions = list(diagnostics["raw_actor_actions"])
                        timing = diagnostics["latency_ms"]
                        decision_latencies.append(float(timing["total"]))
                        component_latencies.append(timing)
                        vertex_conflicts += int(diagnostics["vertex_conflicts"])
                        swap_conflicts += int(diagnostics["swap_conflicts"])
                        action_flips += int(diagnostics["action_flips"])
                        trace_handle.write(json.dumps({"policy_step": decision_count, **diagnostics}, ensure_ascii=False) + "\n")
                    else:
                        actions = scripted
                        raw_actions = list(scripted)
                        trace_handle.write(json.dumps({
                            "policy_step": decision_count, "evaluation_mode": "scripted_contract",
                            "raw_actor_actions": raw_actions, "final_actions": actions,
                        }) + "\n")
                    release_times = self.scenario.get("agent_release_times_s", [0.0] * self.n_agents)
                    actions = [
                        0 if elapsed + 1e-9 < float(release_times[i]) else int(action)
                        for i, action in enumerate(actions)
                    ]
                    for i, action in enumerate(actions):
                        if done[i]:
                            self.executors[i].reset()
                            continue
                        row, col = cells[i]
                        dr, dc = base.ACTION_VALUES[int(action)]
                        target_cell = (max(0, min(self.map_size - 1, row + dr)), max(0, min(self.map_size - 1, col + dc)))
                        self.executors[i].begin(action, decision_count, states[i], self.cell_to_world(target_cell), now)
                    decision_count += 1

                for i, state in enumerate(states):
                    executor = self.executors[i]
                    raw_linear, raw_angular = executor.raw_command(state, now)
                    limited_linear, limited_angular = executor.limit_command(raw_linear, raw_angular)
                    if abs(raw_linear) > self.controller_config.max_linear_mps or abs(raw_angular) > self.controller_config.max_angular_radps:
                        saturation_count += 1
                    mux = self.command_mux.select({"goal_takeover": None, "local_subgoal": (limited_linear, limited_angular)})
                    final_linear, final_angular, safety_reason, predicted = self._safety_filter_v11(
                        i, mux.linear_mps, mux.angular_radps, states, elapsed
                    )
                    final_linear = clip(final_linear, self.controller_config.max_linear_mps)
                    final_angular = clip(final_angular, self.controller_config.max_angular_radps)
                    override = safety_reason != "pass"
                    if override and not safety_active[i]:
                        safety_count += 1
                    safety_active[i] = override
                    if override:
                        override_count += 1
                        safety_duration += self.controller_config.control_dt_s
                        if executor.action_id != 0 and abs(final_linear) < 1e-9:
                            mismatch_count += 1
                        safety_writer.writerow({
                            "timestamp": elapsed, "agent_id": i, "method_id": self.method,
                            "pre_linear": limited_linear, "pre_angular": limited_angular,
                            "post_linear": final_linear, "post_angular": final_angular,
                            "unsafe_reason": safety_reason, "predicted_clearance": predicted,
                            "intervention_duration_s": self.controller_config.control_dt_s,
                            "cmd_vel_mux_source": mux.source, "goal_takeover_bypassed_filter": 0,
                        })
                    executor.last_values = (
                        raw_linear, raw_angular, limited_linear, limited_angular,
                        final_linear, final_angular,
                    )
                    executor.observe_final_command(final_linear, final_angular, safety_reason, now)
                    command_linear.append(final_linear)
                    command_angular.append(final_angular)
                    self._publish(i, final_linear, final_angular)
                    goal_distance = math.hypot(state[0] - goals_xy[i][0], state[1] - goals_xy[i][1])
                    step_writer.writerow({
                        "timestamp": elapsed, "run_id": self.output_dir.name,
                        "method_id": self.method, "backbone": self.backbone, "agent_id": i,
                        "policy_step": max(0, decision_count - 1), "action_state": executor.state.value,
                        "pose_x": state[0], "pose_y": state[1], "yaw": state[2],
                        "goal_x": goals_xy[i][0], "goal_y": goals_xy[i][1], "distance_to_goal": goal_distance,
                        "raw_actor_action": raw_actions[i], "final_action": actions[i],
                        "local_subgoal_x": executor.subgoal[0], "local_subgoal_y": executor.subgoal[1],
                        "raw_linear": raw_linear, "raw_angular": raw_angular,
                        "limited_linear": limited_linear, "limited_angular": limited_angular,
                        "final_linear": final_linear, "final_angular": final_angular,
                        "safety_override": int(override), "safety_reason": safety_reason,
                        "wall_clearance": clearances[i][0], "inter_robot_clearance": clearances[i][1],
                        "dynamic_clearance": clearances[i][2], "contact_state": int(bool(self.contact_last_seen)),
                        "mechanism_region_inside": int(i in region_inside),
                        "mechanism_region_occupancy": len(region_inside),
                    })
            maximum_negative = max(maximum_negative, current_negative)
            log_terminal_actions(states)
        finally:
            self._stop_all()
            try:
                self._empty_call(self.pause)
            except Exception:
                pass
            trace_handle.close()
            step_handle.close()
            safety_handle.close()

        action_path = self.output_dir / "action_execution.csv"
        action_fields = list(action_rows[0]) if action_rows else [
            "agent_id", "policy_step", "action_id", "state", "started_sim_s", "completed_sim_s",
            "subgoal_x", "subgoal_y", "target_heading_rad", "position_error_m", "heading_error_rad",
            "action_complete", "action_failed", "failure_reason", "timeout_s", "safety_blocked_duration_s",
            "raw_linear_mps", "raw_angular_radps", "limited_linear_mps", "limited_angular_radps",
            "final_linear_mps", "final_angular_radps",
        ]
        with action_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=action_fields)
            writer.writeheader()
            writer.writerows(action_rows)
        with (self.output_dir / "contact_events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["timestamp_s", "canonical_pair", "contact_type"])
            writer.writeheader()
            writer.writerows(self.contact_counter.events)
        with (self.output_dir / "mechanism_region_events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["timestamp_s", "agent_id", "event"])
            writer.writeheader()
            writer.writerows(region_events)

        final_states = [self.model_states[name] for name in self.robot_names]
        final_distances = [math.hypot(final_states[i][0] - goals_xy[i][0], final_states[i][1] - goals_xy[i][1]) for i in range(self.n_agents)]
        initial_distances = [math.hypot(starts_xy[i][0] - goals_xy[i][0], starts_xy[i][1] - goals_xy[i][1]) for i in range(self.n_agents)]
        progress = [1.0 - final_distances[i] / max(1e-9, initial_distances[i]) for i in range(self.n_agents)]
        elapsed = min(float(self.scenario["timeout_sim_s"]), max(0.0, self._sim_time() - start_time))
        task_completion = bool(all(distance <= float(self.scenario.get("goal_tolerance_m", 0.15)) for distance in final_distances))
        cfc = bool(task_completion and self.contact_counter.total == 0 and negative_duration <= 0.0 and min(min_wall, min_robot, min_dynamic) >= 0.0)
        if region_first_enter_s is None:
            mechanism_clearance_time_s = elapsed
            mechanism_clearance_censored = 1
        elif region_clearance_complete_s is None:
            mechanism_clearance_time_s = max(0.0, elapsed - region_first_enter_s)
            mechanism_clearance_censored = 1
        else:
            mechanism_clearance_time_s = max(0.0, region_clearance_complete_s - region_first_enter_s)
            mechanism_clearance_censored = 0
        intervals = np.diff(np.asarray(control_times, dtype=float)).tolist() if len(control_times) > 1 else []
        controller_frequency = 1.0 / float(np.mean(intervals)) if intervals and float(np.mean(intervals)) > 0 else 0.0
        action_complete_count = sum(int(row["action_complete"]) for row in action_rows)
        result: Dict[str, Any] = {
            "schema": "ETCGTRRosPaperRunRecordV12", "version_control": VERSION,
            "run_id": self.output_dir.name, "method_id": self.method, "backbone": self.backbone,
            "scenario_id": self.scenario["scenario_id"], "scenario_sha256": self.scenario["scenario_sha256"],
            "repeat_seed": self.repeat_seed, "checkpoint_sha256": self.actor.metadata["source_checkpoint_sha256"],
            "n_agents": self.n_agents, "topology": self.scenario["topology"],
            "dynamic_behavior": self.scenario["dynamic_behavior"],
            "task_completion": int(task_completion), "collision_free_completion": int(cfc),
            "reached_agent_count": int(sum(distance <= 0.15 for distance in final_distances)),
            "deadlock": int(termination == "deadlock"),
            "timeout": int(termination in {"timeout", "policy_step_limit"}),
            "termination_reason": termination, "progress_ratio": float(np.mean(progress)),
            "final_goal_distance_mean": float(np.mean(final_distances)),
            "final_goal_distance_max": float(np.max(final_distances)),
            "completion_time_s": elapsed, "rmst_time_s": elapsed if task_completion else float(self.scenario["timeout_sim_s"]),
            "mechanism_region_type": self.scenario.get("mechanism_region", {}).get("type", "NONE"),
            "mechanism_region_entered": int(region_first_enter_s is not None),
            "mechanism_region_clearance_observed": int(region_clearance_complete_s is not None),
            "mechanism_region_first_enter_s": region_first_enter_s if region_first_enter_s is not None else elapsed,
            "mechanism_region_clearance_complete_s": region_clearance_complete_s if region_clearance_complete_s is not None else elapsed,
            "mechanism_clearance_time_s": mechanism_clearance_time_s,
            "mechanism_clearance_censored": mechanism_clearance_censored,
            "mechanism_region_expected_agents": sorted(region_expected),
            "mechanism_region_seen_agents": sorted(region_seen),
            "policy_steps": decision_count, "actor_call_count": 0 if self.method == "SCRIPTED" else decision_count,
            "wall_contact_events": self.contact_counter.by_type["static_environment"],
            "inter_robot_contact_events": self.contact_counter.by_type["inter_robot"],
            "dynamic_obstacle_contact_events": self.contact_counter.by_type["dynamic_obstacle"],
            "realized_contact_events": self.contact_counter.total,
            "minimum_wall_clearance_m": min_wall if math.isfinite(min_wall) else None,
            "minimum_inter_robot_clearance_m": min_robot if math.isfinite(min_robot) else None,
            "minimum_dynamic_clearance_m": min_dynamic if math.isfinite(min_dynamic) else 0.0,
            "dynamic_clearance_applicable": int(bool(self.scenario.get("dynamic_trajectories"))),
            "negative_clearance_duration_s": negative_duration,
            "maximum_penetration_segment_s": maximum_negative,
            "penetration_segment_count": penetration_segments,
            "safety_filter_intervention_count": safety_count,
            "safety_filter_intervention_duration_s": safety_duration,
            "cmd_vel_override_count": override_count, "goal_takeover_trigger_count": 0,
            "controller_saturation_count": saturation_count,
            "mean_linear_velocity": float(np.mean(np.abs(command_linear))) if command_linear else 0.0,
            "mean_angular_velocity": float(np.mean(np.abs(command_angular))) if command_angular else 0.0,
            "trajectory_length": float(sum(path_lengths)),
            "discrete_to_continuous_action_mismatch": mismatch_count,
            "attempted_vertex_conflicts": vertex_conflicts, "attempted_swap_conflicts": swap_conflicts,
            "action_flip_count": action_flips,
            "action_record_count": len(action_rows), "action_complete_count": action_complete_count,
            "action_failed_count": sum(int(row["action_failed"]) for row in action_rows),
            "action_completion_rate": action_complete_count / max(1, len(action_rows)),
            "subgoal_execution_error_mean_m": float(np.mean([row["position_error_m"] for row in action_rows])) if action_rows else None,
            "controller_frequency_hz": controller_frequency,
            "controller_time_gap_p95_s": percentile(intervals, 95),
            "controller_time_gap_max_s": max(intervals, default=0.0),
            "decision_latency_mean_ms": float(np.mean(decision_latencies)) if decision_latencies else 0.0,
            "decision_latency_p95_ms": percentile(decision_latencies, 95) or 0.0,
            "latency_components": {
                key: {"mean": float(np.mean([row.get(key, 0.0) for row in component_latencies])),
                      "p95": percentile([row.get(key, 0.0) for row in component_latencies], 95)}
                for key in sorted({key for row in component_latencies for key in row})
            },
            "wall_clock_runtime_s": time.monotonic() - runtime_start,
            "runtime_failure": int(bool(engineering_failure)), "runtime_error": engineering_failure,
            "contact_events": self.contact_counter.events,
        }
        (self.output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-file", type=Path, required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--method", choices=("SCRIPTED", "M2", "M9", "M11", "M12", "M16"), required=True)
    parser.add_argument("--backbone", choices=("IPPO-Local", "MAPPO/Base"), required=True)
    parser.add_argument("--repeat-seed", type=int, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--controller-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    scenario = base.load_scenario(args.scenario_file, args.scenario_id)
    rclpy.init()
    node = ETCGTRPaperExperimentV12(
        scenario, args.method, args.backbone, args.repeat_seed, args.weights,
        args.config, args.controller_config, args.output_dir,
    )
    try:
        result = node.run()
        print(json.dumps({key: result[key] for key in (
            "run_id", "task_completion", "collision_free_completion",
            "termination_reason", "controller_frequency_hz", "controller_time_gap_max_s",
        )}), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
