from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Tuple


class ActionExecutionState(str, Enum):
    ROTATE_TO_SUBGOAL = "ROTATE_TO_SUBGOAL"
    TRANSLATE_TO_SUBGOAL = "TRANSLATE_TO_SUBGOAL"
    SETTLE = "SETTLE"
    ACTION_COMPLETE = "ACTION_COMPLETE"
    ACTION_FAILED = "ACTION_FAILED"


class ActionFailureReason(str, Enum):
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    EXECUTION_TIMEOUT = "EXECUTION_TIMEOUT"
    POSE_STALE = "POSE_STALE"
    INVALID_SUBGOAL = "INVALID_SUBGOAL"


def wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class ControllerConfigV11:
    control_dt_s: float = 0.05
    max_linear_mps: float = 0.22
    max_angular_radps: float = 1.20
    max_linear_accel_mps2: float = 0.45
    max_angular_accel_radps2: float = 2.50
    rotate_enter_rad: float = 0.25
    translate_enter_rad: float = 0.20
    heading_complete_rad: float = 0.12
    subgoal_enter_m: float = 0.08
    subgoal_exit_m: float = 0.12
    cardinal_complete_m: float = 0.06
    diagonal_complete_m: float = 0.08
    settle_time_s: float = 0.15
    stay_hold_s: float = 0.50
    safety_blocked_s: float = 0.75
    pose_stale_s: float = 0.20
    k_linear: float = 0.80
    k_angular: float = 1.80
    timeout_min_s: float = 4.0
    timeout_max_s: float = 8.0


@dataclass
class ActionExecutionRecordV11:
    agent_id: int
    policy_step: int
    action_id: int
    state: str
    started_sim_s: float
    completed_sim_s: float | None
    subgoal_x: float
    subgoal_y: float
    target_heading_rad: float
    position_error_m: float
    heading_error_rad: float
    action_complete: int
    action_failed: int
    failure_reason: str
    timeout_s: float
    safety_blocked_duration_s: float
    raw_linear_mps: float
    raw_angular_radps: float
    limited_linear_mps: float
    limited_angular_radps: float
    final_linear_mps: float
    final_angular_radps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActionExecutorV11:
    def __init__(self, agent_id: int, config: ControllerConfigV11) -> None:
        self.agent_id = int(agent_id)
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.action_id = 0
        self.policy_step = -1
        self.state = ActionExecutionState.ACTION_COMPLETE
        self.failure_reason = ""
        self.started_sim_s = 0.0
        self.completed_sim_s: float | None = None
        self.subgoal = (0.0, 0.0)
        self.target_heading = 0.0
        self.timeout_s = self.config.timeout_min_s
        self.settle_started: float | None = None
        self.safety_blocked_duration_s = 0.0
        self.last_pose_sim_s = 0.0
        self.previous_limited = (0.0, 0.0)
        self.last_values = (0.0,) * 6

    @property
    def terminal(self) -> bool:
        return self.state in {ActionExecutionState.ACTION_COMPLETE, ActionExecutionState.ACTION_FAILED}

    @property
    def active(self) -> bool:
        return not self.terminal

    def begin(
        self,
        action_id: int,
        policy_step: int,
        pose: Tuple[float, float, float],
        subgoal: Tuple[float, float],
        sim_time_s: float,
    ) -> None:
        self.action_id = int(action_id)
        self.policy_step = int(policy_step)
        self.started_sim_s = float(sim_time_s)
        self.completed_sim_s = None
        self.subgoal = (float(subgoal[0]), float(subgoal[1]))
        dx, dy = self.subgoal[0] - pose[0], self.subgoal[1] - pose[1]
        self.target_heading = pose[2] if self.action_id == 0 else math.atan2(dy, dx)
        distance = math.hypot(dx, dy)
        initial_heading = abs(wrap_angle(self.target_heading - pose[2]))
        estimate = initial_heading / 0.90 + distance / 0.16 + 1.0
        self.timeout_s = max(self.config.timeout_min_s, min(self.config.timeout_max_s, estimate))
        self.state = ActionExecutionState.SETTLE if self.action_id == 0 else ActionExecutionState.ROTATE_TO_SUBGOAL
        self.failure_reason = ""
        self.settle_started = sim_time_s if self.action_id == 0 else None
        self.safety_blocked_duration_s = 0.0
        self.last_pose_sim_s = sim_time_s
        self.previous_limited = (0.0, 0.0)
        self.last_values = (0.0,) * 6

    def fail(self, reason: ActionFailureReason, sim_time_s: float) -> None:
        self.state = ActionExecutionState.ACTION_FAILED
        self.failure_reason = reason.value
        self.completed_sim_s = float(sim_time_s)
        self.previous_limited = (0.0, 0.0)

    def _final_tolerance(self) -> float:
        return self.config.diagonal_complete_m if self.action_id in {2, 4, 6, 8} else self.config.cardinal_complete_m

    def raw_command(self, pose: Tuple[float, float, float], sim_time_s: float) -> Tuple[float, float]:
        if self.terminal:
            return (0.0, 0.0)
        if sim_time_s - self.started_sim_s > self.timeout_s + 1e-9:
            self.fail(ActionFailureReason.EXECUTION_TIMEOUT, sim_time_s)
            return (0.0, 0.0)
        dx, dy = self.subgoal[0] - pose[0], self.subgoal[1] - pose[1]
        distance = math.hypot(dx, dy)
        heading_error = wrap_angle(self.target_heading - pose[2])
        if self.action_id == 0:
            if sim_time_s - self.started_sim_s >= self.config.stay_hold_s:
                self.state = ActionExecutionState.ACTION_COMPLETE
                self.completed_sim_s = float(sim_time_s)
            return (0.0, 0.0)

        if self.state == ActionExecutionState.ROTATE_TO_SUBGOAL:
            if abs(heading_error) <= self.config.translate_enter_rad:
                self.state = ActionExecutionState.TRANSLATE_TO_SUBGOAL
            else:
                return (0.0, self.config.k_angular * heading_error)

        if self.state == ActionExecutionState.TRANSLATE_TO_SUBGOAL:
            if distance <= self.config.subgoal_enter_m:
                self.state = ActionExecutionState.SETTLE
                self.settle_started = None
            elif abs(heading_error) > self.config.rotate_enter_rad:
                self.state = ActionExecutionState.ROTATE_TO_SUBGOAL
                return (0.0, self.config.k_angular * heading_error)
            else:
                linear = min(self.config.max_linear_mps, max(0.035, self.config.k_linear * distance))
                linear *= max(0.35, math.cos(heading_error))
                return (linear, self.config.k_angular * heading_error)

        if self.state == ActionExecutionState.SETTLE:
            if distance > self.config.subgoal_exit_m:
                self.state = ActionExecutionState.TRANSLATE_TO_SUBGOAL
                self.settle_started = None
            elif abs(heading_error) > self.config.heading_complete_rad:
                self.settle_started = None
                return (0.0, self.config.k_angular * heading_error)
            elif distance > self._final_tolerance():
                self.settle_started = None
                return (min(0.07, max(0.025, 0.60 * distance)), self.config.k_angular * heading_error)
            else:
                if self.settle_started is None:
                    self.settle_started = float(sim_time_s)
                if sim_time_s - self.settle_started >= self.config.settle_time_s:
                    self.state = ActionExecutionState.ACTION_COMPLETE
                    self.completed_sim_s = float(sim_time_s)
                return (0.0, 0.0)
        return (0.0, 0.0)

    def limit_command(self, raw_linear: float, raw_angular: float) -> Tuple[float, float]:
        cfg = self.config
        target_linear = clip(raw_linear, cfg.max_linear_mps)
        target_angular = clip(raw_angular, cfg.max_angular_radps)
        linear_delta = cfg.max_linear_accel_mps2 * cfg.control_dt_s
        angular_delta = cfg.max_angular_accel_radps2 * cfg.control_dt_s
        linear = self.previous_limited[0] + clip(target_linear - self.previous_limited[0], linear_delta)
        angular = self.previous_limited[1] + clip(target_angular - self.previous_limited[1], angular_delta)
        self.previous_limited = (linear, angular)
        return linear, angular

    def observe_final_command(self, final_linear: float, final_angular: float,
                              safety_reason: str, sim_time_s: float) -> None:
        if self.active and safety_reason == "swept_clearance_below_margin" and abs(final_linear) < 1e-9:
            self.safety_blocked_duration_s += self.config.control_dt_s
        else:
            self.safety_blocked_duration_s = 0.0
        if self.active and self.safety_blocked_duration_s >= self.config.safety_blocked_s - 1e-9:
            self.fail(ActionFailureReason.SAFETY_BLOCKED, sim_time_s)

    def record(self, pose: Tuple[float, float, float]) -> ActionExecutionRecordV11:
        dx, dy = self.subgoal[0] - pose[0], self.subgoal[1] - pose[1]
        raw_linear, raw_angular, limited_linear, limited_angular, final_linear, final_angular = self.last_values
        return ActionExecutionRecordV11(
            agent_id=self.agent_id, policy_step=self.policy_step, action_id=self.action_id,
            state=self.state.value, started_sim_s=self.started_sim_s,
            completed_sim_s=self.completed_sim_s, subgoal_x=self.subgoal[0], subgoal_y=self.subgoal[1],
            target_heading_rad=self.target_heading, position_error_m=math.hypot(dx, dy),
            heading_error_rad=abs(wrap_angle(self.target_heading - pose[2])),
            action_complete=int(self.state == ActionExecutionState.ACTION_COMPLETE),
            action_failed=int(self.state == ActionExecutionState.ACTION_FAILED),
            failure_reason=self.failure_reason, timeout_s=self.timeout_s,
            safety_blocked_duration_s=self.safety_blocked_duration_s,
            raw_linear_mps=raw_linear, raw_angular_radps=raw_angular,
            limited_linear_mps=limited_linear, limited_angular_radps=limited_angular,
            final_linear_mps=final_linear, final_angular_radps=final_angular,
        )
