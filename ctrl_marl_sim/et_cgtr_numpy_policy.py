from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

from .et_cgtr_core import (
    ETCGTRConfig,
    ETCGTRPlugin,
    masked_softmax,
    sample_with_uniform,
    stable_uniform,
)

Cell = Tuple[int, int]
ACTION_VALUES: Tuple[Cell, ...] = (
    (0, 0), (-1, 0), (-1, -1), (0, -1), (1, -1),
    (1, 0), (1, 1), (0, 1), (-1, 1),
)
METHODS = ("M2", "M9", "M11", "M12", "M16")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_for_method(method_id: str, frozen: ETCGTRConfig) -> ETCGTRConfig | None:
    if method_id == "M2":
        return None
    if method_id == "M9":
        return replace(
            frozen,
            config_id="M9-CG-CTLR-lexicographic",
            trigger_enabled=False,
            objective="lexicographic",
            cjap_enabled=False,
            persistent_recovery=False,
            recovery_horizon=1,
        )
    if method_id == "M11":
        return replace(
            frozen,
            config_id="M11-CG-CJAP",
            trigger_enabled=False,
            persistent_recovery=False,
            recovery_horizon=1,
        )
    if method_id in {"M12", "M16"}:
        return replace(frozen, config_id=method_id)
    raise ValueError(method_id)


class NumpyActor:
    """Exact NumPy forward pass for the frozen 28-128-128-9 actor."""

    def __init__(self, path: Path):
        payload = np.load(path, allow_pickle=False)
        self.w0 = payload["actor_backbone_0_weight"].astype(np.float32)
        self.b0 = payload["actor_backbone_0_bias"].astype(np.float32)
        self.w1 = payload["actor_backbone_2_weight"].astype(np.float32)
        self.b1 = payload["actor_backbone_2_bias"].astype(np.float32)
        self.wh = payload["actor_head_weight"].astype(np.float32)
        self.bh = payload["actor_head_bias"].astype(np.float32)
        self.metadata = json.loads(str(payload["metadata_json"].item()))
        expected = ((128, 28), (128, 128), (9, 128))
        if (self.w0.shape, self.w1.shape, self.wh.shape) != expected:
            raise ValueError(f"unexpected actor shapes in {path}")

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        x = np.maximum(0.0, observations @ self.w0.T + self.b0)
        x = np.maximum(0.0, x @ self.w1.T + self.b1)
        return x @ self.wh.T + self.bh


@dataclass
class RosScenarioView:
    scenario_id: str
    dynamic_cells_by_step: List[List[Cell]]

    def dynamic_at(self, step: int) -> List[Cell]:
        if not self.dynamic_cells_by_step:
            return []
        index = min(max(0, int(step)), len(self.dynamic_cells_by_step) - 1)
        return list(self.dynamic_cells_by_step[index])


class RosEnvView:
    STAY = 0
    ACTION_VALUES = ACTION_VALUES
    action_size = 9

    def __init__(self, scenario: Dict[str, Any]):
        self.map_size = int(scenario["map_size"])
        self.n_agents = int(scenario["n_agents"])
        self.static_obstacles: Set[Cell] = {tuple(value) for value in scenario["static_obstacles"]}
        self.agent_goals: List[Cell] = [tuple(value) for value in scenario["goals"]]
        dynamic_cells = [
            [tuple(cell) for cell in row]
            for row in scenario.get("dynamic_cells_by_policy_step", [])
        ]
        self.manifest = RosScenarioView(scenario["scenario_id"], dynamic_cells)
        self.agent_positions: List[Cell] = []
        self.agent_done: List[bool] = []
        self.agent_priority: List[float] = []
        self.agent_wait_steps: List[int] = []
        self.agent_stay_counts: List[int] = []
        self.dynamic_obstacles: Set[Cell] = set()
        self.step_count = 0

    @staticmethod
    def _manhattan(left: Cell, right: Cell) -> int:
        return abs(left[0] - right[0]) + abs(left[1] - right[1])

    @staticmethod
    def _chebyshev(left: Cell, right: Cell) -> int:
        return max(abs(left[0] - right[0]), abs(left[1] - right[1]))

    def reset(self, positions: Sequence[Cell]) -> None:
        self.agent_positions = list(positions)
        self.agent_done = [False] * self.n_agents
        self.agent_priority = [0.0] * self.n_agents
        self.agent_wait_steps = [0] * self.n_agents
        self.agent_stay_counts = [0] * self.n_agents
        self.dynamic_obstacles = set(self.manifest.dynamic_at(0))
        self.step_count = 0
        self._update_priorities()

    def update(self, positions: Sequence[Cell], done: Sequence[bool]) -> None:
        previous = list(self.agent_positions)
        self.agent_positions = list(positions)
        self.agent_done = list(done)
        for index, (old, new) in enumerate(zip(previous, self.agent_positions)):
            if old == new and not self.agent_done[index]:
                self.agent_stay_counts[index] += 1
                self.agent_wait_steps[index] += 1
            else:
                self.agent_stay_counts[index] = 0
                self.agent_wait_steps[index] = 0
        self.dynamic_obstacles = set(self.manifest.dynamic_at(self.step_count))
        self._update_priorities()

    def advance(self) -> None:
        self.step_count += 1

    def _local_conflict_density(self, agent: int) -> float:
        position, goal = self.agent_positions[agent], self.agent_goals[agent]
        score = 0.0
        for other_index, other in enumerate(self.agent_positions):
            if other_index == agent or self.agent_done[other_index]:
                continue
            if self._chebyshev(position, other) <= 2:
                score += 1.0
            if self._manhattan(other, goal) <= self._manhattan(position, goal):
                score += 0.5
        return score / max(1, self.n_agents - 1)

    def _update_priorities(self) -> None:
        scored = []
        norm = max(1, 2 * (self.map_size - 1))
        for agent in range(self.n_agents):
            if self.agent_done[agent]:
                continue
            distance = self._manhattan(self.agent_positions[agent], self.agent_goals[agent]) / norm
            conflict = self._local_conflict_density(agent)
            stagnation = min(self.agent_stay_counts[agent], 4) / 4.0
            scored.append((0.50 * distance + 0.35 * conflict + 0.15 * stagnation, agent))
        order = [agent for _, agent in sorted(
            scored,
            key=lambda item: (-item[0], (item[1] - self.step_count) % max(1, self.n_agents)),
        )]
        self.agent_priority = [0.0] * self.n_agents
        if order:
            self.agent_priority[order[0]] = 1.0
        if len(order) > 1:
            self.agent_priority[order[1]] = 0.5

    def _apply_action(
        self,
        position: Cell,
        action: int,
        include_dynamic: bool = True,
    ) -> Tuple[Cell, bool, str]:
        if action == self.STAY:
            return position, False, "stay"
        dr, dc = self.ACTION_VALUES[int(action)]
        nxt = (position[0] + dr, position[1] + dc)
        if not (0 <= nxt[0] < self.map_size and 0 <= nxt[1] < self.map_size):
            return position, True, "boundary"
        blockers = self.static_obstacles | (self.dynamic_obstacles if include_dynamic else set())
        if dr and dc:
            if (position[0] + dr, position[1]) in blockers or (position[0], position[1] + dc) in blockers:
                return position, True, "corner"
        if nxt in self.static_obstacles:
            return position, True, "static"
        if include_dynamic and nxt in self.dynamic_obstacles:
            return position, True, "dynamic"
        return nxt, False, "ok"

    def _valid_from(self, agent: int, position: Cell, mask_agents: bool = True) -> List[Tuple[int, Cell]]:
        occupied = {
            self.agent_positions[index]
            for index in range(self.n_agents)
            if index != agent and not self.agent_done[index]
        }
        result = []
        for action in range(self.action_size):
            nxt, invalid, _ = self._apply_action(position, action)
            if not invalid and not (mask_agents and action != self.STAY and nxt in occupied):
                result.append((action, nxt))
        return result

    def _ctlr_score(self, agent: int, action: int) -> float:
        position, goal = self.agent_positions[agent], self.agent_goals[agent]
        nxt, invalid, _ = self._apply_action(position, action)
        if invalid:
            return -1e9
        occupied = {
            self.agent_positions[index]
            for index in range(self.n_agents)
            if index != agent and not self.agent_done[index]
        }
        if action != self.STAY and nxt in occupied:
            return -1e9
        current = self._manhattan(position, goal)
        progress = current - self._manhattan(nxt, goal)
        second = self._valid_from(agent, nxt)
        lookahead = current - min((self._manhattan(cell, goal) for _, cell in second), default=current)
        branching = sum(1 for candidate, _ in second if candidate != self.STAY) / 8.0
        congestion = sum(
            1 for index, other in enumerate(self.agent_positions)
            if index != agent and not self.agent_done[index] and self._chebyshev(nxt, other) <= 2
        ) / max(1, self.n_agents - 1)
        conflict = sum(
            1 for index, other in enumerate(self.agent_positions)
            if index != agent and not self.agent_done[index] and self._manhattan(nxt, other) <= 1
        ) / max(1, self.n_agents - 1)
        stay_penalty = 0.15 if action == self.STAY and current > 0 else 0.0
        return float(progress + 0.8 * lookahead + 0.2 * branching - 0.45 * congestion - 0.55 * conflict - stay_penalty)

    def action_mask(self) -> np.ndarray:
        mask = np.ones((self.n_agents, self.action_size), dtype=np.float64)
        for agent in range(self.n_agents):
            if self.agent_done[agent]:
                mask[agent] = 0.0
                mask[agent, self.STAY] = 1.0
                continue
            for action in range(self.action_size):
                _, invalid, _ = self._apply_action(self.agent_positions[agent], action)
                if invalid:
                    mask[agent, action] = 0.0
            if not mask[agent].any():
                mask[agent, self.STAY] = 1.0
        return mask

    def _edge_flags(self, position: Cell) -> List[float]:
        row, col = position
        if 1 <= row < self.map_size - 1 and 1 <= col < self.map_size - 1:
            return [1.0, 0.0, 0.0]
        if row in (0, self.map_size - 1) and col in (0, self.map_size - 1):
            return [0.0, 0.0, 1.0]
        return [0.0, 1.0, 0.0]

    def observation(self, agent: int) -> np.ndarray:
        position, goal = self.agent_positions[agent], self.agent_goals[agent]
        denom = max(1, self.map_size - 1)
        values: List[float] = [
            (goal[0] - position[0]) / denom,
            (goal[1] - position[1]) / denom,
            self._manhattan(position, goal) / max(1, 2 * denom),
        ]
        for dr, dc in self.ACTION_VALUES[1:]:
            nxt = (position[0] + dr, position[1] + dc)
            values.append(float(
                not (0 <= nxt[0] < self.map_size and 0 <= nxt[1] < self.map_size)
                or nxt in self.static_obstacles or nxt in self.dynamic_obstacles
            ))
        for dr, dc in self.ACTION_VALUES[1:]:
            nxt = (position[0] + dr, position[1] + dc)
            values.append(float(any(
                index != agent and not self.agent_done[index] and self.agent_positions[index] == nxt
                for index in range(self.n_agents)
            )))
        local_agents = sum(
            1 for index, other in enumerate(self.agent_positions)
            if index != agent and not self.agent_done[index] and self._chebyshev(position, other) <= 2
        )
        conflict = sum(
            1 for index, other in enumerate(self.agent_positions)
            if index != agent and not self.agent_done[index]
            and self._manhattan(other, goal) <= self._manhattan(position, goal)
        )
        dynamic_distance = min(
            (self._manhattan(position, cell) for cell in self.dynamic_obstacles),
            default=self.map_size,
        )
        values.extend([
            local_agents / max(1, self.n_agents - 1),
            conflict / max(1, self.n_agents - 1),
            dynamic_distance / max(1, 2 * denom),
            min(self.agent_stay_counts[agent], 10) / 10.0,
            self.agent_priority[agent],
            float(self.agent_done[agent]),
        ])
        values.extend(self._edge_flags(position))
        result = np.asarray(values, dtype=np.float32)
        if result.shape != (28,):
            raise RuntimeError(result.shape)
        return result

    def ctlr_bias(self, mask: np.ndarray, scale: float = 1.25) -> Tuple[np.ndarray, np.ndarray]:
        scores = np.full((self.n_agents, self.action_size), -1e9, dtype=np.float64)
        bias = np.zeros_like(scores)
        for agent in range(self.n_agents):
            for action in range(self.action_size):
                if mask[agent, action] > 0:
                    scores[agent, action] = self._ctlr_score(agent, action)
            valid = np.where((mask[agent] > 0) & (scores[agent] > -1e8))[0]
            if not len(valid):
                continue
            order = valid[np.lexsort((valid, -scores[agent, valid]))]
            topk = order[: min(3, len(order))]
            ranks = np.linspace(1.0, 0.3, len(topk), dtype=np.float64)
            selected = scores[agent, topk]
            zscore = (
                (selected - float(np.mean(selected))) / (float(np.std(selected)) + 1e-6)
                if len(selected) > 1 and float(np.std(selected)) > 1e-6
                else np.zeros_like(selected)
            )
            bias[agent, topk] = float(scale) * (0.65 * ranks + 0.35 * zscore)
        return scores, bias


class ETCGTRRosAdapter:
    def __init__(
        self,
        actor: NumpyActor,
        scenario: Dict[str, Any],
        method_id: str,
        frozen_config: ETCGTRConfig,
        evaluation_seed: int,
    ):
        if method_id not in METHODS:
            raise ValueError(method_id)
        self.actor = actor
        self.method_id = method_id
        self.evaluation_seed = int(evaluation_seed)
        self.env = RosEnvView(scenario)
        self.et_config = config_for_method(method_id, frozen_config)
        self.plugin = ETCGTRPlugin(self.et_config) if self.et_config is not None else None
        self.last_diagnostics: Dict[str, Any] = {}

    @property
    def priorities(self) -> List[float]:
        return list(self.env.agent_priority)

    def reset(self, positions: Sequence[Cell]) -> None:
        self.env.reset(positions)
        if self.plugin is not None:
            self.plugin.reset_episode()

    def update(self, positions: Sequence[Cell], done: Sequence[bool]) -> None:
        self.env.update(positions, done)

    def decide(self, capture_trace: bool = True) -> Tuple[List[int], Dict[str, Any]]:
        started = time.perf_counter_ns()
        actor_started = time.perf_counter_ns()
        observations = np.stack([self.env.observation(agent) for agent in range(self.env.n_agents)])
        raw = self.actor(observations).astype(np.float64)
        mask = self.env.action_mask()
        actor_ms = (time.perf_counter_ns() - actor_started) / 1_000_000.0
        _, ctlr_bias = self.env.ctlr_bias(mask)
        ctlr_logits = raw + ctlr_bias
        actor_actions: List[int] = []
        ctlr_actions: List[int] = []
        rng_rows: List[Dict[str, Any]] = []
        for agent in range(self.env.n_agents):
            actor_probability = masked_softmax(raw[agent], mask[agent])
            ctlr_probability = masked_softmax(ctlr_logits[agent], mask[agent])
            seed, uniform = stable_uniform(
                "et-cgtr-v9-action-crn",
                self.env.manifest.scenario_id,
                self.evaluation_seed,
                agent,
                self.env.step_count,
                "proposal",
            )
            actor_action = sample_with_uniform(actor_probability, uniform)
            ctlr_action = sample_with_uniform(ctlr_probability, uniform)
            actor_actions.append(int(actor_action))
            ctlr_actions.append(int(ctlr_action))
            rng_rows.append({"agent": agent, "seed": seed, "uniform": uniform})
        if self.plugin is None:
            final = list(actor_actions)
            plugin_trace: Dict[str, Any] = {}
            plugin_timings: Dict[str, float] = {}
        else:
            decision = self.plugin.refine(
                self.env,
                raw,
                mask,
                actor_actions,
                ctlr_actions,
                self.evaluation_seed,
            )
            final = list(decision.final_actions)
            plugin_trace = decision.trace
            plugin_timings = decision.timings_ms
        total_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        raw_targets = [self.env._apply_action(self.env.agent_positions[i], actor_actions[i])[0] for i in range(self.env.n_agents)]
        final_targets = [self.env._apply_action(self.env.agent_positions[i], final[i])[0] for i in range(self.env.n_agents)]
        vertex = sum(
            1 for left in range(self.env.n_agents) for right in range(left + 1, self.env.n_agents)
            if raw_targets[left] == raw_targets[right] and not self.env.agent_done[left] and not self.env.agent_done[right]
        )
        swap = sum(
            1 for left in range(self.env.n_agents) for right in range(left + 1, self.env.n_agents)
            if raw_targets[left] == self.env.agent_positions[right]
            and raw_targets[right] == self.env.agent_positions[left]
            and raw_targets[left] != raw_targets[right]
        )
        self.last_diagnostics = {
            "method_id": self.method_id,
            "raw_actor_actions": actor_actions,
            "original_ctlr_actions": ctlr_actions,
            "final_actions": final,
            "raw_targets": raw_targets,
            "final_targets": final_targets,
            "action_mask": mask.astype(int).tolist() if capture_trace else [],
            "raw_actor_logits": raw.tolist() if capture_trace else [],
            "rng": rng_rows if capture_trace else [],
            "plugin": plugin_trace,
            "latency_ms": {"actor": actor_ms, **plugin_timings, "total": total_ms},
            "vertex_conflicts": vertex,
            "swap_conflicts": swap,
            "action_flips": sum(int(left != right) for left, right in zip(actor_actions, final)),
            "config_sha256": self.et_config.sha256 if self.et_config else "M2_NO_PLUGIN",
        }
        self.env.advance()
        return final, self.last_diagnostics

