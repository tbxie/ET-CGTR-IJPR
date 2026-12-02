from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


VERSION_CONTROL = "NOT_APPLICABLE_NO_GIT"
Cell = tuple[int, int]


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_seed(*parts: object, bits: int = 63) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << bits) - 1)


def stable_uniform(*parts: object) -> tuple[int, float]:
    seed = stable_seed(*parts)
    u53 = (stable_seed(seed, "u53") >> 10) & ((1 << 53) - 1)
    return seed, u53 / float(1 << 53)


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.where(mask > 0, logits, -np.inf).astype(np.float64)
    finite = np.isfinite(values)
    result = np.zeros_like(values, dtype=np.float64)
    if not finite.any():
        result[0] = 1.0
        return result
    peak = float(values[finite].max())
    result[finite] = np.exp(values[finite] - peak)
    total = float(result.sum())
    if total <= 0:
        result[:] = 0.0
        result[int(np.where(finite)[0][0])] = 1.0
        return result
    return result / total


def sample_with_uniform(probabilities: np.ndarray, uniform: float) -> int:
    cumulative = np.cumsum(probabilities, dtype=np.float64)
    return int(min(len(probabilities) - 1, np.searchsorted(cumulative, uniform, side="right")))


def _sign(value: int) -> int:
    return -1 if value < 0 else 1 if value > 0 else 0


def _manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _chebyshev(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass(frozen=True)
class ETCGTRConfig:
    config_id: str = "ETCGTR-default"
    trigger_mode: str = "OR"
    max_group_size: int = 4
    candidate_k: int = 3
    horizon: int = 2
    beam_width: int = 16
    externality: str = "hybrid"
    objective: str = "lexicographic"
    actor_tie_break: bool = True
    recovery_horizon: int = 4
    cooldown: int = 2
    stagnation_horizon: int = 4
    cjap_mode: str = "backtracking"
    backtrack_budget: int = 32
    persistent_recovery: bool = True
    priority_inheritance: bool = True
    directional_reservation: bool = True
    trigger_enabled: bool = True
    group_repair_enabled: bool = True
    cjap_enabled: bool = True
    random_joint_repair: bool = False
    original_ctlr_on_trigger: bool = False
    oracle_horizon: int = 8
    schema: str = "ETCGTRConfigV1"

    def __post_init__(self) -> None:
        if self.max_group_size not in {2, 3, 4, 5, 6}:
            raise ValueError("max_group_size must be 2..6")
        if self.candidate_k not in {2, 3, 4}:
            raise ValueError("candidate_k must be 2, 3, or 4")
        if self.horizon not in {1, 2, 3}:
            raise ValueError("horizon must be 1, 2, or 3")
        if self.beam_width not in {8, 16, 32}:
            raise ValueError("beam_width must be 8, 16, or 32")
        if self.externality not in {"none", "action-count", "progress-regret", "hybrid"}:
            raise ValueError(self.externality)
        if self.objective not in {"weighted", "lexicographic"}:
            raise ValueError(self.objective)
        if self.recovery_horizon not in {1, 2, 3, 4, 6}:
            raise ValueError("unsupported recovery horizon")
        if self.cooldown not in {1, 2, 3}:
            raise ValueError("cooldown must be 1, 2, or 3")
        if self.cjap_mode not in {"none", "greedy", "priority", "backtracking"}:
            raise ValueError(self.cjap_mode)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(asdict(self)).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["config_sha256"] = self.sha256
        return payload


@dataclass
class ConflictGraph:
    n_agents: int
    edges: dict[tuple[int, int], tuple[str, ...]] = field(default_factory=dict)
    directed_edges: set[tuple[int, int]] = field(default_factory=set)
    edge_weights: dict[tuple[int, int], int] = field(default_factory=dict)

    def add(self, left: int, right: int, reason: str, weight: int, directed: bool = False) -> None:
        if left == right:
            return
        edge = (min(left, right), max(left, right))
        reasons = set(self.edges.get(edge, ()))
        reasons.add(reason)
        self.edges[edge] = tuple(sorted(reasons))
        self.edge_weights[edge] = max(weight, self.edge_weights.get(edge, 0))
        if directed:
            self.directed_edges.add((left, right))

    def neighbors(self, agent: int) -> set[int]:
        result: set[int] = set()
        for left, right in self.edges:
            if left == agent:
                result.add(right)
            elif right == agent:
                result.add(left)
        return result

    def components(self, active: Iterable[int] | None = None) -> list[tuple[int, ...]]:
        nodes = set(range(self.n_agents) if active is None else active)
        result: list[tuple[int, ...]] = []
        while nodes:
            seed = min(nodes)
            stack = [seed]
            component: set[int] = set()
            while stack:
                node = stack.pop()
                if node in component or node not in nodes:
                    continue
                component.add(node)
                stack.extend(sorted(self.neighbors(node) & nodes, reverse=True))
            nodes -= component
            result.append(tuple(sorted(component)))
        return result

    def has_directed_cycle(self, members: Sequence[int]) -> bool:
        allowed = set(members)
        visiting: set[int] = set()
        visited: set[int] = set()

        def visit(node: int) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for left, right in sorted(self.directed_edges):
                if left == node and right in allowed and visit(right):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        return any(visit(node) for node in sorted(allowed))

    def reasons_for(self, members: Sequence[int]) -> set[str]:
        allowed = set(members)
        reasons: set[str] = set()
        for edge, values in self.edges.items():
            if edge[0] in allowed and edge[1] in allowed:
                reasons.update(values)
        return reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_agents": self.n_agents,
            "edges": [
                {
                    "agents": list(edge),
                    "reasons": list(self.edges[edge]),
                    "weight": self.edge_weights[edge],
                }
                for edge in sorted(self.edges)
            ],
            "directed_edges": [list(edge) for edge in sorted(self.directed_edges)],
        }


@dataclass
class CandidateBatch:
    members: tuple[int, ...]
    actions: dict[int, tuple[int, ...]]
    sources: dict[int, dict[int, tuple[str, ...]]]
    actor_probabilities: np.ndarray
    action_mask: np.ndarray


@dataclass
class JointCandidate:
    actions: tuple[int, ...]
    vector: tuple[float, ...]
    weighted_score: float
    hard_conflicts: int
    predicted_conflicts: int
    blocking_count: float
    progress_regret: float
    feasible: bool

    def to_dict(self, members: Sequence[int]) -> dict[str, Any]:
        return {
            "actions": {str(agent): int(action) for agent, action in zip(members, self.actions)},
            "lexicographic_vector": [float(value) for value in self.vector],
            "weighted_score": float(self.weighted_score),
            "hard_conflicts": int(self.hard_conflicts),
            "predicted_conflicts": int(self.predicted_conflicts),
            "blocking_count": float(self.blocking_count),
            "progress_regret": float(self.progress_regret),
            "feasible": int(self.feasible),
        }


@dataclass
class RecoveryRecord:
    members: tuple[int, ...]
    remaining: int
    age: int
    cooldown_remaining: int
    start_step: int
    trigger_reasons: tuple[str, ...]
    initial_distance: float
    last_distance: float


@dataclass
class EpisodeRecoveryState:
    position_history: list[tuple[Cell, ...]] = field(default_factory=list)
    group_distance_history: dict[tuple[int, ...], list[float]] = field(default_factory=dict)
    recoveries: list[RecoveryRecord] = field(default_factory=list)
    cooldown_until: dict[tuple[int, ...], int] = field(default_factory=dict)
    trigger_count: int = 0
    recovery_successes: int = 0
    recovery_failures: int = 0
    recovery_steps: int = 0
    group_size_histogram: dict[int, int] = field(default_factory=dict)
    exit_reasons: dict[str, int] = field(default_factory=dict)


@dataclass
class ETCGTRDecision:
    final_actions: list[int]
    raw_actor_actions: list[int]
    original_ctlr_actions: list[int]
    trace: dict[str, Any]
    timings_ms: dict[str, float]


def _target(env: Any, agent: int, action: int, *, step_offset: int = 1) -> tuple[Cell, str | None]:
    current = env.agent_positions[agent]
    if env.agent_done[agent]:
        return current, None
    dr, dc = env.ACTION_VALUES[int(action)]
    nxt = (current[0] + int(dr), current[1] + int(dc))
    if not (0 <= nxt[0] < env.map_size and 0 <= nxt[1] < env.map_size):
        return current, "boundary"
    if nxt in env.static_obstacles:
        return current, "static"
    if dr != 0 and dc != 0:
        if (current[0] + int(dr), current[1]) in env.static_obstacles or (
            current[0],
            current[1] + int(dc),
        ) in env.static_obstacles:
            return current, "corner-cut"
    dynamic = set(env.manifest.dynamic_at(env.step_count + step_offset))
    if nxt in dynamic:
        return current, "dynamic"
    return nxt, None


def _valid_targets(env: Any, agent: int, position: Cell | None = None, step_offset: int = 1) -> dict[int, Cell]:
    original = env.agent_positions[agent]
    if position is not None:
        env.agent_positions[agent] = position
    try:
        result: dict[int, Cell] = {}
        for action in range(env.action_size):
            target, invalid = _target(env, agent, action, step_offset=step_offset)
            if invalid is None:
                result[action] = target
        return result
    finally:
        env.agent_positions[agent] = original


def _branching(env: Any, agent: int, position: Cell) -> int:
    return sum(action != env.STAY for action in _valid_targets(env, agent, position, 2))


def _joint_conflicts(
    env: Any,
    actions: Sequence[int],
    *,
    members: Sequence[int] | None = None,
    step_offset: int = 1,
) -> tuple[int, list[dict[str, Any]], list[Cell]]:
    selected = set(range(env.n_agents) if members is None else members)
    targets: list[Cell] = []
    invalids: list[str | None] = []
    for agent, action in enumerate(actions):
        target, invalid = _target(env, agent, int(action), step_offset=step_offset)
        targets.append(target)
        invalids.append(invalid)
    events: list[dict[str, Any]] = []
    for agent in sorted(selected):
        if invalids[agent] is not None:
            events.append({"type": invalids[agent], "agents": [agent]})
    for left in range(env.n_agents):
        for right in range(left + 1, env.n_agents):
            if left not in selected and right not in selected:
                continue
            if env.agent_done[left] or env.agent_done[right]:
                continue
            if targets[left] == targets[right]:
                events.append({"type": "vertex", "agents": [left, right], "cell": list(targets[left])})
            if (
                targets[left] == env.agent_positions[right]
                and targets[right] == env.agent_positions[left]
                and targets[left] != targets[right]
            ):
                events.append({"type": "swap", "agents": [left, right]})
    return len(events), events, targets


class ETCGTRPlugin:
    def __init__(self, config: ETCGTRConfig):
        self.config = config
        self.state = EpisodeRecoveryState()
        self.oracle_mode = False
        self.detailed_trace = True

    def reset_episode(self) -> None:
        self.state = EpisodeRecoveryState()

    def build_conflict_graph(self, env: Any, proposals: Sequence[int]) -> ConflictGraph:
        graph = ConflictGraph(env.n_agents)
        targets = [_target(env, agent, int(action))[0] for agent, action in enumerate(proposals)]
        two_step: list[set[Cell]] = []
        valid_before: list[dict[int, Cell]] = []
        for agent in range(env.n_agents):
            valid_before.append(_valid_targets(env, agent))
            two_step.append(set(_valid_targets(env, agent, targets[agent], 2).values()) | {targets[agent]})
        dynamic_next = set(env.manifest.dynamic_at(env.step_count + 1))
        dynamic_second = set(env.manifest.dynamic_at(env.step_count + 2))
        for left in range(env.n_agents):
            if env.agent_done[left]:
                continue
            for right in range(left + 1, env.n_agents):
                if env.agent_done[right]:
                    continue
                if targets[left] == targets[right]:
                    graph.add(left, right, "vertex", 4)
                if (
                    targets[left] == env.agent_positions[right]
                    and targets[right] == env.agent_positions[left]
                    and targets[left] != targets[right]
                ):
                    graph.add(left, right, "swap", 4)
                if two_step[left] & two_step[right]:
                    graph.add(left, right, "two-step-overlap", 3)
                left_branch = _branching(env, left, targets[left])
                right_branch = _branching(env, right, targets[right])
                left_move = (
                    targets[left][0] - env.agent_positions[left][0],
                    targets[left][1] - env.agent_positions[left][1],
                )
                right_move = (
                    targets[right][0] - env.agent_positions[right][0],
                    targets[right][1] - env.agent_positions[right][1],
                )
                opposing = left_move[0] * right_move[0] + left_move[1] * right_move[1] < 0
                if opposing and left_branch <= 2 and right_branch <= 2 and _chebyshev(targets[left], targets[right]) <= 3:
                    graph.add(left, right, "bottleneck-opposition", 3)
                if targets[left] in set(valid_before[right].values()):
                    graph.add(left, right, "blocking-externality", 2, directed=True)
                if targets[right] in set(valid_before[left].values()):
                    graph.add(right, left, "blocking-externality", 2, directed=True)
                goal_left = (
                    _sign(env.agent_goals[left][0] - env.agent_positions[left][0]),
                    _sign(env.agent_goals[left][1] - env.agent_positions[left][1]),
                )
                goal_right = (
                    _sign(env.agent_goals[right][0] - env.agent_positions[right][0]),
                    _sign(env.agent_goals[right][1] - env.agent_positions[right][1]),
                )
                if (
                    _chebyshev(env.agent_positions[left], env.agent_positions[right]) <= 2
                    and goal_left[0] * goal_right[0] + goal_left[1] * goal_right[1] < 0
                ):
                    graph.add(left, right, "near-facing", 1)
                shared_dynamic = (
                    ({targets[left]} | two_step[left])
                    & ({targets[right]} | two_step[right])
                    & (dynamic_next | dynamic_second)
                )
                if shared_dynamic:
                    graph.add(left, right, "dynamic-competition", 3)
        return graph

    def _split_large_group(self, graph: ConflictGraph, members: Sequence[int]) -> list[tuple[int, ...]]:
        remaining = set(members)
        result: list[tuple[int, ...]] = []
        while remaining:
            weighted_degree = {
                agent: sum(
                    graph.edge_weights[edge]
                    for edge in graph.edge_weights
                    if agent in edge and edge[0] in remaining and edge[1] in remaining
                )
                for agent in remaining
            }
            seed = sorted(remaining, key=lambda agent: (-weighted_degree[agent], agent))[0]
            group = [seed]
            remaining.remove(seed)
            while remaining and len(group) < self.config.max_group_size:
                candidates = []
                for agent in remaining:
                    connection = sum(
                        graph.edge_weights.get((min(agent, member), max(agent, member)), 0)
                        for member in group
                    )
                    candidates.append((-connection, agent))
                connection, agent = sorted(candidates)[0]
                if -connection <= 0:
                    break
                group.append(agent)
                remaining.remove(agent)
            result.append(tuple(sorted(group)))
        return result

    def interaction_groups(self, graph: ConflictGraph, env: Any) -> list[tuple[int, ...]]:
        active = [agent for agent in range(env.n_agents) if not env.agent_done[agent]]
        groups: list[tuple[int, ...]] = []
        for component in graph.components(active):
            if len(component) < 2:
                continue
            if len(component) <= self.config.max_group_size:
                groups.append(component)
            else:
                groups.extend(group for group in self._split_large_group(graph, component) if len(group) >= 2)
        return sorted(groups)

    def _distance_sum(self, env: Any, members: Sequence[int]) -> float:
        return float(sum(_manhattan(env.agent_positions[agent], env.agent_goals[agent]) for agent in members))

    def _matching_recovery(self, members: Sequence[int]) -> RecoveryRecord | None:
        target = set(members)
        best: tuple[float, RecoveryRecord] | None = None
        for record in self.state.recoveries:
            current = set(record.members)
            score = len(target & current) / max(1, len(target | current))
            if best is None or score > best[0]:
                best = (score, record)
        return best[1] if best is not None and best[0] >= 0.5 else None

    def trigger_reasons(self, env: Any, graph: ConflictGraph, members: Sequence[int]) -> tuple[str, ...]:
        key = tuple(sorted(members))
        distance = self._distance_sum(env, members)
        history = self.state.group_distance_history.setdefault(key, [])
        history.append(distance)
        if len(history) > max(8, self.config.stagnation_horizon + 1):
            del history[:-max(8, self.config.stagnation_horizon + 1)]
        edge_reasons = graph.reasons_for(members)
        reasons: set[str] = set()
        if graph.has_directed_cycle(members):
            reasons.add("cycle")
        if edge_reasons & {"vertex", "swap"}:
            reasons.add("vertex")
        if (
            len(history) >= self.config.stagnation_horizon + 1
            and min(history[-self.config.stagnation_horizon :]) >= history[-self.config.stagnation_horizon - 1] - 1e-12
        ):
            reasons.add("stagnation")
        positions = tuple(env.agent_positions)
        for period in (2, 3):
            if len(self.state.position_history) >= period and positions == self.state.position_history[-period]:
                reasons.add("repeat")
        if "bottleneck-opposition" in edge_reasons:
            reasons.add("bottleneck")
        if any(_branching(env, agent, env.agent_positions[agent]) <= 2 for agent in members):
            reasons.add("branch")
        if "dynamic-competition" in edge_reasons:
            reasons.add("dynamic")
        mode = self.config.trigger_mode.upper()
        if mode == "OR":
            return tuple(sorted(reasons))
        if mode == "IMMEDIATE":
            return tuple(sorted(reasons & {"vertex", "dynamic"}))
        if mode == "RECOVERY":
            return tuple(sorted(reasons & {"cycle", "stagnation", "repeat"}))
        token = mode.removeprefix("T_").lower()
        return (token,) if token in reasons else ()

    def _update_recoveries(
        self,
        env: Any,
        groups: Sequence[tuple[int, ...]],
        graph: ConflictGraph,
    ) -> tuple[list[tuple[int, ...]], list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        active_groups: list[tuple[int, ...]] = []
        next_records: list[RecoveryRecord] = []
        for record in self.state.recoveries:
            current = next((group for group in groups if len(set(group) & set(record.members)) / max(1, len(set(group) | set(record.members))) >= 0.5), None)
            if current is None:
                reason = "membership_changed"
            elif not graph.reasons_for(current):
                reason = "graph_clear"
            elif self._distance_sum(env, current) < record.last_distance - 1e-12:
                self.state.recovery_successes += 1
                reason = "progress_restored"
            elif record.remaining <= 0:
                self.state.recovery_failures += 1
                reason = "horizon_reached"
            else:
                record.members = tuple(current)
                record.remaining -= 1
                record.age += 1
                record.last_distance = self._distance_sum(env, current)
                next_records.append(record)
                active_groups.append(tuple(current))
                self.state.recovery_steps += 1
                continue
            self.state.exit_reasons[reason] = self.state.exit_reasons.get(reason, 0) + 1
            self.state.cooldown_until[tuple(record.members)] = env.step_count + self.config.cooldown
            events.append({"event": "recovery_end", "members": list(record.members), "exit_reason": reason})
        self.state.recoveries = next_records
        return active_groups, events

    def select_triggered_groups(
        self,
        env: Any,
        graph: ConflictGraph,
        groups: Sequence[tuple[int, ...]],
    ) -> tuple[list[tuple[int, ...]], list[dict[str, Any]]]:
        active, events = self._update_recoveries(env, groups, graph)
        active_sets = [set(group) for group in active]
        if not self.config.trigger_enabled:
            return list(groups), events
        for group in groups:
            if any(set(group) == item for item in active_sets):
                continue
            reasons = self.trigger_reasons(env, graph, group)
            if not reasons:
                continue
            if env.step_count < self.state.cooldown_until.get(group, -1):
                continue
            self.state.trigger_count += 1
            self.state.group_size_histogram[len(group)] = self.state.group_size_histogram.get(len(group), 0) + 1
            active.append(group)
            events.append({"event": "recovery_start", "members": list(group), "trigger_reasons": list(reasons)})
            if self.config.persistent_recovery and self.config.recovery_horizon > 1:
                distance = self._distance_sum(env, group)
                self.state.recoveries.append(
                    RecoveryRecord(
                        members=group,
                        remaining=self.config.recovery_horizon - 1,
                        age=1,
                        cooldown_remaining=0,
                        start_step=env.step_count,
                        trigger_reasons=reasons,
                        initial_distance=distance,
                        last_distance=distance,
                    )
                )
        return sorted(set(active)), events

    def candidate_batch(
        self,
        env: Any,
        raw_logits: np.ndarray,
        mask: np.ndarray,
        actor_actions: Sequence[int],
        ctlr_actions: Sequence[int],
        members: Sequence[int],
    ) -> CandidateBatch:
        probabilities = np.asarray([masked_softmax(raw_logits[a], mask[a]) for a in range(env.n_agents)])
        actions: dict[int, tuple[int, ...]] = {}
        sources: dict[int, dict[int, tuple[str, ...]]] = {}
        for agent in members:
            valid = [int(value) for value in np.where(mask[agent] > 0)[0]]
            actor_order = sorted(valid, key=lambda action: (-probabilities[agent, action], action))
            ctlr_order = sorted(valid, key=lambda action: (-float(env._ctlr_score(agent, action)), action))
            raw_pool: list[tuple[int, str]] = [
                (int(actor_actions[agent]), "actor-top1"),
                (actor_order[1] if len(actor_order) > 1 else actor_order[0], "actor-top2"),
                (int(ctlr_actions[agent]), "ctlr-top1"),
                (ctlr_order[1] if len(ctlr_order) > 1 else ctlr_order[0], "ctlr-top2"),
            ]
            if env.STAY in valid:
                raw_pool.append((env.STAY, "stay"))
            lateral = [
                action
                for action in valid
                if action not in {value[0] for value in raw_pool}
                and _branching(env, agent, _target(env, agent, action)[0]) > _branching(env, agent, env.agent_positions[agent])
            ]
            if lateral:
                raw_pool.append((sorted(lateral, key=lambda action: (-probabilities[agent, action], action))[0], "yield"))
            source_map: dict[int, set[str]] = {}
            ordered: list[int] = []
            for action, source in raw_pool:
                source_map.setdefault(action, set()).add(source)
                if action not in ordered:
                    ordered.append(action)
            ranked = sorted(
                ordered,
                key=lambda action: (
                    0 if action == actor_actions[agent] else 1,
                    0 if action == ctlr_actions[agent] else 1,
                    -probabilities[agent, action],
                    action,
                ),
            )
            chosen = ranked[: self.config.candidate_k]
            hard_count, _, _ = _joint_conflicts(env, actor_actions, members=members)
            if hard_count and env.STAY in ordered and env.STAY not in chosen:
                chosen[-1] = env.STAY
            actions[agent] = tuple(dict.fromkeys(chosen))
            sources[agent] = {action: tuple(sorted(source_map[action])) for action in actions[agent]}
        return CandidateBatch(tuple(members), actions, sources, probabilities, mask.copy())

    def _future_conflicts(self, env: Any, actions: Sequence[int], members: Sequence[int]) -> int:
        positions = list(env.agent_positions)
        first_targets = [_target(env, agent, int(action))[0] for agent, action in enumerate(actions)]
        total = 0
        current = first_targets
        for depth in range(2, self.config.horizon + 1):
            next_positions = list(current)
            for agent in members:
                if env.agent_done[agent]:
                    continue
                choices = _valid_targets(env, agent, current[agent], depth)
                if choices:
                    next_positions[agent] = min(
                        choices.values(),
                        key=lambda cell: (_manhattan(cell, env.agent_goals[agent]), cell),
                    )
            for left, right in itertools.combinations(members, 2):
                if next_positions[left] == next_positions[right]:
                    total += 1
                if next_positions[left] == current[right] and next_positions[right] == current[left]:
                    total += 1
            current = next_positions
        return total

    def _externality(
        self,
        env: Any,
        actions: Sequence[int],
        members: Sequence[int],
        targets: Sequence[Cell],
    ) -> tuple[float, float]:
        count = 0.0
        regret = 0.0
        occupied_after = {targets[agent] for agent in members}
        for agent in members:
            before = _valid_targets(env, agent)
            after = {
                action: target
                for action, target in before.items()
                if action == env.STAY or target not in (occupied_after - {targets[agent]})
            }
            count += max(0, len(before) - len(after))

            def gain(item: tuple[int, Cell]) -> float:
                _, target = item
                current = _manhattan(env.agent_positions[agent], env.agent_goals[agent])
                one = current - _manhattan(target, env.agent_goals[agent])
                seconds = _valid_targets(env, agent, target, 2)
                two = max(
                    (current - _manhattan(cell, env.agent_goals[agent]) for cell in seconds.values()),
                    default=float(one),
                )
                return float(one + two)

            before_best = max((gain(item) for item in before.items()), default=0.0)
            after_best = max((gain(item) for item in after.items()), default=0.0)
            regret += max(0.0, before_best - after_best)
        return count, regret

    def evaluate_joint(
        self,
        env: Any,
        batch: CandidateBatch,
        base_actions: Sequence[int],
        joint_actions: Sequence[int],
    ) -> JointCandidate:
        full = list(base_actions)
        for agent, action in zip(batch.members, joint_actions):
            full[agent] = int(action)
        hard, _, targets = _joint_conflicts(env, full, members=batch.members)
        predicted = self._future_conflicts(env, full, batch.members) if self.config.horizon > 1 else 0
        blocking, regret = self._externality(env, full, batch.members, targets)
        current_distances = {
            agent: _manhattan(env.agent_positions[agent], env.agent_goals[agent]) for agent in batch.members
        }
        progresses = [
            current_distances[agent] - _manhattan(targets[agent], env.agent_goals[agent])
            for agent in batch.members
        ]
        critical_occupancy = sum(_branching(env, agent, targets[agent]) <= 2 for agent in batch.members)
        projected_wait = [
            env.agent_wait_steps[agent] + int(targets[agent] == env.agent_positions[agent])
            for agent in batch.members
        ]
        starvation = sum(value >= 8 for value in projected_wait)
        actor_deviation = -sum(
            math.log(max(1e-12, batch.actor_probabilities[agent, action]))
            for agent, action in zip(batch.members, joint_actions)
        )
        externality_vector: tuple[float, ...]
        if self.config.externality == "none":
            externality_vector = (0.0,)
        elif self.config.externality == "action-count":
            externality_vector = (blocking,)
        elif self.config.externality == "progress-regret":
            externality_vector = (regret,)
        else:
            externality_vector = (blocking, regret)
        vector = (
            float(hard),
            float(predicted),
            *externality_vector,
            float(-min(progresses, default=0.0)),
            float(-sum(progresses)),
            float(critical_occupancy),
            float(starvation),
            float(max(projected_wait, default=0)),
            float(np.var(projected_wait) if projected_wait else 0.0),
            float(actor_deviation if self.config.actor_tie_break else 0.0),
        )
        weighted = (
            -1000.0 * hard
            - 100.0 * predicted
            - 10.0 * blocking
            - 10.0 * regret
            + 2.0 * min(progresses, default=0.0)
            + sum(progresses)
            - critical_occupancy
            - 0.1 * actor_deviation
        )
        return JointCandidate(
            actions=tuple(int(value) for value in joint_actions),
            vector=vector,
            weighted_score=float(weighted),
            hard_conflicts=hard,
            predicted_conflicts=predicted,
            blocking_count=blocking,
            progress_regret=regret,
            feasible=hard == 0,
        )

    def search_joint(
        self,
        env: Any,
        batch: CandidateBatch,
        base_actions: Sequence[int],
    ) -> list[JointCandidate]:
        pools = [batch.actions[agent] for agent in batch.members]
        if len(batch.members) <= 3:
            combinations = list(itertools.product(*pools))
        else:
            partial: list[tuple[int, ...]] = [()]
            for depth, pool in enumerate(pools):
                expanded = [prefix + (action,) for prefix in partial for action in pool]
                scored: list[tuple[tuple[float, ...], tuple[int, ...]]] = []
                subset = batch.members[: depth + 1]
                for candidate in expanded:
                    full = list(base_actions)
                    for agent, action in zip(subset, candidate):
                        full[agent] = action
                    hard, _, _ = _joint_conflicts(env, full, members=subset)
                    actor_cost = -sum(
                        math.log(max(1e-12, batch.actor_probabilities[agent, action]))
                        for agent, action in zip(subset, candidate)
                    )
                    scored.append(((float(hard), actor_cost, *candidate), candidate))
                partial = [item[1] for item in sorted(scored, key=lambda item: item[0])[: self.config.beam_width]]
            combinations = partial
        evaluated = [self.evaluate_joint(env, batch, base_actions, actions) for actions in combinations]
        if self.config.objective == "weighted":
            evaluated.sort(key=lambda candidate: (-candidate.weighted_score, candidate.vector, candidate.actions))
        else:
            evaluated.sort(key=lambda candidate: (candidate.vector, candidate.actions))
        return evaluated

    def _oracle_rank(
        self,
        env: Any,
        batch: CandidateBatch,
        base_actions: Sequence[int],
        ranked: Sequence[JointCandidate],
    ) -> list[JointCandidate]:
        """Rank local candidates with privileged future-obstacle knowledge.

        This deterministic, non-deployable diagnostic never expands the action
        set. It performs a light H-step world-model rollout and is an upper-bound
        comparator rather than part of deployable ET-CGTR.
        """
        static = set(env.static_obstacles)
        initial_positions = tuple(env.agent_positions)
        initial_distance = [
            _manhattan(initial_positions[agent], env.agent_goals[agent])
            for agent in range(env.n_agents)
        ]

        def legal_target(position: Cell, action: int, offset: int) -> tuple[Cell, bool]:
            dr, dc = env.ACTION_VALUES[int(action)]
            nxt = (position[0] + int(dr), position[1] + int(dc))
            invalid = not (0 <= nxt[0] < env.map_size and 0 <= nxt[1] < env.map_size)
            invalid = invalid or nxt in static
            if dr != 0 and dc != 0:
                invalid = invalid or (position[0] + int(dr), position[1]) in static
                invalid = invalid or (position[0], position[1] + int(dc)) in static
            invalid = invalid or nxt in set(env.manifest.dynamic_at(env.step_count + offset))
            return (position if invalid else nxt), bool(invalid)

        scored: list[tuple[tuple[Any, ...], JointCandidate]] = []
        horizon = max(1, int(self.config.oracle_horizon))
        for candidate in ranked:
            positions = list(initial_positions)
            done = [bool(value) for value in env.agent_done]
            waits = [0] * env.n_agents
            collision_count = 0
            for offset in range(1, horizon + 1):
                if offset == 1:
                    actions = list(base_actions)
                    for agent, action in zip(batch.members, candidate.actions):
                        actions[agent] = int(action)
                else:
                    actions = []
                    for agent in range(env.n_agents):
                        if done[agent]:
                            actions.append(int(env.STAY))
                            continue
                        choices: list[tuple[int, int]] = []
                        for action in range(env.action_size):
                            target, invalid = legal_target(positions[agent], action, offset)
                            if not invalid:
                                choices.append((_manhattan(target, env.agent_goals[agent]), action))
                        actions.append(min(choices)[1] if choices else int(env.STAY))
                targets: list[Cell] = []
                invalids: list[bool] = []
                for agent, action in enumerate(actions):
                    target, invalid = legal_target(positions[agent], int(action), offset)
                    targets.append(target)
                    invalids.append(invalid)
                rejected: set[int] = {
                    agent for agent, invalid in enumerate(invalids) if invalid
                }
                collision_count += len(rejected)
                for left in range(env.n_agents):
                    for right in range(left + 1, env.n_agents):
                        if done[left] or done[right]:
                            continue
                        if targets[left] == targets[right]:
                            rejected.update((left, right))
                            collision_count += 1
                        elif (
                            targets[left] == positions[right]
                            and targets[right] == positions[left]
                            and targets[left] != targets[right]
                        ):
                            rejected.update((left, right))
                            collision_count += 1
                for agent in range(env.n_agents):
                    previous = positions[agent]
                    if agent not in rejected:
                        positions[agent] = targets[agent]
                    waits[agent] = waits[agent] + 1 if positions[agent] == previous else 0
                    done[agent] = done[agent] or positions[agent] == env.agent_goals[agent]
                if all(done):
                    break
            progress = [
                initial_distance[agent]
                - _manhattan(positions[agent], env.agent_goals[agent])
                for agent in batch.members
            ]
            remaining = [
                _manhattan(positions[agent], env.agent_goals[agent])
                for agent in range(env.n_agents)
            ]
            oracle_vector: tuple[Any, ...] = (
                float(collision_count),
                float(-sum(done)),
                float(-min(progress, default=0)),
                float(-sum(progress)),
                float(max(waits, default=0)),
                float(max(remaining, default=0)),
                float(sum(remaining)),
                candidate.vector,
                candidate.actions,
            )
            scored.append((oracle_vector, candidate))
        return [candidate for _, candidate in sorted(scored, key=lambda item: item[0])]

    def _directional_pair_conflict(
        self,
        env: Any,
        left: int,
        left_action: int,
        right: int,
        right_action: int,
    ) -> bool:
        if not self.config.directional_reservation:
            return False
        left_target, left_invalid = _target(env, left, left_action)
        right_target, right_invalid = _target(env, right, right_action)
        if left_invalid is not None or right_invalid is not None:
            return False
        left_move = (
            left_target[0] - env.agent_positions[left][0],
            left_target[1] - env.agent_positions[left][1],
        )
        right_move = (
            right_target[0] - env.agent_positions[right][0],
            right_target[1] - env.agent_positions[right][1],
        )
        if left_move == (0, 0) or right_move == (0, 0):
            return False
        if left_move[0] * right_move[0] + left_move[1] * right_move[1] >= 0:
            return False
        if _chebyshev(left_target, right_target) > 3:
            return False
        left_narrow = min(
            _branching(env, left, env.agent_positions[left]),
            _branching(env, left, left_target),
        ) <= 2
        right_narrow = min(
            _branching(env, right, env.agent_positions[right]),
            _branching(env, right, right_target),
        ) <= 2
        return bool(left_narrow and right_narrow)

    def _directional_conflict_count(
        self,
        env: Any,
        assignments: dict[int, int],
    ) -> int:
        pairs = 0
        agents = sorted(assignments)
        for index, left in enumerate(agents):
            for right in agents[index + 1 :]:
                pairs += int(
                    self._directional_pair_conflict(
                        env,
                        left,
                        assignments[left],
                        right,
                        assignments[right],
                    )
                )
        return pairs

    def _priority_order(self, env: Any, members: Sequence[int], recovery_age: dict[int, int]) -> list[int]:
        return sorted(
            members,
            key=lambda agent: (
                -float(env.agent_priority[agent]),
                -int(env.agent_wait_steps[agent]),
                -int(recovery_age.get(agent, 0)),
                (agent - env.step_count) % max(1, env.n_agents),
                agent,
            ),
        )

    def _compatible(
        self,
        env: Any,
        agent: int,
        action: int,
        assignments: dict[int, int],
    ) -> bool:
        target, invalid = _target(env, agent, action)
        if invalid is not None:
            return False
        for other, other_action in assignments.items():
            other_target, other_invalid = _target(env, other, other_action)
            if other_invalid is not None:
                continue
            if target == other_target:
                return False
            if target == env.agent_positions[other] and other_target == env.agent_positions[agent]:
                return False
            if self._directional_pair_conflict(
                env, agent, action, other, other_action
            ):
                return False
        return True

    def project(
        self,
        env: Any,
        base_actions: Sequence[int],
        batch: CandidateBatch,
        ranked: Sequence[JointCandidate],
    ) -> tuple[list[int], dict[str, Any]]:
        trace: dict[str, Any] = {
            "selected_rank": None,
            "priority_inheritance_chain": [],
            "backtrack_count": 0,
            "directional_conflict_rejections": 0,
            "fallback": "",
        }
        for rank, candidate in enumerate(ranked):
            full = list(base_actions)
            for agent, action in zip(batch.members, candidate.actions):
                full[agent] = action
            hard, _, _ = _joint_conflicts(env, full, members=batch.members)
            directional = self._directional_conflict_count(
                env, {agent: int(full[agent]) for agent in batch.members}
            )
            trace["directional_conflict_rejections"] += int(directional > 0)
            if hard == 0 and directional == 0:
                trace["selected_rank"] = rank
                return full, trace
        if self.config.cjap_mode == "none":
            trace["fallback"] = "unresolved"
            return list(base_actions), trace
        recovery_age = {
            agent: max((record.age for record in self.state.recoveries if agent in record.members), default=0)
            for agent in batch.members
        }
        order = (
            self._priority_order(env, batch.members, recovery_age)
            if self.config.priority_inheritance and self.config.cjap_mode in {"priority", "backtracking"}
            else list(batch.members)
        )
        trace["priority_inheritance_chain"] = list(order)
        candidate_order = {
            agent: list(batch.actions[agent]) + ([env.STAY] if env.STAY not in batch.actions[agent] else [])
            for agent in batch.members
        }
        assignments: dict[int, int] = {}
        budget = [0]

        def assign(depth: int) -> bool:
            if depth == len(order):
                return True
            agent = order[depth]
            for action in candidate_order[agent]:
                budget[0] += 1
                if budget[0] > self.config.backtrack_budget:
                    return False
                if self._compatible(env, agent, action, assignments):
                    assignments[agent] = action
                    if assign(depth + 1):
                        return True
                    assignments.pop(agent, None)
                if self.config.cjap_mode in {"greedy", "priority"}:
                    break
            return False

        success = assign(0)
        trace["backtrack_count"] = budget[0]
        full = list(base_actions)
        if success:
            for agent, action in assignments.items():
                full[agent] = int(action)
            trace["fallback"] = "local_backtracking"
        else:
            for agent in batch.members:
                full[agent] = env.STAY
            trace["fallback"] = "group_stay"
        return full, trace

    def refine(
        self,
        env: Any,
        raw_logits: np.ndarray,
        action_mask: np.ndarray,
        actor_actions: Sequence[int],
        ctlr_actions: Sequence[int],
        evaluation_seed: int,
    ) -> ETCGTRDecision:
        timings: dict[str, float] = {}
        started = time.perf_counter_ns()
        graph = self.build_conflict_graph(env, actor_actions)
        timings["graph"] = (time.perf_counter_ns() - started) / 1_000_000.0
        groups = self.interaction_groups(graph, env)
        triggered, recovery_events = self.select_triggered_groups(env, graph, groups)
        final = list(actor_actions)
        group_traces: list[dict[str, Any]] = []
        candidate_ns = beam_ns = cjap_ns = 0
        for group_index, members in enumerate(triggered):
            group_started = time.perf_counter_ns()
            batch = self.candidate_batch(env, raw_logits, action_mask, actor_actions, ctlr_actions, members)
            candidate_ns += time.perf_counter_ns() - group_started
            if self.config.original_ctlr_on_trigger:
                for agent in members:
                    final[agent] = int(ctlr_actions[agent])
                group_traces.append({"members": list(members), "mode": "matched-trigger-original-ctlr"})
                continue
            search_started = time.perf_counter_ns()
            if self.config.group_repair_enabled:
                ranked = self.search_joint(env, batch, final)
            else:
                actor_joint = tuple(int(final[agent]) for agent in members)
                ranked = [self.evaluate_joint(env, batch, final, actor_joint)]
            beam_ns += time.perf_counter_ns() - search_started
            if self.oracle_mode and ranked:
                ranked = self._oracle_rank(env, batch, final, ranked)
            if self.config.random_joint_repair and ranked:
                _, uniform = stable_uniform(
                    "et-cgtr-v9-random-joint",
                    env.manifest.scenario_id,
                    evaluation_seed,
                    env.step_count,
                    group_index,
                )
                feasible = [candidate for candidate in ranked if candidate.feasible] or ranked
                selected = feasible[min(len(feasible) - 1, int(uniform * len(feasible)))]
                ranked = [selected] + [candidate for candidate in ranked if candidate is not selected]
            projection_started = time.perf_counter_ns()
            if self.config.cjap_enabled:
                final, projection_trace = self.project(env, final, batch, ranked)
            else:
                projection_trace = {"selected_rank": 0 if ranked else None, "fallback": "cjap-disabled"}
                if ranked:
                    for agent, action in zip(members, ranked[0].actions):
                        final[agent] = int(action)
            cjap_ns += time.perf_counter_ns() - projection_started
            group_trace = {
                "members": list(members),
                "joint_candidate_count": len(ranked),
                "selected_joint_candidate": ranked[0].to_dict(members) if ranked else None,
                "projection": projection_trace,
            }
            if self.detailed_trace:
                group_trace["candidate_sets"] = {
                    str(agent): [
                        {"action": int(action), "sources": list(batch.sources[agent][action])}
                        for action in batch.actions[agent]
                    ]
                    for agent in members
                }
                group_trace["joint_candidates"] = [
                    candidate.to_dict(members) for candidate in ranked[:32]
                ]
            group_traces.append(group_trace)
        timings["candidate_generation"] = candidate_ns / 1_000_000.0
        timings["beam_search"] = beam_ns / 1_000_000.0
        timings["cjap"] = cjap_ns / 1_000_000.0
        timings["total_plugin"] = (time.perf_counter_ns() - started) / 1_000_000.0
        self.state.position_history.append(tuple(env.agent_positions))
        if len(self.state.position_history) > 8:
            del self.state.position_history[:-8]
        trace = {
            "config_sha256": self.config.sha256,
            "raw_actor_actions": [int(value) for value in actor_actions],
            "original_ctlr_actions": [int(value) for value in ctlr_actions],
            "interaction_graph": graph.to_dict(),
            "interaction_groups": [list(group) for group in groups],
            "triggered_groups": [list(group) for group in triggered],
            "recovery_events": recovery_events,
            "group_repairs": group_traces,
            "final_actions": [int(value) for value in final],
            "version_control": VERSION_CONTROL,
        }
        return ETCGTRDecision(
            final_actions=final,
            raw_actor_actions=list(actor_actions),
            original_ctlr_actions=list(ctlr_actions),
            trace=trace,
            timings_ms=timings,
        )

    def summary(self) -> dict[str, Any]:
        total_groups = sum(self.state.group_size_histogram.values())
        return {
            "trigger_count": self.state.trigger_count,
            "triggered_group_count": total_groups,
            "mean_group_size": (
                sum(size * count for size, count in self.state.group_size_histogram.items()) / total_groups
                if total_groups
                else 0.0
            ),
            "recovery_successes": self.state.recovery_successes,
            "recovery_failures": self.state.recovery_failures,
            "recovery_steps": self.state.recovery_steps,
            "recovery_success_rate": (
                self.state.recovery_successes
                / max(1, self.state.recovery_successes + self.state.recovery_failures)
            ),
            "exit_reasons": dict(self.state.exit_reasons),
        }
