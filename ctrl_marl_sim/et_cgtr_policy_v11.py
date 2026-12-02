from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np

from .et_cgtr_core import masked_softmax
from .et_cgtr_numpy_policy import ETCGTRRosAdapter


class DeterministicETCGTRRosAdapter(ETCGTRRosAdapter):
    """v9 method semantics with deterministic masked-argmax evaluation."""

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
        probability_rows: List[Dict[str, Any]] = []
        for agent in range(self.env.n_agents):
            actor_probability = masked_softmax(raw[agent], mask[agent])
            ctlr_probability = masked_softmax(ctlr_logits[agent], mask[agent])
            actor_action = int(np.argmax(actor_probability))
            ctlr_action = int(np.argmax(ctlr_probability))
            actor_actions.append(actor_action)
            ctlr_actions.append(ctlr_action)
            probability_rows.append({
                "agent": agent, "mode": "deterministic_argmax",
                "actor_top_probability": float(actor_probability[actor_action]),
                "ctlr_top_probability": float(ctlr_probability[ctlr_action]),
            })
        if self.plugin is None:
            final = list(actor_actions)
            plugin_trace: Dict[str, Any] = {}
            plugin_timings: Dict[str, float] = {}
        else:
            decision = self.plugin.refine(
                self.env, raw, mask, actor_actions, ctlr_actions, self.evaluation_seed
            )
            final = list(decision.final_actions)
            plugin_trace = decision.trace
            plugin_timings = decision.timings_ms
        total_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        raw_targets = [self.env._apply_action(self.env.agent_positions[i], actor_actions[i])[0]
                       for i in range(self.env.n_agents)]
        final_targets = [self.env._apply_action(self.env.agent_positions[i], final[i])[0]
                         for i in range(self.env.n_agents)]
        vertex = sum(
            1 for left in range(self.env.n_agents) for right in range(left + 1, self.env.n_agents)
            if raw_targets[left] == raw_targets[right]
            and not self.env.agent_done[left] and not self.env.agent_done[right]
        )
        swap = sum(
            1 for left in range(self.env.n_agents) for right in range(left + 1, self.env.n_agents)
            if raw_targets[left] == self.env.agent_positions[right]
            and raw_targets[right] == self.env.agent_positions[left]
            and raw_targets[left] != raw_targets[right]
        )
        self.last_diagnostics = {
            "method_id": self.method_id,
            "evaluation_mode": "deterministic_argmax",
            "raw_actor_actions": actor_actions,
            "original_ctlr_actions": ctlr_actions,
            "final_actions": final,
            "raw_targets": raw_targets,
            "final_targets": final_targets,
            "action_mask": mask.astype(int).tolist() if capture_trace else [],
            "raw_actor_logits": raw.tolist() if capture_trace else [],
            "deterministic_probabilities": probability_rows if capture_trace else [],
            "plugin": plugin_trace,
            "latency_ms": {"actor": actor_ms, **plugin_timings, "total": total_ms},
            "vertex_conflicts": vertex,
            "swap_conflicts": swap,
            "action_flips": sum(int(left != right) for left, right in zip(actor_actions, final)),
            "config_sha256": self.et_config.sha256 if self.et_config else "M2_NO_PLUGIN",
        }
        self.env.advance()
        return final, self.last_diagnostics
