from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, Optional, Set, Tuple


CONTACT_EVENT_TYPES = ("inter_robot", "dynamic_obstacle", "static_environment")


def model_name(collision_name: str) -> str:
    return collision_name.split("::", 1)[0]


def classify_contact_pair(collision1: str, collision2: str) -> Tuple[Optional[str], str]:
    """Return a canonical pair and reporting class for a Gazebo contact state.

    Normal wheel/base support on the ground plane and within-model self contacts
    are excluded. All other contacts involving the robot bumper are retained.
    """
    model1, model2 = model_name(collision1), model_name(collision2)
    if "ground_plane" in (model1, model2):
        return None, "excluded_ground"
    if model1 == model2:
        return None, "excluded_self"
    pair = "|".join(sorted((collision1, collision2)))
    if model1.startswith("ctrl_agv_") and model2.startswith("ctrl_agv_"):
        return pair, "inter_robot"
    if model1.startswith("dynamic_worker_") or model2.startswith("dynamic_worker_"):
        return pair, "dynamic_obstacle"
    return pair, "static_environment"


class ContactEventCounter:
    """Count debounced onsets of non-ground Gazebo collision pairs."""

    def __init__(self, debounce_s: float = 0.20):
        self.debounce_s = float(debounce_s)
        self.reset()

    def reset(self) -> None:
        self.total = 0
        self.by_type: Dict[str, int] = {name: 0 for name in CONTACT_EVENT_TYPES}
        self.pairs: Set[str] = set()
        self.last_seen: Dict[str, float] = {}
        self.events = []
        self.excluded_states = Counter({"excluded_ground": 0, "excluded_self": 0})

    def observe(self, contacts: Iterable[Tuple[str, str]], timestamp_s: float) -> None:
        current: Dict[str, str] = {}
        for collision1, collision2 in contacts:
            pair, kind = classify_contact_pair(collision1, collision2)
            if pair is None:
                self.excluded_states[kind] += 1
                continue
            current[pair] = kind
        for pair, kind in current.items():
            previous = self.last_seen.get(pair)
            if previous is None or timestamp_s - previous > self.debounce_s:
                self.total += 1
                self.by_type[kind] += 1
                self.events.append({
                    "timestamp_s": float(timestamp_s),
                    "canonical_pair": pair,
                    "contact_type": kind,
                })
            self.last_seen[pair] = timestamp_s
            self.pairs.add(pair)
