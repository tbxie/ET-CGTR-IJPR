from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass


class TransitionInvariantError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Transition:
    positions: tuple
    actions: tuple
    proposed_targets: tuple
    initial_rejected: tuple
    initial_reasons: tuple
    vertex_pairs: tuple
    swap_pairs: tuple
    propagation: tuple
    elapsed_ms: float

    def log(self, groups):
        membership = {agent: group for group, members in enumerate(groups) for agent in members}
        return dict(selector_targets=self.proposed_targets, initial_rejected=self.initial_rejected,
                    initial_rejection_reasons=self.initial_reasons, selector_vertex_pairs=self.vertex_pairs,
                    selector_swap_pairs=self.swap_pairs, propagation=[dict(agent=i, blocker=j, round=level,
                    pair_class=dependency_class(i,j,membership)) for i,j,level in self.propagation],
                    commit_ms=self.elapsed_ms)


def dependency_class(left,right,membership):
    a,b = membership.get(left),membership.get(right)
    if a is None and b is None:
        return 'outside_groups'
    if a is None or b is None:
        return 'group_and_outside'
    return 'within_group' if a==b else 'across_groups'


def resolve_joint(env, positions, active, selected):
    """Close the original joint rejection set before committing any move."""
    started = time.perf_counter_ns()
    starts = tuple(tuple(cell) for cell in positions)
    enabled = tuple(bool(flag) for flag in active)
    actions = tuple(int(action) for action in selected)
    n = len(starts)
    if len(enabled)!=n or len(actions)!=n or n!=env.n_agents:
        raise TransitionInvariantError(f'vector length mismatch for {n} pre-state vehicle cells')
    source_owner = {cell:i for i,cell in enumerate(starts)}
    if len(source_owner)!=n or any(not _valid_cell(env,cell) for cell in starts):
        raise TransitionInvariantError(f'illegal pre-state cells {starts!r}')

    # The existing geometry routine is authoritative for bounds, corners and
    # the currently installed dynamic target mask. Parked cells still occupy.
    targets = list(starts)
    reasons = [[] for _ in starts]
    for i,(start,is_active,action) in enumerate(zip(starts,enabled,actions)):
        if not is_active:
            continue
        if not 0<=action<env.action_size:
            reasons[i].append('invalid:action_index')
            continue
        target,invalid,reason = env._apply_action(start,action)
        targets[i] = tuple(target)
        if invalid:
            reasons[i].append(f'invalid:{reason}')

    vertex_pairs = []
    swap_pairs = []
    vertex_agents = set()
    swap_agents = set()
    for left,right in itertools.combinations(range(n),2):
        if not (enabled[left] or enabled[right]):
            continue
        if targets[left]==targets[right] and (targets[left]!=starts[left] or targets[right]!=starts[right]):
            vertex_pairs.append((left,right))
            vertex_agents.update((left,right))
        if targets[left]==starts[right] and targets[right]==starts[left]:
            swap_pairs.append((left,right))
            swap_agents.update((left,right))
    for i in vertex_agents:
        reasons[i].append('vertex')
    for i in swap_agents:
        reasons[i].append('swap')
    initial = tuple(i for i,why in enumerate(reasons) if why)

    moving = {i for i in range(n) if enabled[i] and targets[i]!=starts[i] and not reasons[i]}
    arrivals = {targets[i]:i for i in moving}
    held = deque((i,0) for i in range(n) if i not in moving)
    propagated = []
    while held:
        blocker,depth = held.popleft()
        follower = arrivals.get(starts[blocker])
        if follower in moving:
            moving.remove(follower)
            propagated.append((follower,blocker,depth+1))
            held.append((follower,depth+1))

    ends = tuple(targets[i] if i in moving else start for i,start in enumerate(starts))
    realized = tuple(actions[i] if i in moving else env.STAY for i in range(n))
    if len(set(ends))!=n or any(not _valid_cell(env,cell) for cell in ends):
        raise TransitionInvariantError(f'illegal post-state {ends!r} from {starts!r}, proposals {actions!r}')
    for i in moving:
        occupant = source_owner.get(ends[i])
        if occupant is not None and ends[occupant]==starts[i]:
            raise TransitionInvariantError(f'head-on swap committed by agents {(i,occupant)!r}')
    return Transition(ends,realized,tuple(targets),initial,tuple(tuple(why) for why in reasons),
                      tuple(vertex_pairs),tuple(swap_pairs),tuple(propagated),(time.perf_counter_ns()-started)/1e6)


def _valid_cell(env,cell):
    return (len(cell)==2 and 0<=cell[0]<env.map_size and 0<=cell[1]<env.map_size
            and cell not in env.static_obstacles)
