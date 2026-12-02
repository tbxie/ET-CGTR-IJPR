from __future__ import annotations

import itertools
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from common import ROOT, ROS_ASSETS, ROS_SOURCE, read_json
from resolver import TransitionInvariantError, resolve_joint

sys.path.insert(0, str(ROS_SOURCE))
from ctrl_marl_sim.et_cgtr_core import ETCGTRConfig, ETCGTRPlugin, JointCandidate, _joint_conflicts, masked_softmax
from ctrl_marl_sim.et_cgtr_numpy_policy import NumpyActor, config_for_method
from ctrl_marl_sim.et_cgtr_policy_v11 import DeterministicETCGTRRosAdapter


@dataclass(frozen=True)
class RevisionConfig(ETCGTRConfig):
    @property
    def sha256(self):
        # Original diagnostic hook. Here its value is an opaque, human-readable
        # revision configuration ID and is emitted under that name only.
        return self.config_id


@lru_cache(maxsize=1)
def frozen_config():
    payload = read_json(ROS_ASSETS/'FROZEN_BEST_CONFIG.json')
    payload.pop('config_sha256',None)
    return RevisionConfig(**payload)


@lru_cache(maxsize=40)
def actor_from(path: Path):
    return NumpyActor(path)


NATIVE = {'M2','M9','M11','M12','M16'}
SENSITIVITY = {
    'SENS_H1': ('M9',{'horizon':1}), 'SENS_H3': ('M9',{'horizon':3}),
    'SENS_K3': ('M9',{'candidate_k':3}), 'SENS_K4': ('M9',{'candidate_k':4}),
    'SENS_CAP2': ('M9',{'max_group_size':2}), 'SENS_CAP6': ('M9',{'max_group_size':6}),
    'SENS_BEAM16': ('M9',{'beam_width':16}), 'SENS_BEAM32': ('M9',{'beam_width':32}),
    'SENS_CJAP16': ('M11',{'backtrack_budget':16}), 'SENS_CJAP64': ('M11',{'backtrack_budget':64}),
}
SWAPS = {'LEX_SWAP_1_2':(0,1),'LEX_SWAP_2_3_INERT':(1,2),'LEX_SWAP_2_4_ACTIVE':(1,3)}
FACTORIAL = {'FACT_INDEPENDENT_H1':(True,1),'FACT_INDEPENDENT_H2':(True,2),
             'FACT_JOINT_H1':(False,1),'FACT_JOINT_H2':(False,2)}
BUDGET = {'BUDGET_INDEPENDENT_H2','BUDGET_JOINT_H2','BUDGET_SHIELD_H2'}
RANK_LIMIT = 8


@lru_cache(maxsize=1)
def selected_method():
    return read_json(ROOT/'assets/configs/LOCKED_METHOD_CONFIGS.json')['selected_definition']


def method_settings(method):
    if method in {'M9-Tuned','M9-ExecRank'}:
        return selected_method()
    if method in {'M9-K3','M9-K4','ExecRank-K3','ExecRank-K4'}:
        return dict(candidate_k=int(method[-1]),exec_rank=method.startswith('ExecRank'))
    if method in {'M9-h1','M9-h3'}:
        return dict(horizon=int(method[-1]))
    return {}


class MeasuredPlugin(ETCGTRPlugin):
    def __init__(self, cfg, method, exec_rank=False):
        super().__init__(cfg)
        self.revision_method = method
        self.detailed_trace = False
        self.members_pre_split = []
        self.joined_groups = []
        self.profiling = {}
        self.oracle = []
        self.factorial_anchors = []
        self.exec_rank = exec_rank
        self.pruned_snapshot_taken = False

    def refine(self, env, raw_logits, action_mask, actor_actions, ctlr_actions, evaluation_seed):
        self.profiling = dict(full_candidate_evaluations=0, prefix_hard_checks=0, scoring_ns=0,
                              budget_exhausted_groups=0, budget_limited_groups=0, prefix_pruned=0,
                              beam_groups=0, beam_pruned_groups=0, graph_pairs=0, exec_rank_previews=0,
                              exec_rank_propagated=0, local_edge_tests=0, pibt_nodes=0, pibt_fallback=0)
        self.oracle = []
        self.factorial_anchors = []
        self.batches = {}
        self.prune_event = None
        self.profiling['graph_pairs'] = math.comb(sum(not done for done in env.agent_done),2)
        result = super().refine(env,raw_logits,action_mask,actor_actions,ctlr_actions,evaluation_seed)
        result.trace.pop('config_sha256',None)
        result.trace['configuration_id'] = self.config.config_id
        result.trace['component_sizes_before_split'] = self.members_pre_split
        result.trace['postsplit_group_sizes'] = [len(g) for g in self.joined_groups]
        result.trace['compute_counts'] = {name:count for name,count in self.profiling.items() if name!='scoring_ns'}
        result.trace['same_domain_oracles'] = self.oracle
        if self.revision_method.startswith(('FACT_INDEPENDENT','BUDGET_INDEPENDENT')) or self.revision_method=='PIBT-Matched':
            for group in result.trace['group_repairs']:
                candidate = group['selected_joint_candidate']
                group['selected_joint_candidate'] = {'actions':candidate['actions'],
                                                     'joint_score':'NOT_EVALUATED_BY_INDEPENDENT_OR_PIBT_CHOICES'}
        if env.step_count < 3:
            result.trace['candidate_contract_anchors'] = self.factorial_anchors
        result.timings_ms['ranking_evaluations'] = self.profiling['scoring_ns']/1e6
        oracle_ms = sum(row['oracle_search_ms'] for row in self.oracle)
        result.timings_ms['auditing_oracle'] = oracle_ms
        result.timings_ms['beam_search'] = max(0.0,result.timings_ms['beam_search']-oracle_ms)
        return result

    def candidate_batch(self,env,raw_logits,mask,actor_actions,ctlr_actions,members):
        batch = super().candidate_batch(env,raw_logits,mask,actor_actions,ctlr_actions,members)
        self.batches[tuple(members)] = batch
        return batch

    def interaction_groups(self, graph, env):
        self.members_pre_split = [len(member) for member in graph.components(
            i for i in range(env.n_agents) if not env.agent_done[i])]
        self.joined_groups = super().interaction_groups(graph,env)
        return self.joined_groups

    def evaluate_joint(self, env, batch, base_actions, joint_actions):
        started = time.perf_counter_ns()
        rank = super().evaluate_joint(env,batch,base_actions,joint_actions)
        self.profiling['full_candidate_evaluations'] += 1
        if self.exec_rank:
            proposal = list(base_actions)
            for i,action in zip(batch.members,joint_actions):
                proposal[i] = action
            result = resolve_joint(env,env.agent_positions,[not d for d in env.agent_done],proposal)
            progress = [env._manhattan(env.agent_positions[i],env.agent_goals[i])-
                        env._manhattan(result.positions[i],env.agent_goals[i]) for i in batch.members]
            prevented = sum(proposal[i]!=result.actions[i] for i in batch.members)
            self.profiling['exec_rank_previews'] += 1
            self.profiling['exec_rank_propagated'] += len(result.propagation)
            rank = replace(rank,vector=(*rank.vector[:2],float(prevented),-float(min(progress)),
                                       -float(sum(progress)),*rank.vector[2:]))
        if self.revision_method in SWAPS:
            vector = list(rank.vector)
            left,right = SWAPS[self.revision_method]
            vector[left],vector[right] = vector[right],vector[left]
            rank = replace(rank,vector=tuple(vector))
        self.profiling['scoring_ns'] += time.perf_counter_ns()-started
        return rank

    def native_search(self, env, batch, base_actions):
        pruned = 0
        if len(batch.members)>=4:
            self.profiling['beam_groups'] += 1
            prefixes = 1
            for member in batch.members:
                expanded = prefixes*len(batch.actions[member])
                self.profiling['prefix_hard_checks'] += expanded
                prefixes = min(expanded,self.config.beam_width)
                pruned += expanded-prefixes
        self.profiling['prefix_pruned'] += pruned
        self.profiling['beam_pruned_groups'] += int(pruned>0)
        result = super().search_joint(env,batch,base_actions)
        if pruned and len(batch.members)==4 and not self.pruned_snapshot_taken and self.revision_method in {
                'M9','M9-Native','M9-K3','M9-K4','M9-Tuned'}:
            self.prune_event = (batch,tuple(base_actions),result[0],pruned)
            self.pruned_snapshot_taken = True
        return result

    def search_joint(self, env, batch, base_actions):
        name = self.revision_method
        pools = [batch.actions[member] for member in batch.members]
        anchor = tuple(int(base_actions[member]) for member in batch.members)
        if name=='PIBT-Matched':
            actions,counts = restricted_pibt(env,batch,base_actions)
            for key,value in counts.items():
                self.profiling[key] += value
            return [JointCandidate(actions,(),0,0,0,0,0,False)]
        if name in FACTORIAL or name in BUDGET:
            # Both factor levels receive the very same pools, clipping rule,
            # base vector and comparator. One member may move at a time during
            # independent evaluation; its winning action is committed together
            # with the other independent winners for this group.
            if env.step_count<3:
                self.factorial_anchors.append(dict(members=list(batch.members),candidate_pools=[list(p) for p in pools],
                                                   raw_anchor=list(anchor),h=self.config.horizon))
            indep = name.startswith(('FACT_INDEPENDENT','BUDGET_INDEPENDENT'))
            if indep:
                assert all(a in pool for a,pool in zip(anchor,pools))
                cached = {anchor:self.evaluate_joint(env,batch,base_actions,anchor)}
                winners = []
                exhausted = False
                for member,pool in enumerate(pools):
                    tested = [cached[anchor]]
                    for action in pool:
                        combo = anchor[:member]+(action,)+anchor[member+1:]
                        if combo not in cached:
                            if name in BUDGET and len(cached)>=RANK_LIMIT:
                                exhausted = True
                                continue
                            cached[combo] = self.evaluate_joint(env,batch,base_actions,combo)
                        tested.append(cached[combo])
                    winner = min(tested,key=lambda r:(r.vector,r.actions))
                    winners.append(winner.actions[member])
                # Export a combined neutral metadata vector without scoring an
                # additional joint candidate or using it to change the action.
                if name in BUDGET:
                    assert len(cached)<=RANK_LIMIT
                    self.profiling['budget_limited_groups'] += 1
                    self.profiling['budget_exhausted_groups'] += int(exhausted)
                return [replace(next(iter(cached.values())),actions=tuple(winners))]
            if name in BUDGET:
                combinations = list(itertools.islice(itertools.product(*pools),RANK_LIMIT))
                assert len(combinations)<=RANK_LIMIT
                self.profiling['budget_limited_groups'] += 1
                self.profiling['budget_exhausted_groups'] += int(math.prod(map(len,pools))>RANK_LIMIT)
                ranks = [self.evaluate_joint(env,batch,base_actions,actions) for actions in combinations]
                if name=='BUDGET_SHIELD_H2':
                    return sorted(ranks,key=lambda rank:(rank.hard_conflicts,
                                  sum(l!=r for l,r in zip(rank.actions,anchor)),rank.vector[4],rank.actions))
                return sorted(ranks,key=lambda rank:(rank.vector,rank.actions))
            # Full product for both h values. Any complexity difference in the
            # factorial comes only from the two varied factors, not a beam.
            ranks = [self.evaluate_joint(env,batch,base_actions,combo) for combo in itertools.product(*pools)]
            return sorted(ranks,key=lambda rank:(rank.vector,rank.actions))

        ranked = self.native_search(env,batch,base_actions)
        if name=='ORACLE_SAME_DOMAIN' and env.step_count<12 and len(batch.members)<=4 and ranked:
            started = time.perf_counter_ns()
            exact = [super(MeasuredPlugin,self).evaluate_joint(env,batch,base_actions,combo)
                     for combo in itertools.product(*pools)]
            best = min(exact,key=lambda r:(r.vector,r.actions))
            self.oracle.append(dict(group=list(batch.members),exact_evaluations=len(exact),
                                    approximate_evaluations=len(ranked),oracle_search_ms=(time.perf_counter_ns()-started)/1e6,
                                    same_action=int(best.actions==ranked[0].actions),
                                    same_vector=int(best.vector==ranked[0].vector),
                                    exact_vector=list(best.vector),approximate_vector=list(ranked[0].vector),
                                    exact_actions=list(best.actions),approximate_actions=list(ranked[0].actions)))
        return ranked


def local_pibt(env, diagnostic):
    """One-step actor-interface PIBT adaptation, no global distance table.

    Priority inheritance recurses only into the current occupant of a target.
    Backtracking undoes tentative reservations. Standard PIBT's goal-distance
    and graph completeness assumptions do not transfer to this variant.
    """
    active = {i for i in range(env.n_agents) if not env.agent_done[i]}
    current = env.agent_positions
    occupant = {position:i for i,position in enumerate(current)}
    raw = diagnostic['raw_actor_actions']
    mask = diagnostic['action_mask']
    logits = diagnostic['raw_actor_logits']
    slots = {}
    actions = {}
    tested = 0
    nodes = 0
    for i in range(env.n_agents):
        if i not in active:
            slots[current[i]] = i
            actions[i] = 0

    def choose(agent):
        nonlocal tested,nodes
        nodes += 1
        ranked = sorted((index for index,valid in enumerate(mask[agent]) if valid),
                        key=lambda index:(index!=raw[agent], -logits[agent][index], index))
        for action in ranked:
            tested += 1
            cell,invalid,_ = env._apply_action(current[agent],action)
            if invalid or cell in slots:
                continue
            other = occupant.get(cell)
            if other is not None and other!=agent and other in actions and slots.get(current[agent])==other:
                continue
            saved_actions,saved_slots = dict(actions),dict(slots)
            slots[cell] = agent
            actions[agent] = action
            if other is None or other in actions or choose(other):
                return True
            actions.clear()
            actions.update(saved_actions)
            slots.clear()
            slots.update(saved_slots)
        return False

    fallbacks = 0
    for i in sorted(active,key=lambda agent:(-env.agent_priority[agent],agent)):
        if i not in actions and not choose(i):
            fallbacks += 1
            if current[i] in slots:
                raise TransitionInvariantError(f'LOCAL_PIBT fallback would overwrite reservation of {current[i]}')
            actions[i] = 0
            slots[current[i]] = i
    return [actions[i] for i in range(env.n_agents)], tested,nodes,fallbacks


def restricted_pibt(env,batch,base_actions):
    members = set(batch.members)
    current = env.agent_positions
    occupant = {cell:i for i,cell in enumerate(current)}
    fixed_targets = {i:env._apply_action(current[i],base_actions[i])[0] if not env.agent_done[i] else current[i]
                     for i in range(env.n_agents) if i not in members}
    slots = set(fixed_targets.values())
    reserved = dict(fixed_targets)
    chosen = {}
    checks = nodes = 0

    def place(agent):
        nonlocal checks,nodes
        nodes += 1
        ordered = sorted(batch.actions[agent],key=lambda action:(action!=base_actions[agent],
                         -batch.actor_probabilities[agent,action],action))
        for action in ordered:
            checks += 1
            target,invalid,_ = env._apply_action(current[agent],action)
            other = occupant.get(target)
            if invalid or target in slots or (other!=agent and reserved.get(other)==current[agent]):
                continue
            slots.add(target)
            reserved[agent] = target
            chosen[agent] = action
            if other is None or other in reserved or place(other):
                return True
            del chosen[agent]
            del reserved[agent]
            slots.remove(target)
        return False

    for agent in sorted(members,key=lambda i:(-env.agent_priority[i],i)):
        if agent not in chosen and not place(agent):
            fallback = tuple(base_actions[i] for i in batch.members)
            assert all(a in batch.actions[i] for i,a in zip(batch.members,fallback))
            return fallback,dict(local_edge_tests=checks,pibt_nodes=nodes,pibt_fallback=1)
    return tuple(chosen[i] for i in batch.members),dict(local_edge_tests=checks,pibt_nodes=nodes,pibt_fallback=0)


class RevisionAdapter(DeterministicETCGTRRosAdapter):
    def __init__(self, actor, scenario, method, eval_seed):
        native_id = method if method in NATIVE else 'M9'
        if method=='LOCAL_PIBT':
            native_id = 'M2'
        if method in SENSITIVITY:
            native_id = SENSITIVITY[method][0]
        super().__init__(actor,scenario,native_id,frozen_config(),eval_seed)
        self.method_id = method
        self.capture_candidates = False
        settings = dict(method_settings(method))
        execution_scoring = settings.pop('exec_rank',False)
        if method in SENSITIVITY:
            self.et_config = replace(self.et_config,config_id=method,**SENSITIVITY[method][1])
        elif method in FACTORIAL:
            self.et_config = replace(self.et_config,config_id=method,horizon=FACTORIAL[method][1])
        elif method=='M6':
            self.et_config = replace(frozen_config(),config_id='M6-individual-CTLR-CJAP',trigger_enabled=False,
                                     group_repair_enabled=False,cjap_enabled=True)
        elif method not in NATIVE and self.et_config is not None:
            self.et_config = replace(self.et_config,config_id=method,**settings)
        self.plugin = MeasuredPlugin(self.et_config,method,execution_scoring) if self.et_config is not None else None

    def decide(self,capture_trace=False):
        env = self.env
        started = time.perf_counter_ns()
        obs = np.stack([env.observation(i) for i in range(env.n_agents)])
        logits = self.actor(obs).astype(np.float64)
        mask = env.action_mask()
        actor_ms = (time.perf_counter_ns()-started)/1e6
        _,bias = env.ctlr_bias(mask)
        ctlr_logits = logits+bias
        raw = [int(np.argmax(masked_softmax(logits[i],mask[i]))) for i in range(env.n_agents)]
        ctlr = [int(np.argmax(masked_softmax(ctlr_logits[i],mask[i]))) for i in range(env.n_agents)]
        trace = {}
        timings = {}
        action = list(raw)
        if self.method_id=='LOCAL_PIBT':
            t0 = time.perf_counter_ns()
            action,tests,nodes,fallbacks = local_pibt(env,dict(raw_actor_actions=raw,action_mask=mask,raw_actor_logits=logits))
            timings['local_pibt'] = (time.perf_counter_ns()-t0)/1e6
            trace = {'compute_counts':{'local_edge_tests':tests,'pibt_nodes':nodes,'pibt_fallback':fallbacks}}
        elif self.plugin is not None:
            decision = self.plugin.refine(env,logits,mask,ctlr if self.method_id=='M6' else raw,ctlr,self.evaluation_seed)
            action,trace,timings = list(decision.final_actions),decision.trace,decision.timings_ms
        total = (time.perf_counter_ns()-started)/1e6-timings.get('auditing_oracle',0)

        if self.plugin is not None:
            if self.capture_candidates:
                trace['candidate_details'] = self.candidate_details(trace,raw,action)
            if self.plugin.prune_event is not None:
                trace['pruned_snapshot'] = self.pruned_snapshot()
        targets = [env._apply_action(p,a)[0] for p,a in zip(env.agent_positions,raw)]
        vertex = swap = 0
        for left,right in itertools.combinations(range(env.n_agents),2):
            vertex += int(targets[left]==targets[right] and not env.agent_done[left] and not env.agent_done[right])
            swap += int(targets[left]==env.agent_positions[right] and targets[right]==env.agent_positions[left]
                        and targets[left]!=targets[right])
        diagnostics = dict(method_id=self.method_id,evaluation_mode='deterministic_argmax',raw_actor_actions=raw,
                    original_ctlr_actions=ctlr,final_actions=action,raw_targets=targets,plugin=trace,
                    configuration_id=self.et_config.config_id if self.et_config is not None else self.method_id,
                    latency_ms=dict(actor=actor_ms,**timings,total=max(0.0,total)),
                    vertex_conflicts=vertex,swap_conflicts=swap,action_flips=sum(a!=b for a,b in zip(raw,action)),
                    action_mask=mask.astype(int).tolist() if capture_trace else [],
                    raw_actor_logits=logits.tolist() if capture_trace else [])
        self.last_diagnostics = diagnostics
        env.advance()
        return action,diagnostics

    def candidate_details(self,trace,raw,final):
        output = []
        for group in trace.get('group_repairs',[]):
            members = tuple(group['members'])
            batch = self.plugin.batches[members]
            proposal = (group.get('selected_joint_candidate') or {}).get('actions',{})
            output.append(dict(members=members,pools=[batch.actions[i] for i in members],
                               source_tags=[[batch.sources[i][a] for a in batch.actions[i]] for i in members],
                               raw=[raw[i] for i in members],group_choices=[proposal.get(str(i)) for i in members],
                               submitted=[final[i] for i in members]))
        return output

    def pruned_snapshot(self):
        batch,base,rank,pruned = self.plugin.prune_event
        env = self.env
        return dict(map_size=env.map_size,static_obstacles=sorted(env.static_obstacles),
                    positions=tuple(env.agent_positions),goals=tuple(env.agent_goals),done=tuple(env.agent_done),
                    wait=tuple(env.agent_wait_steps),
                    step=env.step_count,dynamic_now=sorted(env.dynamic_obstacles),
                    future_dynamic=[env.manifest.dynamic_at(env.step_count+i) for i in (1,2,3)],
                    members=batch.members,pools=[batch.actions[i] for i in batch.members],
                    probs=batch.actor_probabilities.tolist(),base=base,rank_actions=rank.actions,rank_vector=rank.vector,
                    candidate_k=self.et_config.candidate_k,beam=self.et_config.beam_width,pruned=pruned)


def conflict_counts(positions, targets, active, group_for):
    names = ('inside_group','cross_groups','group_to_unchanged','unchanged_to_unchanged')
    counts = {f'{kind}_{scope}':0 for scope in names for kind in ('checked','vertex','swap')}
    for left,right in itertools.combinations(range(len(positions)),2):
        if not (active[left] or active[right]):
            continue
        l,r = group_for.get(left),group_for.get(right)
        if l is None and r is None:
            scope = names[3]
        elif l is None or r is None:
            scope = names[2]
        else:
            scope = names[0] if l==r else names[1]
        counts[f'checked_{scope}'] += 1
        if targets[left]==targets[right] and (targets[left]!=positions[left] or targets[right]!=positions[right]):
            counts[f'vertex_{scope}'] += 1
        if targets[left]==positions[right] and targets[right]==positions[left] and positions[left]!=positions[right]:
            counts[f'swap_{scope}'] += 1
    return counts


def telemetry(env, positions, active, proposed, executed_positions, diag):
    plugin = diag.get('plugin',{})
    repairs = plugin.get('group_repairs',[])
    groups = {agent:idx for idx,row in enumerate(repairs) for agent in row['members']}
    raw = diag['raw_actor_actions']
    after_choice = list(raw)
    for group in repairs:
        candidate = group.get('selected_joint_candidate') or {}
        for idx, action in candidate.get('actions',{}).items():
            after_choice[int(idx)] = action
    stages = {'raw_proposal':raw,'group_choice':after_choice,'submitted':proposed}
    result = {}
    for stage,actions in stages.items():
        cells = [env._apply_action(start,int(actions[i]))[0] if active[i] else start
                 for i,start in enumerate(positions)]
        counts = conflict_counts(positions,cells,active,groups)
        result.update({f'{stage}_{key}':v for key,v in counts.items()})
    counts = conflict_counts(positions,executed_positions,active,groups)
    result.update({f'executed_{key}':v for key,v in counts.items()})
    result['realized_overlap_pairs'] = sum(executed_positions[l]==executed_positions[r]
                                          and (active[l] or active[r])
                                          for l,r in itertools.combinations(range(len(positions)),2))
    result['component_sizes_before_split'] = plugin.get('component_sizes_before_split',[])
    result['postsplit_group_sizes'] = plugin.get('postsplit_group_sizes',[])
    result['unchanged_agents'] = [i for i in range(len(positions)) if raw[i]==proposed[i]]
    result['fallback_reasons'] = [rec['projection'].get('fallback','') for rec in repairs if rec.get('projection')]
    result['projection_branch_tests'] = sum(rec.get('projection',{}).get('backtrack_count',0) for rec in repairs)
    return result
