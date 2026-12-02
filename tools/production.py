from __future__ import annotations

import math
import re
import types
from functools import lru_cache

import numpy as np

from common import ROOT, STAT_SEED, local_path
from methods import RevisionAdapter, telemetry
from resolver import resolve_joint


R8_SCRIPT = ROOT/'source/r8_production_method_runner_reference.py'


def corrected_transition(episode, selected):
    picking_or_moving = [task is not None for task in episode.agv_task]
    result = resolve_joint(episode.adapter.env,episode.positions,picking_or_moving,selected)
    episode.last_transition = result
    return (list(result.positions),list(result.actions),int(bool(result.vertex_pairs)),int(bool(result.swap_pairs)),
            len(result.initial_rejected)+len(result.propagation))


def keep_jobs(episode):
    if episode.unit.get('workload')!='half_natural_jobs':
        return
    jobs = sorted({r['job_id'] for r in episode.requests},key=runtime().natural_job_key)
    allowed = set(jobs[:(len(jobs)+1)//2])
    episode.operations = [r for r in episode.operations if r['job_id'] in allowed]
    episode.requests = [r for r in episode.requests if r['job_id'] in allowed]


def edge_interval(episode, positions, actions):
    moving = [(i,before,after) for i,(before,after,action) in enumerate(zip(episode.positions,positions,actions))
              if action and before!=after and episode.agv_task[i] is not None]
    if not moving:
        return episode.stay_step_u_b, []
    if episode.unit.get('suite')!='E3':
        return episode.move_step_u_b, []
    cv = float(episode.unit['disturbance_cv'])
    if not hasattr(episode, 'edge_visits'):
        episode.edge_visits = {}
    samples = []
    for agent,before,after in moving:
        task = episode.agv_task[agent]
        key = (episode.instance_id,episode.map_id,task['request']['transport_request_id'],task['leg'],before,after)
        visit = episode.edge_visits.get(key,0)+1
        episode.edge_visits[key] = visit
        # The underscore-free byte encoding plus delimiters and explicit visit
        # counter defines the stream without method or chronological draw order.
        label = '|'.join(str(value) for value in key)
        generator = np.random.default_rng(np.random.SeedSequence([STAT_SEED,visit,*label.encode('utf-8')]))
        z = float(generator.standard_normal())
        variance = math.log1p(cv*cv)
        factor = math.exp(-variance/2+math.sqrt(variance)*z)
        samples.append(dict(agent=agent,edge_event_key=label,visit=visit,normal_draw=z,factor=factor))
    return episode.move_step_u_b*max(row['factor'] for row in samples),samples


def extra_trace(episode, chosen, executed, next_positions, diag, dt, edge_draws, censored):
    active = [task is not None for task in episode.agv_task]
    row = telemetry(episode.adapter.env,episode.positions,active,chosen,next_positions,diag)
    resolution = episode.last_transition
    groups = [group['members'] for group in diag.get('plugin',{}).get('group_repairs',[])]
    row.update(resolution.log(groups))
    episode.discrete_realized_collision += row['realized_overlap_pairs']
    plugin = diag.get('plugin',{})
    row.update(dict(configuration_id=diag['configuration_id'],decision_latency=diag['latency_ms'],
                    compute_counts=plugin.get('compute_counts',{}),
                    same_domain_oracles=plugin.get('same_domain_oracles',[]),
                    candidate_contract_anchors=plugin.get('candidate_contract_anchors',[]),
                    edge_time_samples=edge_draws,edge_interval_u_b=dt,horizon_censored_move=int(censored),
                    realized_agents_moved=sum(a!=b for a,b in zip(episode.positions,next_positions)),
                    observation_to_commit_ms=diag['latency_ms']['total']+resolution.elapsed_ms))
    for key in ('candidate_details','pruned_snapshot'):
        if plugin.get(key):
            row[key] = plugin[key]
    return row


@lru_cache(maxsize=1)
def runtime():
    # Use the archived runner verbatim except for declared interface seams.
    # Each seam checks that its source anchor exists exactly once.
    original = R8_SCRIPT.read_text(encoding='utf-8-sig')
    source = original.split('\ndef failure_record(',1)[0]

    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise RuntimeError(f'R8 port source drift: {old[:100]!r}')
        source = source.replace(old,new,1)

    edit('import hashlib\n','')
    edit('BASE = Path(__file__).resolve().parents[1]\nPRODUCTION = BASE / "assets" / "production"\nV2 = BASE / "assets"',
         'from common import ROOT as BASE, ROS as V2, R8_PRODUCTION as PRODUCTION')
    for function in ('sha256','stable_hash'):
        source,n = re.subn(r'\ndef '+function+r'\([^\n]+\n(?:    [^\n]*\n)+','\n',source,count=1)
        if n!=1:
            raise RuntimeError(f'R8 provenance function unresolved: {function}')
    edit('''        weight_path = Path(unit["checkpoint_path"])
        if sha256(weight_path) != unit["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch: {weight_path}")
        self.actor = load_actor(weight_path)
        self.adapter = DeterministicETCGTRRosAdapter(
            self.actor, self.scenario, self.method, load_config(), self.evaluation_seed
        )''','''        weight_path = local_path(unit["checkpoint_path"])
        if not weight_path.is_file():
            raise FileNotFoundError(weight_path)
        self.actor = load_actor(weight_path)
        self.adapter = RevisionAdapter(self.actor, self.scenario, self.method, self.evaluation_seed)''')
    edit('''        if not self.operations or not self.requests:
            raise RuntimeError(f"nominal production input missing for {self.instance_id}")''',
         '''        keep_jobs(self)
        if not self.operations or not self.requests:
            raise RuntimeError(f"nominal production input missing for {self.instance_id}")''')
    edit('''        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()''',
         '''        return json.dumps(payload, sort_keys=True, separators=(",", ":"))''')
    start = source.index('    def resolve_transition(')
    finish = source.index('\n    def policy_step(',start)
    source = source[:start]+'''    def resolve_transition(self, selected, raw):
        return corrected_transition(self, selected)
'''+source[finish:]
    edit('''        next_positions, executed, vertex, swap, rejected = self.resolve_transition(selected, raw)
        self.attempt_vertex''',
         '''        next_positions, executed, vertex, swap, rejected = self.resolve_transition(selected, raw)
        dt, edge_draws = edge_interval(self, next_positions, executed)
        censored = self.unit.get("suite") == "E3" and any(executed) and self.time_u_b + dt > self.horizon + 1e-9
        if censored:
            next_positions = list(self.positions)
            executed = [0] * len(executed)
        self.attempt_vertex''')
    edit('''            "config_sha256": diagnostics.get("config_sha256", ""),''',
         '''            **extra_trace(self, selected, executed, next_positions, diagnostics, dt, edge_draws, censored),''')
    edit('''        joint_has_move = any(action != 0 for index, action in enumerate(executed) if self.agv_task[index] is not None)
        dt = self.move_step_u_b if joint_has_move else self.stay_step_u_b
        self.integrate_to''', '''        self.integrate_to''')
    edit('''            "checkpoint_sha256": self.unit["checkpoint_sha256"],
            "config_sha256": self.unit["config_sha256"],
            "manifest_sha256": self.unit["manifest_sha256"],''',
         '''            "checkpoint_id": self.unit["checkpoint_id"],
            "configuration_id": self.adapter.et_config.config_id if self.adapter.et_config else self.method,''')
    edit('"schema": "ETCGTRProductionCouplingR8HeldoutEpisodeV1"', '"schema": "IJPR_R1B_CorrectedProductionEpisode_1"')
    edit('"R8_EVENT_CONSISTENT_FROZEN_CHECKPOINT_DISCRETE_CLOSED_LOOP_PHYSICALLY_ANCHORED_BY_R7_EXACT_EDGE_TIMING"',
         '"R1B_CORRECTED_ON_R8_EVENT_ENGINE__DISCRETE_UB_NOT_PHYSICAL_TIME"')
    if 'hashlib' in source or 'sha256(weight_path)' in source:
        raise RuntimeError('R8 port still includes an active hashing path')
    module = types.ModuleType('r1b_ported_r8')
    module.__file__ = str(R8_SCRIPT)
    module.__dict__.update(RevisionAdapter=RevisionAdapter,keep_jobs=keep_jobs,local_path=local_path,
                           edge_interval=edge_interval,extra_trace=extra_trace,corrected_transition=corrected_transition)
    exec(compile(source,str(R8_SCRIPT),'exec'),module.__dict__)
    return module


def run_production(unit,out):
    sim = runtime().ProductionEpisode(unit,out)
    sim.adapter.capture_candidates = unit['stage']=='dev' or unit['panel'].startswith('C2')
    result,events,steps = sim.run()
    result['CFC_complete_all_jobs_without_discrete_overlap'] = int(
        result['production_completion_by_H2'] and result['discrete_realized_collision_count']==0)
    result['production_complete_under_long_protocol'] = result['production_completion_by_H2']
    result['original_H2_u_b'] = unit.get('original_H2_u_b') or result['H2_u_b']
    result['material_delivery_reference'] = 'unconstrained_nominal_planned_arrival_u_b; signed deviation'
    return result,events,steps,[]
