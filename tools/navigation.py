from __future__ import annotations

import json
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np

from common import CASE, ROOT, local_path, read_json
from methods import RevisionAdapter, actor_from, telemetry
from resolver import TransitionInvariantError, resolve_joint


@lru_cache(maxsize=1)
def workloads():
    data = read_json(CASE/'case_workload.json')
    groups = defaultdict(list)
    for r in data['requests']:
        groups[r['date']].append(r)
    return data,groups


@lru_cache(maxsize=1)
def scale_inputs():
    return read_json(ROOT/'assets/scenarios/E2_scenario_inputs.json')


@lru_cache(maxsize=1)
def case_inputs():
    return read_json(CASE/'case_map.json')


class NavigationWorkload:
    def __init__(self, unit):
        self.unit = unit
        self.case = unit['suite']=='E6'
        self.scenario = case_inputs() if self.case else scale_inputs()[unit['input_id']]
        self.positions = [tuple(cell) for cell in self.scenario['starts']]
        self.fleet = len(self.positions)
        self.adapter = RevisionAdapter(actor_from(local_path(unit['checkpoint_path'])),self.scenario,
                                      unit['method_id'],int(unit['evaluation_seed']))
        self.adapter.capture_candidates = unit['stage']=='dev' or unit['panel'].startswith('C2')
        self.adapter.reset(self.positions)
        self.time = 0
        self.events = []
        self.steps = []
        self.pending = {i:[] for i in range(self.fleet)}
        self.active = [None]*self.fleet
        self.count_idle = 0
        self.state_window = []
        self.realized_overlap = 0
        self.terminal = 'fixed_window'
        self.action_count = 0
        self.vertices = 0
        self.swaps = 0
        self.actual_swaps = 0
        self.resolution_reject = 0
        self.unit_id = unit['unit_id']
        if self.case:
            cfg,groups = workloads()
            self.window = int(cfg['fixed_window_steps'])
            self.service = {'pickup': int(cfg['loading_ticks']),'drop': int(cfg['unloading_ticks'])}
            tick = int(cfg['release_spacings_steps'][unit['offered_load']])
            self.requests = [dict(r,release=int(r['issue_ordinal'])*tick, pickup=tuple(r['handoff_cell']),
                                  drop=tuple(r['drop_cell']),assigned=None,picked=None,delivered=None,
                                  leg='unreleased',service_until=None)
                             for r in groups[unit['workload']]]
        else:
            self.window = int(self.scenario['max_steps'])
            self.service = {'pickup':0,'drop':0}
            self.requests = [dict(request_id=f'target_{i}', agent=i,release=0,pickup=None,drop=tuple(goal),
                                  assigned=None,picked=None,delivered=None,leg='unreleased',service_until=None)
                             for i,goal in enumerate(self.scenario['goals'])]
        for r in self.requests:
            self.pending[r['agent']].append(r)

    def log(self, request, event):
        self.events.append(dict(unit_id=self.unit_id,tick=self.time,request_id=request['request_id'],
                                agent=request['agent'],event=event,position=self.positions[request['agent']]))

    def process_transitions(self):
        progress = 0
        for r in self.requests:
            if r['release']==self.time:
                r['leg'] = 'queued'
                self.log(r,'release')
                progress += 1
        for i,task in enumerate(self.active):
            if task is not None:
                leg = task['leg']
                if leg in {'pickup','drop'} and self.positions[i]==task[leg]:
                    task['service_until'] = self.time + self.service[leg]
                    task['leg'] = f'service_{leg}'
                    self.log(task,f'arrive_{leg}')
                    progress += 1
                if task['leg'].startswith('service_') and task['service_until']==self.time:
                    if task['leg']=='service_pickup':
                        task['picked'] = self.time
                        task['leg'] = 'drop'
                        self.log(task,'pickup_complete')
                    else:
                        task['delivered'] = self.time
                        task['leg'] = 'delivered'
                        self.log(task,'delivery')
                        self.active[i] = None
                    task['service_until'] = None
                    progress += 1
            if self.active[i] is None and self.pending[i] and self.pending[i][0]['release']<=self.time:
                task = self.pending[i].pop(0)
                task['leg'] = 'pickup' if self.case else 'drop'
                task['assigned'] = self.time
                self.active[i] = task
                self.log(task,'dispatch')
                progress += 1
        return progress

    def policy(self):
        ready = [task is not None and task['leg'] in {'pickup','drop'} for task in self.active]
        if not any(ready):
            return 0
        goals = [task[task['leg']] if ready[i] else self.positions[i] for i,task in enumerate(self.active)]
        self.adapter.env.agent_goals = goals
        self.adapter.update(self.positions,[not move for move in ready])
        choices,diag = self.adapter.decide(capture_trace=False)
        resolution = resolve_joint(self.adapter.env,self.positions,ready,choices)
        ends,actual = list(resolution.positions),list(resolution.actions)
        rejected = sorted((*resolution.initial_rejected,*(i for i,_,_ in resolution.propagation)))
        stats = telemetry(self.adapter.env,self.positions,ready,choices,ends,diag)
        plugin = diag.get('plugin',{})
        stats.update(resolution.log([row['members'] for row in plugin.get('group_repairs',[])]))
        for key in ('candidate_details','pruned_snapshot'):
            if plugin.get(key):
                stats[key] = plugin[key]
        self.steps.append(dict(unit_id=self.unit_id,tick=self.time,fleet_size=self.fleet,n_active=sum(ready),
                               active_agents=[i for i,k in enumerate(ready) if k],positions_before=self.positions,
                               goals=goals,raw_actor_actions=diag['raw_actor_actions'],submitted=choices,executed=actual,
                               positions_after=ends,rejected_agents=rejected,configuration_id=diag['configuration_id'],
                               decision_latency=diag['latency_ms'],observation_to_commit_ms=diag['latency_ms']['total']+resolution.elapsed_ms,
                               compute_counts=plugin.get('compute_counts',{}),
                               same_domain_oracles=plugin.get('same_domain_oracles',[]),
                               candidate_contract_anchors=plugin.get('candidate_contract_anchors',[]),
                               **stats))
        self.action_count += sum(ready)
        self.vertices += diag['vertex_conflicts']
        self.swaps += diag['swap_conflicts']
        self.actual_swaps += sum(v for k,v in stats.items() if k.startswith('executed_swap_'))
        self.resolution_reject += len(rejected)
        self.realized_overlap += stats['realized_overlap_pairs']
        moved = sum(now!=new for now,new in zip(self.positions,ends))
        self.positions = ends
        self.state_window.append(json.dumps([ends,goals,choices,actual],separators=(',',':')))
        self.state_window = self.state_window[-16:]
        return moved

    def run(self):
        started = time.perf_counter()
        for self.time in range(self.window+1):
            instantaneous = self.process_transitions()
            if all(r['delivered'] is not None for r in self.requests):
                self.terminal = 'complete'
                break
            if self.time==self.window:
                break
            moved = self.policy()
            if self.realized_overlap or self.actual_swaps:
                raise TransitionInvariantError(f'{self.unit_id} tick {self.time} reached a state outside the commit invariants')
            self.count_idle = 0 if moved or instantaneous else self.count_idle+1
            if self.count_idle==0:
                self.state_window.clear()
            future = any(r['release']>self.time or r['service_until'] is not None for r in self.requests)
            if self.count_idle>=16 and not future and len(self.state_window)==16:
                if any(self.state_window[p:]==self.state_window[:-p] for p in range(1,9)):
                    self.terminal = 'absorbing_navigation_deadlock'
                    break

        delivered = sum(r['delivered'] is not None for r in self.requests)
        latency = [row['decision_latency']['total'] for row in self.steps]
        active = self.action_count
        deadline = self.window
        req_rows = []
        for r in self.requests:
            # If an invalid joint state terminates the simulation, pending
            # exogenous requests are retained in the denominator.
            wait_until = r['assigned'] if r['assigned'] is not None else self.time
            req_rows.append(dict(unit_id=self.unit_id,workload=self.unit['workload'],request_id=r['request_id'],
                                 agent=r['agent'],release=r['release'],assigned=r['assigned'],pickup=r['picked'],
                                 delivered=r['delivered'],transport_finished=int(r['delivered'] is not None),
                                 earliest_observable_wait_ticks=wait_until-r['release'] if r['release']<=self.time else None,
                                 dispatch_wait_right_censored=int(r['assigned'] is None),
                                 outcome_at_end=r['leg'], fixed_window_steps=deadline,
                                 site_source_lines=r.get('picking_csv_lines',[]),source_location=r.get('location',''),
                                 pickup_cell=r['pickup'],drop_cell=r['drop']))
        summary = dict(unit_id=self.unit_id, method_id=self.unit['method_id'],stage=self.unit['stage'],
                       fleet_size=self.fleet,workload=self.unit['workload'],offered_load=self.unit['offered_load'],
                       transport_total=len(self.requests),transport_completed=delivered,
                       transport_completion_ratio=delivered/len(self.requests),transport_backlog=len(self.requests)-delivered,
                       throughput_transports_per_100_ticks=100*delivered/deadline,
                       mean_dispatch_wait_or_censor_ticks=float(np.mean([r['earliest_observable_wait_ticks'] for r in req_rows
                                                                     if r['earliest_observable_wait_ticks'] is not None])),
                       CFC=int(self.terminal=='complete' and self.realized_overlap==0),
                       terminal_reason=self.terminal,observed_terminal_tick=self.time,timeout=int(self.terminal=='fixed_window'),
                       absorbing_deadlock=int(self.terminal=='absorbing_navigation_deadlock'),
                       discrete_occupancy_violation=int(self.terminal=='discrete_occupancy_violation'),
                       realized_overlap_pairs=self.realized_overlap,attempted_vertex_conflicts=self.vertices,
                       attempted_swap_conflicts=self.swaps,transition_rejection_count=self.resolution_reject,
                       attempted_swaps_per_1000_active=1000*self.swaps/max(1,active),active_agent_decision_count=active,
                       fixed_window_steps=deadline,decision_latency_p95_ms=float(np.percentile(latency,95)) if latency else None,
                       runtime_failure=0,wall_clock_runtime_s=time.perf_counter()-started,
                       physical_contact_measurement_scope='NOT_MEASURED',signed_clearance='NOT_MEASURED',
                       time_unit='synchronous grid ticks; no physical timing conversion')
        return summary,self.events,self.steps,req_rows


def run_navigation(unit,out):
    return NavigationWorkload(unit).run()
