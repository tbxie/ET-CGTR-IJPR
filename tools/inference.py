from __future__ import annotations

from collections import defaultdict
from datetime import date
from itertools import product
import statistics

import numpy as np


def mean(values):
    items = [v for v in values if isinstance(v,(int,float))]
    return statistics.mean(items) if items else None


def pair_rows(episodes, contrasts, metrics, *, key='pair_key'):
    groups = defaultdict(dict)
    for row in episodes:
        arms = groups[row[key]]
        assert row['method_id'] not in arms,(row[key],row['method_id'])
        arms[row['method_id']] = row
    answer = []
    for pair,items in groups.items():
        for left,right in contrasts:
            if left not in items or right not in items:
                continue
            a,b = items[left],items[right]
            shared = ('source_pair_key','backbone','checkpoint_id','scenario_id','fleet_size','workload',
                      'exogenous_id','training_seed','offered_load','H1_u_b','H2_u_b','disturbance_cv')
            assert all(a.get(k)==b.get(k) for k in shared),(pair,left,right)
            meta = {k:a.get(k,'') for k in dict.fromkeys((*shared,'panel','pair_key','map','layout','job_set'))}
            result = dict(**meta,contrast=f'{left} minus {right}',left=left,right=right,
                          left_id=a['unit_id'],right_id=b['unit_id'],left_timing_lane=a.get('timing_lane',''),
                          right_timing_lane=b.get('timing_lane',''))
            for field in metrics:
                if field.endswith('_ms') and a.get('timing_lane')!=b.get('timing_lane'):
                    continue
                x,y = a.get(field),b.get(field)
                if isinstance(x,(int,float)) and isinstance(y,(int,float)):
                    result[field] = x-y
                    result[field+'_left'] = x
                    result[field+'_right'] = y
            answer.append(result)
    return answer


def contrast_summary(pairs,metrics,dimensions=()):
    groups = defaultdict(list)
    for row in pairs:
        groups[(row['contrast'],*(row[k] for k in dimensions))].append(row)
    answer = []
    for keys,items in sorted(groups.items()):
        for field in metrics:
            values = [r[field] for r in items if isinstance(r.get(field),(int,float))]
            if not values:
                continue
            policies = defaultdict(list)
            for row in items:
                if field in row:
                    policies[row['backbone'],row['checkpoint_id']].append(row[field])
            samples = [statistics.mean(v) for v in policies.values()]
            pos = sum(v>1e-12 for v in values)
            neg = sum(v< -1e-12 for v in values)
            answer.append(dict(contrast=keys[0],**dict(zip(dimensions,keys[1:])),metric=field,n_pairs=len(values),
                          n_policy_clusters=len(samples),difference=statistics.mean(values),median=statistics.median(values),
                          minimum=min(values),maximum=max(values),positive=pos,zero=len(values)-pos-neg,negative=neg,
                          low_policy_mean=min(samples),high_policy_mean=max(samples)))
    return answer


def arm_summary(episodes,dimensions,metrics):
    groups = defaultdict(list)
    for row in episodes:
        groups[tuple(row[k] for k in dimensions)].append(row)
    return [dict(**dict(zip(dimensions,key)),episodes=len(items),n_policy_clusters=len({(r['backbone'],r['checkpoint_id']) for r in items}),
                 **{m:mean(r.get(m) for r in items) for m in metrics}) for key,items in sorted(groups.items())]


def crossed_r8(pairs,metric,seed=1):
    jobs = sorted({r['job_set'] for r in pairs})
    seeds = sorted({r['training_seed'] for r in pairs})
    by_cell = defaultdict(list)
    by_policy = defaultdict(list)
    for row in pairs:
        effect = row[metric]
        by_cell[row['job_set'],row['training_seed']].append(effect)
        by_policy[row['backbone'],row['training_seed']].append(effect)
    assert (len(jobs),len(seeds),len(by_policy),len(pairs))==(7,10,20,1680) and len(by_cell)==70
    matrix = np.array([mean(by_cell[j,s]) for j,s in product(jobs,seeds)]).reshape((7,10))
    random = np.random.default_rng(seed)
    ij = random.integers(0,7,size=(10000,7,1))
    ik = random.integers(0,10,size=(10000,1,10))
    intervals = np.quantile(np.mean(matrix[ij,ik],axis=(1,2)),[.025,.975])
    policy_means = [(b,s,mean(values),len(values)) for (b,s),values in sorted(by_policy.items())]
    distribution = np.array([0.0])
    mass = 0
    for _,_,val,_ in policy_means:
        distribution = np.concatenate((distribution+val,distribution-val))
        mass += val
    p = float(np.mean(np.abs(distribution)>=abs(mass)-1e-12))
    return dict(crossed_low=float(intervals[0]),crossed_high=float(intervals[1]),bootstrap_draws=10000,
                job_blocks=7,numeric_seed_blocks=10,policy_clusters=20,policy_exact_signflip_p=p,
                bootstrap_seed=seed,bootstrap_type='crossed seven job sets by ten numeric seeds'),policy_means


def holm(rows):
    ordered = sorted(rows,key=lambda r:r['policy_exact_signflip_p'])
    running = 0
    for i,row in enumerate(ordered):
        upper = min(1,(len(rows)-i)*row['policy_exact_signflip_p'])
        running = max(upper,running)
        row['holm_p'] = running


def case_interval(items,metric,block,seed=1):
    scoped = defaultdict(list)
    for row in items:
        day = date.fromisoformat(row['workload'])
        label = day if block=='date' else day.isocalendar()[:2]
        scoped[label].append(row[metric])
    sums = np.array([sum(g) for _,g in sorted(scoped.items())])
    sizes = np.array([len(g) for _,g in sorted(scoped.items())])
    samples = np.random.default_rng(seed).integers(0,len(sums),(10000,len(sums)))
    quant = np.quantile(sums[samples].sum(axis=1)/sizes[samples].sum(axis=1),[.025,.975])
    return dict(block=block,n_blocks=len(scoped),bootstrap_seed=seed,low=float(quant[0]),high=float(quant[1]))
