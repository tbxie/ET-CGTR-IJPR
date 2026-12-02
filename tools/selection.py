from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

from common import ROOT, read_csv, read_json, write_csv, write_json
from plan import PROTOCOL


GATE_ENDPOINT = 'transport_completion_ratio_H1'
RANK_ELIGIBLE = {'M9-Native','M9-K3','M9-K4','ExecRank-K3','ExecRank-K4'}


def table_for(rows):
    from runner import episode_path, latency, read_trace

    by_method = defaultdict(list)
    for row in rows:
        assert row['stage']=='dev' and row['panel'].startswith('DEV_P48')
        run = read_json(episode_path(row))
        assert run['status']=='OBSERVED_TERMINAL' and run['execution_invariants']=='PASS' and run['realized_illegal_commits']==0
        by_method[row['method_id']].append(run)
    summaries = []
    subgroups = []
    for method,items in sorted(by_method.items()):
        assert len(items)==48 and len({r['manifest']['source_pair_key'] for r in items})==48
        counts = Counter()
        for row in items:
            counts.update(row['commit_counts'])
        serial = []
        for row in items:
            if row['manifest']['execution_lane']=='serial_timing':
                serial.extend(r['decision_latency']['total'] for r in read_trace(ROOT/row['trace_refs']['steps']))
        assert serial
        distribution = latency(serial)
        means = {}
        for strata in ('backbone','map','job_set','layout'):
            group = defaultdict(list)
            for row in items:
                group[row['manifest'][strata]].append(row)
            means[strata] = {key:statistics.mean(r[GATE_ENDPOINT] for r in records) for key,records in group.items()}
            subgroups.extend(dict(method_id=method,stratum=strata,value=key,episodes=len(group[key]),H1_avg=value,
                                   deadlock_rate=statistics.mean(r['absorbing_deadlock'] for r in group[key]))
                             for key,value in sorted(means[strata].items()))
        summary = dict(method_id=method,n=len(items),policy_clusters=len({(r['manifest']['backbone'],r['manifest']['checkpoint_id']) for r in items}),
                       H1=statistics.mean(means['backbone'].values()),weakest_backbone=min(means['backbone'].values()),
                       H2=statistics.mean(r['transport_completion_ratio_H2'] for r in items),
                       throughput_jobs_per_u_b=statistics.mean(r['throughput_jobs_per_u_b'] for r in items),
                       deadlock=statistics.mean(r['absorbing_deadlock'] for r in items),
                       timeout=statistics.mean(r['timeout'] for r in items),
                       full_completion=statistics.mean(r['production_completion_by_H2'] for r in items),
                       serial_calls=len(serial),serial_p95_ms=distribution['p95'],serial_p99_ms=distribution['p99'],
                       serial_max_ms=distribution['max'],full_scores=counts['full_candidate_evaluations'],
                       prefix_expansions=counts['prefix_hard_checks'],prefix_prunes=counts['prefix_pruned'],
                       edge_tests=counts['local_edge_tests'],propagated=counts['propagation_rejections'],
                       exec_rank_preview_calls=counts['exec_rank_previews'])
        summaries.append((summary,means))
    native = next(x for x in summaries if x[0]['method_id']=='M9-Native')
    for summary,means in summaries:
        minimums = {strata:min(value-native[1][strata][key] for key,value in means[strata].items())
                    for strata in ('backbone','map')}
        summary.update(minimum_backbone_delta=minimums['backbone'],minimum_map_delta=minimums['map'],
                       deadlock_difference=summary['deadlock']-native[0]['deadlock'])
        summary['passes_selection_rule'] = int(summary['method_id'] in RANK_ELIGIBLE and minimums['backbone']>=-.02-1e-12 and
                                               minimums['map']>=-.05-1e-12 and summary['deadlock_difference']<=.05+1e-12)
    roster = [summary for summary,_ in summaries]
    for entry in roster:
        entry['pareto_efficient'] = int(not any(other['H1']>=entry['H1'] and other['serial_p95_ms']<=entry['serial_p95_ms']
                     and other['deadlock']<=entry['deadlock'] and (other['H1']>entry['H1'] or
                     other['serial_p95_ms']<entry['serial_p95_ms'] or other['deadlock']<entry['deadlock']) for other in roster))
    write_csv(ROOT/'DEV_PARETO.csv',roster)
    write_csv(ROOT/'analysis/DEV_P48_stratified.csv',subgroups)
    return roster


def finish_selection(workers):
    from runner import episode_path, run_batch

    lock_path = ROOT/'LOCKED_METHOD_CONFIGS.json'
    if lock_path.is_file():
        assert (ROOT/'CONFIRM_MANIFEST.csv').is_file()
        return
    units = [u for u in read_csv(ROOT/'DEV_MANIFEST.csv') if u['panel']=='DEV_P48']
    results = table_for(units)
    best_expansion = max((r for r in results if r['method_id'] in {'M9-K3','M9-K4'}),
                         key=lambda r:(r['H1'],-int(r['method_id'][-1])))
    pibt = next(r for r in results if r['method_id']=='LOCAL_PIBT')
    trigger = pibt['H1']-best_expansion['H1']>.01+1e-12
    record = dict(best_K_expansion=best_expansion['method_id'],best_K_H1=best_expansion['H1'],pibt_H1=pibt['H1'],
                  condition_pibt_lead_over_one_pp=trigger,branch=None)
    if trigger:
        branch = 'ExecRank-K'+best_expansion['method_id'][-1]
        additions = [a for a in read_csv(ROOT/'config/CONDITIONAL_DEV_MANIFEST.csv') if a['method_id']==branch]
        assert len(additions)==48
        for lane in ('parallel','serial_timing'):
            run_batch([a for a in additions if a['execution_lane']==lane],1 if lane=='serial_timing' else workers,'DEV_ExecRank_'+lane)
        record['branch'] = branch
        units += additions
        results = table_for(units)
    eligible = [r for r in results if r['passes_selection_rule']]
    maximum = max(r['H1'] for r in eligible)
    near_best = [r for r in eligible if r['H1']>=maximum-.01-1e-12]
    picked = min(near_best,key=lambda r:(r['serial_p95_ms'],
                 2 if r['method_id']=='M9-Native' else int(r['method_id'][-1]),r['method_id']!='M9-Native'))
    winner = picked['method_id']
    exec_rank = winner.startswith('ExecRank')
    final = ('M9-ExecRank' if exec_rank else 'M9-Tuned') if winner!='M9-Native' else None
    validate_and_lock(units,winner,final,record,picked)
    print('Lock',winner,final,'H1',picked['H1'],'p95',picked['serial_p95_ms'],flush=True)


def validate_and_lock(dev,winner,final,record,picked):
    from runner import episode_path

    template = read_csv(ROOT/'CONFIRM_MANIFEST_TEMPLATE.csv')
    final_rows = []
    reuse = {(r['source_pair_key'],r['method_id']):r for r in dev}
    comparison_keys = ('dataset','source_pair_key','checkpoint_id','checkpoint_path','H1_u_b','H2_u_b',
                       'scenario_id','evaluation_seed','workload','disturbance_cv','exogenous_id','protocol_version')
    for original in template:
        row = dict(original)
        if row['method_id']=='LOCKED_WINNER':
            if final is None:
                continue
            row['method_id'] = final
        row['reuse_from'] = ''
        if row['panel']=='C1_R8_FULL':
            use_name = winner if row['method_id']==final else row['method_id']
            matched = reuse.get((row['source_pair_key'],use_name))
            if matched is not None:
                assert all(row[k]==matched[k] for k in comparison_keys)
                assert read_json(episode_path(matched))['execution_invariants']=='PASS'
                row['reuse_from'] = episode_path(matched).relative_to(ROOT).as_posix()
        final_rows.append(row)
    expected_c1 = 1680*(4 if final else 3)
    assert sum(r['panel']=='C1_R8_FULL' for r in final_rows)==expected_c1
    assert len(final_rows)==len({(x['pair_key'],x['method_id']) for x in final_rows})
    settings = dict(candidate_k=2 if winner=='M9-Native' else int(winner[-1]),horizon=2,beam_width=8,max_group_size=4,
                    exec_rank=winner.startswith('ExecRank'))
    metadata = dict(protocol=PROTOCOL,locked_utc=datetime.now(timezone.utc).isoformat(),dev_winner=winner,
                    confirm_method=final,selected_definition=settings,SACT=False,CJAP=False,training='FROZEN',
                    selection_used_case=False,selection_used_confirm=False,selection_record=record,selected_DEV=picked,
                    confirm_records=len(final_rows),reused_identical_DEV_records=sum(bool(row['reuse_from']) for row in final_rows))
    write_csv(ROOT/'CONFIRM_MANIFEST.csv',final_rows)
    write_json(ROOT/'LOCKED_METHOD_CONFIGS.json',metadata)
