"""Reproduce the projection-ablation paper tables from the original paired reports."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'experiments/lagrangian_ppo_v1'
THEME = Path('token_attention_001/business_graph_summary_009')
TOPIC = Path('delayed_realization_001/projection_ablation_001/three_seeds_001')
INDEX = PROJECT / 'reports' / THEME / TOPIC / 'paired_evaluation_summary.json'
REPORT = INDEX.parent / 'reporting_001/results.json'
SCHEDULES = ('s01', 's02', 's03')
ARMS = ('full', 'ablation')
NAMES = {
    'grade_rmse_pp': '品位 RMSE',
    'out_of_band_fraction_nonempty': '非空窗越界率',
    'cross_window_tons_per_shift': '跨窗破碎量',
    'unprocessed_tons_at_shift_end_per_shift': '班末仓余量',
    'complete_task_rate': '整班达标率',
    'failure_fraction_all_windows': '全窗失败率',
}
CATALOGUE = ROOT / 'paper/00_证据总表/evidence_catalog.json'
FIELDS = {
    'out_of_band_fraction_nonempty': ('out_of_band', 'nonempty', 100),
    'cross_window_tons_per_shift': ('cross_window_tons', 'shifts', 1),
    'unprocessed_tons_at_shift_end_per_shift': ('residual_tons', 'shifts', 1),
    'complete_task_rate': ('complete_task', 'shifts', 100),
    'failure_fraction_all_windows': ('failed', 'windows', 100),
}


def read(path):
    return json.loads(path.read_bytes())


def checked_reference(ref):
    path = Path(ref['path'])
    assert path.is_relative_to(ROOT), path
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256'], path
    return path


def physical_inputs(index, report):
    assert checked_reference(report['index']) == INDEX
    assert report['sources'] == index['sources']
    assert index['status'] == 'COMPLETE' and tuple(index['training_schedules']) == SCHEDULES
    assert index['common_rng_slots'] == 100
    assert index['paired_episodes'] == 2100 and index['physical_evaluation_runs'] == 4200
    assert report['draws'] == index['intervals']['draws'] == 5000
    assert report['bootstrap_seed'] == index['intervals']['seed']
    shared_panel = None
    observed_runs = set()
    data = {}
    for seed in SCHEDULES:
        refs = index['sources'][seed]
        for ref in refs.values():
            checked_reference(ref)
        sealed = read(Path(refs['masked_completion']['path']))
        assert (sealed['status'], sealed['training_shifts'], sealed['training_updates'],
                sealed['evaluation_shifts'], sealed['evaluation_optimizer_updates']) == ('COMPLETE', 1024, 32, 700, 0)
        assert sealed['comparison'] == refs['comparison']
        assert sealed['new_checkpoint'] == refs['masked_checkpoint']
        paired = read(Path(refs['comparison']['path']))
        assert paired['baseline_seed'] == seed and len(paired['rows']) == 700
        assert paired['checkpoint'] == refs['masked_checkpoint']
        assert paired['baseline_checkpoint'] == refs['full_checkpoint']
        for arm in ARMS:
            for ref in paired['source_reports'][arm].values():
                checked_reference(ref)
        cases = {case: [] for case in paired['scenarios']}
        for row in paired['rows']:
            cases[row['scenario']].append(row)
            for arm in ARMS:
                run = row[f'{arm}_run']
                assert run not in observed_runs, run
                observed_runs.add(run)
        for rows in cases.values():
            assert [r['pair_ordinal'] for r in rows] == list(range(100))
            panel = [(r['environment_seed'], r['actor_sampling_seed']) for r in rows]
            assert len(set(panel)) == 100 and (shared_panel is None or panel == shared_panel)
            shared_panel = panel
        data[seed] = cases
    assert len(observed_runs) == 4200
    return data


def check_group_metrics(index, cases_by_schedule):
    """Reconcile the new catalogue rows with both the pair and run receipts."""
    groups = [r for r in read(CATALOGUE)['metrics'] if r['evidence_id'] in {'M27', 'M28', 'M29'}]
    assert len(groups) == 48
    for seed, cases in cases_by_schedule.items():
        paired = read(Path(index['sources'][seed]['comparison']['path']))
        for arm, model in (('full', 'Full u32'), ('ablation', '仅去显式分窗投影 u32')):
            observed = {}
            for case, rows in cases.items():
                ref = paired['source_reports'][arm][case]
                episodes = read(Path(ref['path']))['per_episode']
                assert len(episodes) == len(rows) == 100
                for episode, pair in zip(episodes, rows, strict=True):
                    identity = episode['identity']
                    run = identity['run_index']
                    assert run == pair[f'{arm}_run']
                    assert identity['environment_seed'] == pair['environment_seed']
                    assert identity['actor_sampling_seed'] == pair['actor_sampling_seed']
                    physical = episode['physical']
                    for field in ('complete_task', 'all_four_windows_compliant', 'ore_target_met',
                                  'waste_target_met', 'ore_tons', 'waste_tons', 'total_wait_seconds'):
                        check(physical[field], pair[arm][field])
                    observed[run] = physical
            selected_groups = [r for r in groups if r['seed'] == seed and r['model'] == model]
            assert len(selected_groups) == 8
            for row in selected_groups:
                case = row['scenario']
                selected = index['primary_cases'] if case == 'held_out' else [case]
                ids = [pair[f'{arm}_run'] for key in selected for pair in cases[key]]
                actual = [observed[run] for run in ids]
                assert (len(ids), min(ids), max(ids)) == (row['n'], row['run_first'], row['run_last'])
                for key, field in (('complete', 'complete_task'), ('fourwindows', 'all_four_windows_compliant'),
                                   ('ore_met', 'ore_target_met'), ('waste_met', 'waste_target_met')):
                    assert row[key] == sum(a[field] for a in actual)
                for key, field in (('cost', 'combined_cost'), ('wait', 'total_wait_seconds'),
                                   ('ore_tons', 'ore_tons'), ('waste_tons', 'waste_tons')):
                    check(row[key], np.mean([a[field] for a in actual]))


def aggregate(rows, arm, draws):
    fields = rows[0][0][arm]['material']
    slots = {k: np.array([[r[arm]['material'][k] for r in group] for group in rows]).sum(axis=0)
             for k in fields}
    point = {k: v.sum() for k, v in slots.items()}
    bootstrap = {k: v[draws].sum(axis=1) for k, v in slots.items()}
    return point, bootstrap


def value(totals, key):
    if key == 'grade_rmse_pp':
        return 100 * np.sqrt(totals['squared_error'] / totals['nonempty'])
    a, b, scale = FIELDS[key]
    return scale * totals[a] / totals[b]


def check(actual, expected):
    assert np.allclose(actual, expected, rtol=1e-10, atol=1e-10), (actual, expected)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def tables(index, report, data):
    rng = np.random.default_rng(report['bootstrap_seed'])
    draws = rng.integers(0, 100, size=(report['draws'], 100))
    per_schedule, effects = [], []
    for scope in ('held_out', 'nominal', 'grade_swap'):
        selected = index['primary_cases'] if scope == 'held_out' else [scope]
        frozen = report['scopes'][scope]
        blocks = {seed: {arm: aggregate([data[seed][case] for case in selected], arm, draws)
                         for arm in ARMS} for seed in SCHEDULES}
        for key, label in NAMES.items():
            diff, distribution, counts = [], [], []
            for seed in SCHEDULES:
                point_full, boot_full = blocks[seed]['full']
                point_masked, boot_masked = blocks[seed]['ablation']
                full, masked = value(point_full, key), value(point_masked, key)
                delta = masked - full
                boot = value(boot_masked, key) - value(boot_full, key)
                lo, hi = np.quantile(boot, (.025, .975))
                se = np.std(boot, ddof=1)
                sealed = frozen['metrics'][key]['by_schedule'][seed]
                check([full, masked, delta, lo, hi, se],
                      [sealed['full'], sealed['ablation'], sealed['delta'], *sealed['slot_ci95'], sealed['slot_se']])
                diff.append(delta)
                distribution.append(boot)
                counts.append((point_full, point_masked))
                counts_to_save = {f'{arm}_{k}': point[k] for arm, point in
                                  (('full', point_full), ('masked', point_masked)) for k in
                                  ('shifts', 'windows', 'nonempty', 'empty', 'out_of_band', 'failed',
                                   'complete_task', 'four_compliant', 'ore_met', 'waste_met')}
                per_schedule.append(dict(scope=scope, schedule=seed, metric=key, metric_zh=label,
                                         estimate_unit=report['units'][key]['estimate'],
                                         delta_unit=report['units'][key]['difference'],
                                         full=full, masked=masked, delta=delta, slot_ci95_low=lo,
                                         slot_ci95_high=hi, slot_se=se, slot_variance=se**2, **counts_to_save))
            avg, sd = np.mean(diff), np.std(diff, ddof=1)
            half = 4.302652729749464 * sd / math.sqrt(len(SCHEDULES))
            boot = np.mean(distribution, axis=0)
            lo, hi = np.quantile(boot, (.025, .975))
            sealed = frozen['metrics'][key]['across_schedules']
            check([avg, sd, avg-half, avg+half, lo, hi],
                  [sealed['mean_delta'], sealed['schedule_sd'], *sealed['schedule_t95'], *sealed['fixed_weights_slot_ci95']])
            effects.append(dict(scope=scope, metric=key, metric_zh=label,
                                delta_unit=report['units'][key]['difference'],
                                training_pairs=len(SCHEDULES), paired_seed_slots=100,
                                mean_delta=avg, schedule_sd=sd,
                                schedule_t95_low=avg-half, schedule_t95_high=avg+half,
                                fixed_weights_slot_ci95_low=lo, fixed_weights_slot_ci95_high=hi,
                                positive=sum(v > 0 for v in diff), negative=sum(v < 0 for v in diff),
                                full_shifts=sum(a['shifts'] for a, _ in counts),
                                masked_shifts=sum(b['shifts'] for _, b in counts)))
    return per_schedule, effects


def training_curves(index):
    rows = []
    for seed in SCHEDULES:
        for arm, ref in (('full', 'full_checkpoint'), ('masked', 'masked_checkpoint')):
            checkpoints = Path(index['sources'][seed][ref]['path']).parents[1]
            all_training_runs = set()
            last_policy = None
            for update in range(1, 33):
                path = checkpoints / f'{update:04d}/training_summary.json'
                encoded = path.read_bytes()
                info = json.loads(encoded)
                learner = info['update']
                workload = info['scenario_statistics'].values()
                runs = [s['identity']['run_index'] for s in learner['sources']]
                assert len(runs) == len(set(runs)) == learner['episodes'] == 32
                assert not all_training_runs.intersection(runs)
                assert last_policy is None or learner['policy_before'] == last_policy
                assert sum(s['shifts'] for s in workload) == 32
                assert sum(s['decisions'] for s in workload) == learner['metrics']['transitions']
                all_training_runs.update(runs)
                last_policy = learner['policy_after']
                complete = sum(s['complete_task'] for s in workload)
                rows.append(dict(schedule=seed, arm=arm, before_update=update - 1, after_update=update,
                                 train_shifts_cumulative=update * 32, n_shifts=32, complete=complete,
                                 complete_pct=100 * complete / 32,
                                 combined_cost_mean=learner['metrics']['combined_cost_mean'],
                                 decisions=learner['metrics']['transitions'],
                                 actor_optimizer_steps=learner['actor_optimizer_steps'],
                                 critic_optimizer_steps=learner['critic_optimizer_steps'],
                                 source=path.relative_to(ROOT).as_posix(),
                                 source_sha256=hashlib.sha256(encoded).hexdigest()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Directory for the recalculated CSV files')
    output = parser.parse_args().output
    index, report = read(INDEX), read(REPORT)
    data = physical_inputs(index, report)
    check_group_metrics(index, data)
    by_schedule, effects = tables(index, report, data)
    training = training_curves(index)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / '投影消融_分日程.csv', by_schedule)
    write_csv(output / '投影消融_跨日程.csv', effects)
    write_csv(output / '投影消融_训练曲线.csv', training)
    print('Checked 4,200 evaluation runs, 100 paired seed slots, 48 catalogue groups, '
          '54 point/slot rows, 18 schedule-effect rows and 192 training updates.')


if __name__ == '__main__':
    main()
