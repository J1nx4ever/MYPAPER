"""Full against the masked Full on three matched training schedules."""

from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PROJECT = next(path for path in HERE.parents if path.name == 'lagrangian_ppo_v1')
REPORT = PROJECT / 'reports' / HERE.relative_to(PROJECT / 'change_plans')
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / 'gat_weak_ablation_001/seed_replication_001')]
import projection_report as physical
from replication_plan import historical_sources
from business_graph_summary_campaign_v1.plan_io import load_reference, reference, require
from business_graph_summary_campaign_v1.runtime import _same_or_save

SEEDS = ('s01', 's02', 's03')


def _panel(phases):
    return [(cfg['scenario_id'], job['pair_ordinal'], job['experiment_seed'], job['actor_sampling_seed'])
            for cfg in phases for job in cfg['jobs']]


def _check_panel(panel):
    canonical = panel[:100]
    require(len({(env, action) for _, _, env, action in canonical}) == 100,
            'expected one unique pair of seeds per evaluation slot')
    expected = [(case, i, env, action) for case in physical.structural.SCENARIOS
                for i, (_, _, env, action) in enumerate(canonical)]
    require(len(panel) == 700 and panel == expected, 'expected all seven ordered common 100-slot panels')


def archive_controls():
    controls = historical_sources()
    baseline_panel = _panel(controls['s01']['evaluation'])
    _check_panel(baseline_panel)
    seeds, all_runs = {}, set()
    for seed in SEEDS:
        source = controls[seed]
        require(_panel(source['evaluation']) == baseline_panel, 'Full seeds use different evaluation panels')
        data = physical._read_arm(source['reports'], source['checkpoint'])
        for cfg in source['evaluation']:
            case = cfg['scenario_id']
            for job, row in zip(cfg['jobs'], data[case], strict=True):
                run = row['run']
                require(run == job['run_index'] and run not in all_runs
                        and row['seeds'] == (job['experiment_seed'], job['actor_sampling_seed']),
                        'Full physical receipt differs from the matched scenario and seeds')
                all_runs.add(run)
        scopes = {}
        for name, cases in physical.SCOPES.items():
            metrics = physical._scope({'full': data}, cases)
            rows = [row for case in cases for row in data[case]]
            scopes[name] = dict(counts=dict(metrics['counts']['full'], complete_task=sum(r['complete_task'] for r in rows)),
                                estimates=metrics['estimates']['full'])
        seeds[seed] = dict(completion=source['completion'], checkpoint=source['checkpoint'],
                           reports=source['reports'], scopes=scopes)
    require(len(all_runs) == 2100, 'archived Full panel is incomplete')
    result = dict(schema='full-no-window-projection-three-archived-controls-v1',
                  status='ARCHIVED_FULL_CONTROLS_ONLY', physical_shifts_added=0, unique_archived_shifts=len(all_runs),
                  common_seed_slots=100, primary_scope='held_out', by_training_schedule=seeds)
    path = REPORT / 'archived_full_controls.json'
    _same_or_save(path, result)
    return reference(path)


def paired_report(suite, phases, results, checkpoint):
    seed = suite['baseline_seed']
    require(seed in SEEDS, 'unexpected matched training schedule')
    result = physical.paired_report(suite, phases, results, checkpoint)
    result['bootstrap']['inference_scope'] = f'conditional on the two {seed} checkpoints'
    return result


def _seed_effect(values):
    """One independent matched difference per training schedule on the fixed panel."""
    deltas = {seed: None if None in arms.values() else arms['ablation'] - arms['full']
              for seed, arms in values.items()}
    observed = [v for v in deltas.values() if v is not None]
    effect = dict(by_training_schedule=values, differences=deltas, defined_schedules=len(observed),
                  positive=sum(v > 0 for v in observed), negative=sum(v < 0 for v in observed),
                  ties=sum(v == 0 for v in observed), mean_difference=None, training_pair_t95=None)
    if len(observed) == len(SEEDS):
        mean = fmean(observed)
        sd = stdev(observed)
        half = float(t.ppf(.975, len(observed)-1)) * sd / sqrt(len(observed))
        effect.update(mean_difference=mean, difference_sd=sd, training_pair_t95=[mean-half, mean+half])
    return effect


def _draw_metrics(rows, cases, arm, draws):
    # Each bootstrap includes the same physical random slot in every scenario,
    # policy and schedule. Recompute ratios and RMSE from their raw numerators.
    blocks = [[row[arm]['material'] for row in rows if row['scenario'] == case] for case in cases]
    require(all(len(block) == 100 for block in blocks), 'incomplete scope for slot resampling')
    slot_values = {k: np.asarray([[r[k] for r in block] for block in blocks]).sum(axis=0)
                   for k in blocks[0][0]}
    return physical._estimands({k: values[draws].sum(axis=1) for k, values in slot_values.items()})


def summarize(reports):
    require(set(reports) == set(SEEDS), 'three complete training pairs required')
    draws = np.random.default_rng(physical.BOOTSTRAP_SEED).integers(0, 100, (physical.DRAWS, 100))
    scopes = {}
    for name, cases in physical.SCOPES.items():
        estimates, differences = {}, {}
        for seed in SEEDS:
            source = reports[seed]
            estimates[seed] = source['metric_scopes'][name]['estimates']
            boot = {arm: _draw_metrics(source['rows'], cases, arm, draws) for arm in physical.ARMS}
            differences[seed] = {k: boot['ablation'][k] - v for k, v in boot['full'].items()}
        metrics = {}
        for key in estimates['s01']['full']:
            metrics[key] = effect = _seed_effect({
                seed: {arm: estimates[seed][arm][key] for arm in physical.ARMS} for seed in SEEDS})
            distribution = np.mean([differences[seed][key] for seed in SEEDS], axis=0)
            valid = distribution[np.isfinite(distribution)]
            effect.update(fixed_checkpoint_slot95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                          defined_slot_draws=len(valid))
        scopes[name] = metrics
    return scopes


def complete_report(save):
    from three_plan import UNITS, load_package

    sources = historical_sources()
    panel = _panel(sources['s01']['evaluation'])
    _check_panel(panel)
    reports, refs, run_ids = {}, {}, set()
    require(UNITS == tuple(f'projection-{seed}' for seed in SEEDS), 'three projection suites required')
    for unit in UNITS:
        seed = unit.split('-')[-1]
        suite, phases = load_package(unit)
        control = sources[seed]
        completion_ref = reference(Path(suite['python_output']) / 'suite_complete.json')
        complete = load_reference(completion_ref)
        checkpoint = complete['new_checkpoint']
        require(complete['status'] == 'COMPLETE' and complete['training_updates'] == 32
                and complete['training_shifts'] == 1024 and complete['evaluation_shifts'] == 700
                and complete['evaluation_optimizer_updates'] == 0
                and complete['suite'] == reference(suite['suite_path']) and reference(checkpoint['path']) == checkpoint,
                'invalid masked u32 training or evaluation completion')
        paired = load_reference(complete['comparison'])
        require(paired['unit'] == unit and paired['baseline_seed'] == seed and paired['checkpoint'] == checkpoint
                and paired['baseline_checkpoint'] == suite['baseline_checkpoint'] == control['checkpoint']
                and paired['ablation'] == suite['ablation'] and suite['ablation_variant'] == 'full_no_window_projection'
                and paired['source_reports']['full'] == control['reports']
                and paired['source_reports']['ablation'] == {cfg['scenario_id']: result['report']
                    for cfg, result in zip(phases[32:], complete['phase_results'], strict=True)},
                'paired output provenance differs from the two matched policies')
        rows = paired['rows']
        observed = [(r['scenario'], r['pair_ordinal'], r['environment_seed'], r['actor_sampling_seed']) for r in rows]
        require(observed == panel == _panel(phases[32:]) == _panel(control['evaluation']),
                'paired physical evaluation order or seeds differ')
        for key, settings in [('full_run', control['evaluation']), ('ablation_run', phases[32:])]:
            expected = [job['run_index'] for cfg in settings for job in cfg['jobs']]
            require(expected == [r[key] for r in rows] and len(set(expected)) == 700 and run_ids.isdisjoint(expected),
                    'duplicate or incorrect paired physical run')
            run_ids.update(expected)
        reports[seed] = paired
        refs[seed] = dict(full_completion=control['completion'], full_checkpoint=control['checkpoint'],
                          masked_completion=completion_ref, masked_checkpoint=checkpoint, comparison=complete['comparison'])
    output = REPORT / 'paired_evaluation_summary.json'
    save(output, dict(schema='full-no-window-projection-three-training-schedules-v1', status='COMPLETE',
                      primary_scope='held_out', primary_metrics=['grade_rmse_pp', 'out_of_band_fraction_nonempty'],
                      primary_cases=list(physical.structural.HELD_OUT), training_schedules=list(SEEDS),
                      physical_evaluation_runs=len(run_ids), paired_episodes=len(run_ids)//2, common_rng_slots=100,
                      direction='masked Full minus Full', sources=refs, scopes=summarize(reports),
                      intervals=dict(training_pair_t95='equal schedule weight, paired t interval with df=2 on the fixed panel; approximate for three schedules',
                                     fixed_checkpoint_slot95='equal weight across the three fixed checkpoint pairs; percentile bootstrap of the 100 shared dual-seed slots jointly across all scenarios and policies',
                                     draws=physical.DRAWS, seed=physical.BOOTSTRAP_SEED)))
    return reference(output)


if __name__ == '__main__':
    print(archive_controls())
