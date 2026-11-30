"""Paired s01 actual-window estimands and physical FIFO reconciliation."""

import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'structural_ablation_001'))
import ablation_report as structural
from ablation_plan import historical_sources
from business_graph_summary_campaign_v1.plan_io import load_reference, require, write
from grade_event_memory_v1.events import build_memory
from grade_event_memory_v1.journal import read_journal

SCOPES = {**{name: (name,) for name in structural.SCENARIOS}, 'held_out': structural.HELD_OUT}
DRAWS = 5000
BOOTSTRAP_SEED = 20261128
ARMS = ('full', 'ablation')


def _physical(episode, manifest_ref, report_path):
    identity = episode['identity']
    run = identity['run_index']
    receipt_file = report_path.parent / 'episodes' / f'run_{run}' / 'material_receipt.json'
    receipt = json.loads(receipt_file.read_bytes())
    refs = receipt['references']
    require(load_reference(manifest_ref)['identity'] == identity == receipt['identity']
            and refs['episode_manifest'] == manifest_ref and receipt['normal_completion'],
            'physical receipt differs from sealed evaluation')
    journal = read_journal(refs['journal']['path'])
    header = journal.header
    require(journal.file_sha256 == refs['journal']['sha256'] == identity['journal_file_sha256']
            and journal.logical_sha256 == identity['journal_logical_sha256']
            and header['source_kind'] == 'actual_anylogic' and header['run_index'] == run
            and header['seed'] == identity['environment_seed']
            and header['recording_id'] == identity['recording_id']
            and header['config_sha256'] == identity['config_sha256'], 'wrong material journal')
    tape = build_memory(journal.events)
    physical = episode['physical']
    windows = physical['windows']
    require(len(tape.settlements) == len(windows) == 4, 'four physical windows required')
    squared_error, out_of_band, empty = 0., 0, 0
    for settled, w in zip(tape.settlements, windows, strict=True):
        require(settled.window == w['window'] and settled.grade_valid == (not w['empty'])
                and isclose(settled.tons, w['tons'], rel_tol=1e-10, abs_tol=1e-7)
                and isclose(settled.metal, w['metal_tons'], rel_tol=1e-10, abs_tol=1e-7),
                'PROCESS totals, WINDOW_CLOSE or sealed grade differ')
        if settled.grade_valid:
            grade = settled.metal / settled.tons
            require(isclose(grade, w['grade'], abs_tol=1e-10), 'reported crushed grade differs')
            squared_error += (grade - header['target_grade']) ** 2
            out_of_band += not (header['grade_lower'] - 1e-12 <= grade <= header['grade_upper'] + 1e-12)
        else:
            empty += 1
    unloaded = {e.batch_id: e for e in journal.events if e.kind == 'UNLOAD'}
    cross_window, high_cross_window, processed = 0., 0., 0.
    for event in journal.events:
        if event.kind == 'PROCESS':
            processed += event.tons
            batch = unloaded[event.batch_id]
            if batch.window < event.window:
                cross_window += event.tons
                if batch.grade > header['target_grade']:
                    high_cross_window += event.tons
    residual = sum(e.tons for e in unloaded.values()) - processed
    require(residual >= -1e-6 and isclose(processed, sum(w['tons'] for w in windows), abs_tol=1e-6),
            'mass balance differs at shift end')
    return dict(run=run, seeds=(identity['environment_seed'], identity['actor_sampling_seed']),
                shifts=1, windows=4, empty=empty, nonempty=4-empty, squared_error=squared_error,
                out_of_band=out_of_band, failed=out_of_band + empty,
                complete_task=int(physical['complete_task']), four_compliant=int(physical['all_four_windows_compliant']),
                ore_met=int(physical['ore_target_met']), waste_met=int(physical['waste_target_met']),
                wait_seconds=physical['total_wait_seconds'], processed_tons=processed, cross_window_tons=cross_window,
                high_cross_window_tons=high_cross_window, residual_tons=max(0., residual))


def _read_arm(refs, checkpoint):
    data = {}
    run_ids = set()
    seed_panel = None
    for case in structural.SCENARIOS:
        ref = refs[case]
        report = load_reference(ref)
        require(report['scenario_id'] == case and report['policy_arm'] == 'new' and report['n_shifts'] == 100
                and report['training_state_unchanged'] and report['evaluation_optimizer_updates'] == 0
                and report['checkpoint_provenance'] == checkpoint, 'frozen s01/u32 panel differs')
        rows = [_physical(ep, manifest, Path(ref['path'])) for ep, manifest in
                zip(report['per_episode'], report['source_refs'], strict=True)]
        runs, seeds = {r['run'] for r in rows}, [r['seeds'] for r in rows]
        require(len(rows) == len(runs) == len(set(seeds)) == 100 and not run_ids.intersection(runs),
                'missing or repeated physical evaluation')
        require(seed_panel is None or seeds == seed_panel, 'common cross-scenario seed slots differ')
        run_ids.update(runs)
        seed_panel = seeds
        data[case] = rows
    return data


def _estimands(t):
    def ratio(a, b):
        return np.divide(t[a], t[b], out=np.full_like(t[a], np.nan, dtype=float), where=t[b] > 0)

    return dict(grade_rmse_pp=100*np.sqrt(ratio('squared_error', 'nonempty')),
                out_of_band_fraction_nonempty=ratio('out_of_band', 'nonempty'),
                failure_fraction_all_windows=ratio('failed', 'windows'), empty_fraction=ratio('empty', 'windows'),
                complete_task_rate=ratio('complete_task', 'shifts'), four_compliant_rate=ratio('four_compliant', 'shifts'),
                ore_target_rate=ratio('ore_met', 'shifts'), waste_target_rate=ratio('waste_met', 'shifts'),
                wait_seconds_per_shift=ratio('wait_seconds', 'shifts'),
                cross_window_tons_per_shift=ratio('cross_window_tons', 'shifts'),
                cross_window_fraction_of_processed=ratio('cross_window_tons', 'processed_tons'),
                high_grade_cross_window_tons_per_shift=ratio('high_cross_window_tons', 'shifts'),
                unprocessed_tons_at_shift_end_per_shift=ratio('residual_tons', 'shifts'))


def _scope(data, cases, draws=None):
    metrics, boot, counts = {}, {}, {}
    for arm, by_case in data.items():
        keys = [k for k in by_case[cases[0]][0] if k not in ('run', 'seeds')]
        slots = {k: np.asarray([[r[k] for r in by_case[case]] for case in cases]).sum(axis=0) for k in keys}
        totals = {k: values.sum() for k, values in slots.items()}
        counts[arm] = {k: int(totals[k]) for k in ('shifts', 'windows', 'nonempty', 'empty', 'out_of_band', 'failed')}
        metrics[arm] = {k: float(v) if np.isfinite(v) else None for k, v in _estimands(totals).items()}
        if draws is not None:
            boot[arm] = _estimands({k: values[draws].sum(axis=1) for k, values in slots.items()})
    comparison = {}
    if draws is not None:
        for name in metrics['full']:
            full, masked = (metrics[arm][name] for arm in ARMS)
            diffs = boot['ablation'][name] - boot['full'][name]
            finite = np.isfinite(diffs)
            comparison[name] = dict(ablation_minus_full=None if None in (full, masked) else masked - full,
                                    ci95=np.quantile(diffs[finite], [.025, .975]).tolist() if finite.any() else None,
                                    defined_bootstrap_draws=int(finite.sum()))
    return dict(counts=counts, estimates=metrics, paired_difference=comparison)


def paired_report(suite, phases, results, checkpoint):
    report = structural.paired_report(suite, phases, results, checkpoint)
    refs = {cfg['scenario_id']: result['report'] for cfg, result in zip(phases, results, strict=True)}
    data = dict(full=_read_arm(suite['baseline_reports'], suite['baseline_checkpoint']),
                ablation=_read_arm(refs, checkpoint))
    by_run = {arm: {r['run']: r for rows in by_case.values() for r in rows}
              for arm, by_case in data.items()}
    require(set(by_run['full']).isdisjoint(by_run['ablation']), 'physical run shared between arms')
    for row in report['rows']:
        for arm in ARMS:
            physical = by_run[arm][row[arm + '_run']]
            require(physical['seeds'] == (row['environment_seed'], row['actor_sampling_seed']),
                    'journal row differs from matched RPC slot')
            row[arm]['material'] = {k: v for k, v in physical.items() if k not in ('run', 'seeds')}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 100, (DRAWS, 100))
    report.update(metric_scopes={name: _scope(data, cases, draws) for name, cases in SCOPES.items()},
                  source_reports=dict(full=suite['baseline_reports'], ablation=refs),
                  bootstrap=dict(draws=DRAWS, seed=BOOTSTRAP_SEED, method='paired percentile',
                                 unit='common environment and actor seed slot across policies and scenarios',
                                 inference_scope='conditional on the two s01 checkpoints'))
    return report


if __name__ == '__main__':
    control = historical_sources()['s01']
    data = {'full': _read_arm(control['reports'], control['checkpoint'])}
    out = structural.REPORT.parent / HERE.parent.name / HERE.name / 'archived_full_control.json'
    result = dict(arm='Full s01/u32', status='ARCHIVED_CONTROL_ONLY', physical_shifts_added=0,
                  completion=control['completion'], checkpoint=control['checkpoint'], source_reports=control['reports'],
                  scopes={name: _scope(data, cases) for name, cases in SCOPES.items()})
    if out.exists():
        require(json.loads(out.read_bytes()) == result, 'archived control verification differs')
    else:
        write(out, result)
    print(out)
