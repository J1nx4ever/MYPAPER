"""Extend the original projection campaign ledger by the s02 and s03 physical rosters."""

from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import three_plan as plan
else:
    import three_plan as plan

import projection_budget as original
from business_graph_summary_campaign_v1.launch import _launch_lock
from python.offline_split import JAVA_MASK, java_random_states
from weak_budget import (AblationLedger, WeakLedger, _source_jobs, authority_path, PROFILE_FIELDS,
                         SCENE_FIELDS, SEED_FIELDS)


LOCKS = original.LOCKS
require = plan.parent.require


def _rows(unit, history):
    """Keep the frozen s01 arm and every other registered or prepared roster in the collision view."""
    suite_path = Path(plan.locations(unit)['suite_path'])
    rosters = original.rosters
    read = plan.bind(rosters._rows, plan=SimpleNamespace(PLAN=suite_path.parent),
                     _prior_rows=plan.bind(rosters._prior_rows, SUITE=suite_path))
    return read(history)


def _check_suite(suite, sources, rows):
    unit = suite['unit']
    seed = suite['baseline_seed']
    require(unit in plan.NEW_UNITS and unit == f'projection-{seed}' and seed in ('s02', 's03')
            and suite['ablation_variant'] == plan.VARIANTS['projection'], 'unexpected seed or projection arm')
    source = sources[seed]
    layout = plan.locations(unit)
    jobs = suite['jobs']
    training = _source_jobs(source['training'])
    evaluation = _source_jobs(source['evaluation'])
    require(suite['campaign_id'] == layout['campaign_id'] and suite['baseline_completion'] == source['completion']
            and suite['baseline_checkpoint'] == source['checkpoint'] and suite['baseline_reports'] == source['reports']
            and len(training) == plan.TRAIN and len(evaluation) == plan.EVAL and len(jobs) == plan.CAP,
            'expected the matching Full training and fixed-u32 evaluation')
    for i, (job, template) in enumerate(zip(jobs, training + evaluation, strict=True)):
        require(job['run_index'] == layout['run_index_base'] + i and job['ordinal'] == i
                and job['actor_seed'] == suite['actor_seed']
                and job['recording_id'] == job['source_recording_id'] == f"{suite['campaign_id']}-{job['phase_id']}"
                and all(job[key] == template[key] for key in (*PROFILE_FIELDS, *SCENE_FIELDS)),
                'physical identity, phase order, training scenario or RPC configuration differs')
        if i >= plan.TRAIN:
            require(all(job[key] == template[key] for key in SEED_FIELDS),
                    'fixed u32 evaluation must match both seeds of the corresponding Full slot')

    runs = {job['run_index'] for job in jobs}
    recordings = {job['recording_id'] for job in jobs}
    require(len(recordings) == plan.parent.UPDATES + len(plan.parent.EVAL_CASES)
            and runs.isdisjoint(row.get('run_index') for row in rows)
            and recordings.isdisjoint(row.get(key) for row in rows for key in ('recording_id', 'source_recording_id')),
            'run or recording overlaps another prepared or registered campaign')
    reserved = rows + evaluation
    old_env = {row[key] for row in reserved for key in ('experiment_seed', 'environment_seed')
               if type(row.get(key)) is int and row[key] > 0}
    seeds = {seed & JAVA_MASK for seed in old_env}
    seeds.update(row[key] & JAVA_MASK for row in reserved for key in ('actor_seed', 'actor_sampling_seed')
                 if type(row.get(key)) is int and row[key] > 0)
    train_jobs = jobs[:plan.TRAIN]
    fresh = [suite['actor_seed'], *(job[key] for job in train_jobs for key in SEED_FIELDS)]
    require(all(type(seed) is int and 0 < seed <= JAVA_MASK for seed in fresh)
            and len(fresh) == len(set(fresh)) and seeds.isdisjoint(fresh),
            'training or initialization seed collides with a reserved stream')
    old_states = {state for seed in old_env for state in java_random_states(seed).values()}
    new_states = {state for job in train_jobs for state in java_random_states(job['experiment_seed']).values()}
    require(len(new_states) == 5 * plan.TRAIN and old_states.isdisjoint(new_states),
            'derived Java environment or geology stream collides')
    return dict(physical_runs=len(runs), independent_seeds=len(fresh), java_rng_states=len(new_states),
                paired_evaluation_slots=len(evaluation), historical_and_prepared_rows_checked=len(rows))


def assert_available(suites, history):
    units = [suite['unit'] for suite in suites]
    require(history['active_h2_reserved_shifts'] == 0 and len(units) == len(set(units))
            and set(units) <= set(plan.NEW_UNITS), 'unexpected projection budget scope')
    checked, earlier_jobs = {}, []
    sources = plan.historical_sources() if suites else {}
    for suite in suites:
        unit = suite['unit']
        require(suite['campaign_id'] not in history['campaigns'], 'physical projection campaign already registered')
        checked[unit] = _check_suite(suite, sources, _rows(unit, history) + earlier_jobs)
        # Check both new units against each other before either sidecar is written.
        earlier_jobs.extend(suite['jobs'])
    effective = history['maximum_total_shifts']
    gross = history['registered_gross_shifts']
    added = len(earlier_jobs)
    return dict(occupied_before=effective, registered_gross_before=gross, new_runs_checked=added,
                projected_upper_bound=effective + added, registered_gross_if_started=gross + added,
                units=checked)


def authorization(suite):
    return dict(original.authorization(suite), schema='bg128-full-no-window-projection-replication-authority-v1',
                baseline_seed=suite['baseline_seed'])


class ProjectionLedger(original.ProjectionLedger):
    __init__ = plan.bind(AblationLedger.__init__, plan=plan, authorization=authorization,
                         FORMAT='bg128-full-no-window-projection-seed-replication-budget-v1')
    _register = plan.bind(WeakLedger._register, assert_available=assert_available)

    def register(self, *, test_history=None):
        if self.entry['test_only']:
            require(test_history is not None, 'isolated registration requires an isolated history')
            self._register(test_history)
            return
        require(test_history is None, 'physical registration requires the current complete budget')
        with _launch_lock(original.rosters.SHARED_BUDGET_LOCK):
            require(not self.path.exists(), 'projection seed already registered')
            self._register(budget_snapshot())


def budget_snapshot():
    """The predecessor owns s01. Include each new seed only when its actual ledger exists."""
    history = original.budget_snapshot()
    for unit in plan.NEW_UNITS:
        if not Path(plan.locations(unit)['budget_path']).is_file():
            continue
        suite, phases = plan.load_package(unit)
        audit = assert_available([suite], history)
        current = ProjectionLedger(suite, phases).snapshot()
        history['jobs'].update(current['jobs'])
        history['campaigns'].update(current['campaigns'])
        history['maximum_total_shifts'] = audit['projected_upper_bound']
        history['registered_gross_shifts'] = audit['registered_gross_if_started']
        history['additional_reserved_shifts'] += plan.CAP
    return history
