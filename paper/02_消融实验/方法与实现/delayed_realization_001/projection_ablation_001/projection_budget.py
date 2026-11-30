"""Keep the Full s01 evaluation pairing and reserve fresh physical training identities."""

from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import projection_plan as plan
else:
    import projection_plan as plan

from business_graph_summary_campaign_v1.launch import _launch_lock
from change_plans.token_attention_001.business_graph_summary_009.reinforce_comparison_001 import budget as rosters
from change_plans.token_attention_001.business_graph_summary_009.reinforce_comparison_001.ppo_steps_matched_001.paired_inference_001.recovery_001 import budget as previous
from python.offline_split import JAVA_MASK, java_random_states
import weak_budget


LOCKS = previous.LOCKS
authority_path = weak_budget.authority_path
require = plan.parent.require
_suite_path = Path(plan.locations(plan.UNITS[0])['suite_path'])
# Include inline suites, sidecar rosters, launch manifests, recovered slots and H2.
# Exclude only this package so verifying its frozen files does not collide with itself.
_rows = plan.bind(rosters._rows, plan=SimpleNamespace(PLAN=plan.PREPARED),
                  _prior_rows=plan.bind(rosters._prior_rows, SUITE=_suite_path))
_check_slots = plan.bind(weak_budget._check_slots, plan=plan)


def assert_available(suites, history):
    require(history['active_h2_reserved_shifts'] == 0 and len(suites) <= 1,
            'projection ablation requires the s01 arm and the current H2 budget policy')
    before = history['maximum_total_shifts']
    gross_before = history.get('registered_gross_shifts', before)
    audit = dict(occupied_before=before, registered_gross_before=gross_before,
                 projected_upper_bound=before, registered_gross_if_started=gross_before,
                 new_runs_checked=0, new_initialization_and_training_seeds_checked=0,
                 new_java_rng_states_checked=0)
    if not suites:
        return audit
    suite, = suites
    require(suite['unit'] == plan.UNITS[0] and suite['ablation_variant'] == plan.VARIANTS['projection']
            and suite['campaign_id'] not in history['campaigns'], 'unexpected or already registered arm')
    source = plan.historical_sources()['s01']
    training = weak_budget._source_jobs(source['training'])
    evaluation = weak_budget._source_jobs(source['evaluation'])
    recordings = _check_slots(suite, training, evaluation)
    jobs = suite['jobs']
    new_runs = {job['run_index'] for job in jobs}
    rows = _rows(history)
    require(len(new_runs) == plan.CAP and new_runs.isdisjoint(row.get('run_index') for row in rows)
            and recordings.isdisjoint(row.get(key) for row in rows
                                      for key in ('recording_id', 'source_recording_id')),
            'physical run or recording overlaps a historical or prepared identity')

    # The paired panel is the sole intentional reuse. Every training stream and
    # the initialization must be fresh across seed types and Java's 48-bit aliases.
    reserved = rows + evaluation
    env_fields = ('experiment_seed', 'environment_seed')
    old_env = {row[key] for row in reserved for key in env_fields
               if type(row.get(key)) is int and row[key] > 0}
    old_seeds = {seed & JAVA_MASK for seed in old_env}
    old_seeds.update(row[key] & JAVA_MASK for row in reserved for key in ('actor_sampling_seed', 'actor_seed')
                     if type(row.get(key)) is int and row[key] > 0)
    train_jobs = jobs[:plan.TRAIN]
    fresh = [suite['actor_seed'], *(job[key] for job in train_jobs for key in weak_budget.SEED_FIELDS)]
    require(all(type(seed) is int and 0 < seed <= JAVA_MASK for seed in fresh)
            and len(fresh) == len(set(fresh)) and old_seeds.isdisjoint(fresh),
            'initialization, training environment or sampled-action seed collides')
    old_states = {state for seed in old_env for state in java_random_states(seed).values()}
    fresh_states = {state for job in train_jobs for state in java_random_states(job['experiment_seed']).values()}
    require(len(fresh_states) == 5 * plan.TRAIN and old_states.isdisjoint(fresh_states),
            'training Java environment or geology stream collides')
    return dict(audit, projected_upper_bound=before + plan.CAP, registered_gross_if_started=gross_before + plan.CAP,
                new_runs_checked=len(new_runs), new_initialization_and_training_seeds_checked=len(fresh),
                new_java_rng_states_checked=len(fresh_states), registered_and_prepared_rows_checked=len(rows),
                matched_full_s01_evaluation_slots=len(evaluation))


def authorization(suite):
    return dict(weak_budget.authorization(suite), schema='bg128-full-no-window-projection-authority-v1',
                variant=suite['ablation_variant'], baseline=suite['baseline_completion'])


class ProjectionLedger(weak_budget.WeakLedger):
    __init__ = plan.bind(weak_budget.AblationLedger.__init__, plan=plan, authorization=authorization,
                         FORMAT='bg128-full-no-window-projection-budget-v1')
    _register = plan.bind(weak_budget.WeakLedger._register, assert_available=assert_available)

    def register(self, *, test_history=None):
        if self.entry['test_only']:
            require(test_history is not None, 'isolated registration needs its own history')
            self._register(test_history)
            return
        require(test_history is None, 'physical registration must use the current merged history')
        with _launch_lock(rosters.SHARED_BUDGET_LOCK):
            require(not self.path.exists(), 'projection ablation is already registered')
            self._register(previous.budget_snapshot())


def budget_snapshot():
    """Preserve the historical effective and gross totals, adding only real registrations."""
    history = previous.budget_snapshot()
    unit, = plan.UNITS
    if Path(plan.locations(unit)['budget_path']).is_file():
        suite, phases = plan.load_package(unit)
        audit = assert_available([suite], history)
        current = ProjectionLedger(suite, phases).snapshot()
        history['campaigns'].update(current['campaigns'])
        history['jobs'].update(current['jobs'])
        history['maximum_total_shifts'] = audit['projected_upper_bound']
        history['registered_gross_shifts'] = audit['registered_gross_if_started']
        history['additional_reserved_shifts'] += plan.CAP
    return history
