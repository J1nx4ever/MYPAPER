"""Freeze the s02/s03 projection ablations and assemble a three-seed AnyLogic plan."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

PLAN = Path(__file__).resolve().parent
sys.path.insert(0, str(PLAN.parent))
import projection_plan as first
from projection_plan import (CAP, EVAL, GOLDEN_EVAL_SHA, RPC_PORT, TRAIN, VARIANTS, bind, load_reference,
                             parent, previous, reference, replica, weak)

sys.path.insert(0, str(weak.PLAN / 'seed_replication_001'))
import replication_plan as replicated
from replication_plan import historical_sources
from business_graph_projection_ablation_v1.models import architecture_contract
from business_graph_projection_ablation_v1.runtime import runtime_scope

UNITS = ('projection-s01', 'projection-s02', 'projection-s03')
NEW_UNITS = UNITS[1:]
FIRST_RUN = {'projection-s02': 10102001, 'projection-s03': 10104001}
PREPARED = PLAN / 'prepared_001'
ENTRY = PLAN / 'three_run.py'
REPORT = first.REPORT / PLAN.name
ALP_RUNS = CAP * len(UNITS)
FIRST_MANIFEST = dict(path=str(first.PREPARED / 'launch_identity.json'),
                      sha256='53c72a9fd82c8b5b582d7decf8d557af7c3c2e0dc70da2de08269fc24db5941b')


def locations(unit):
    if unit == UNITS[0]:
        return first.locations(unit)
    parent.require(unit in NEW_UNITS, 'unknown projection ablation training schedule')
    seed = unit.rsplit('-', 1)[1]
    campaign = f'bg128-full-no-window-projection-20261128-{seed}'
    output = first.ROOT / 'runs' / campaign
    return dict(campaign_id=campaign, python_output=str(output), control_directory=str(output / 'control'),
                budget_path=str(output / 'budget.sqlite'), material_root=str(output.with_name(campaign + '_materials')),
                report_directory=str(REPORT / unit), suite_path=str(PREPARED / unit / 'suite.json'),
                run_index_base=FIRST_RUN[unit], rpc_port=RPC_PORT)


def documents(unit, sources):
    parent.require(unit in NEW_UNITS, 's01 is read from the previously frozen package')
    seed = unit.rsplit('-', 1)[1]
    build = bind(previous.documents, VARIANTS=VARIANTS, locations=locations, architecture_contract=architecture_contract)
    settings, phases = build(unit, sources)
    baseline = sources[seed]['suite']['learner_config']
    parent.require(dict(settings['learner_config'], seed=baseline['seed']) == baseline
                   and weak.eval_sha(phases) == GOLDEN_EVAL_SHA,
                   'Full learner settings or shared seven-scenario paired panel differs')
    settings.update(schema='bg128-full-projection-three-seeds-v1', fixed_evaluation_slot_sha256=GOLDEN_EVAL_SHA,
                    source_completion=sources[seed]['completion'])
    return settings, phases


def _pins(sources):
    paths = (replicated.PLAN / 'replication_plan.py', PLAN / 'three_plan.py', ENTRY,
             PLAN / 'three_budget.py', PLAN / 'three_report.py')
    return dict(first._pins(sources), **{str(p): parent.sha(p) for p in paths})


def _launch_identity(suite, phases, *, suite_ref=None):
    build = bind(first._launch_identity, FIRST_RUN=suite['run_index_base'])
    return build(suite, phases, suite_ref=suite_ref)


def load_package(unit, sources=None):
    if unit == UNITS[0]:
        original = load_reference(FIRST_MANIFEST)
        suite, phases = first.load_package(unit, sources)
        parent.require(original == first._launch_identity(suite, phases), 'original s01 launch identity differs')
        return suite, phases
    folder = Path(locations(unit)['suite_path']).parent
    binding = bind(first.check_java_binding, PREPARED=folder, ENTRY=ENTRY)
    load = bind(first.load_package, documents=documents, historical_sources=historical_sources, _pins=_pins,
                check_java_binding=binding)
    suite, phases = load(unit, sources)
    parent.require(load_reference(reference(folder / 'launch_identity.json')) == _launch_identity(suite, phases),
                   'individual seed launch identity differs')
    return suite, phases


def _stage_unit(directory, settings, phases, sources):
    make = bind(first._stage, PREPARED=Path(settings['suite_path']).parent, ENTRY=ENTRY,
                _pins=_pins, _launch_identity=_launch_identity)
    make(directory, settings, phases, sources)


def _combined(identities):
    return bind(previous._combined_source, ALP_RUNS=ALP_RUNS)(identities)


def _inventory(refs, helper_ref):
    return dict(schema='full-window-projection-three-seed-launch-v1', order=list(UNITS), launch_identities=refs,
                physical_shifts=ALP_RUNS, training_shifts=TRAIN * len(UNITS), evaluation_shifts=EVAL * len(UNITS),
                training_updates=parent.UPDATES * len(UNITS), rpc_port=RPC_PORT,
                fixed_evaluation_slot_sha256=GOLDEN_EVAL_SHA, java_helper=helper_ref)


def _stage_combined(stage):
    # Point the compiler probe to the staging copies, then publish the exact frozen absolute paths.
    manifests = [FIRST_MANIFEST]
    staged_identities = [load_reference(FIRST_MANIFEST)]
    for unit in NEW_UNITS:
        directory = stage / unit
        file = directory / 'launch_identity.json'
        manifests.append(dict(path=str(PREPARED / unit / file.name), sha256=parent.sha(file)))
        identity = load_reference(reference(file))
        staged_identities.append(dict(identity, java_helper=reference(directory / 'Baseline1CampaignPlan.java'),
                                      suite=reference(directory / 'suite.json')))
    source = _combined(staged_identities)
    helper = stage / 'Baseline1CampaignPlan.java'
    with TemporaryDirectory(prefix='projection-combined-java-') as scratch:
        probe = Path(scratch) / helper.name
        probe.write_text(source.replace(str(PREPARED) + '/', str(stage) + '/'), encoding='utf-8')
        bind(previous._verify_combined, ALP_RUNS=ALP_RUNS)(probe, staged_identities)
    helper.write_text(source, encoding='utf-8')
    inventory = _inventory(manifests, dict(path=str(PREPARED / helper.name), sha256=parent.sha(helper)))
    parent.write(stage / 'launch_identity.json', inventory)


def _current_budget(suites):
    from projection_budget import assert_available as check_first
    from three_budget import assert_available, budget_snapshot

    history = budget_snapshot()
    pending = [suite for suite in suites if not Path(suite['budget_path']).is_file()]
    old = [suite for suite in pending if suite['unit'] == UNITS[0]]
    new = [suite for suite in pending if suite['unit'] in NEW_UNITS]
    return dict(first=check_first(old, history), extension=assert_available(new, history),
                current_effective=history['maximum_total_shifts'],
                current_gross=history['registered_gross_shifts'], remaining_planned_shifts=len(pending) * CAP,
                effective_if_all_started=history['maximum_total_shifts'] + len(pending) * CAP,
                gross_if_all_started=history['registered_gross_shifts'] + len(pending) * CAP)


def check():
    sources = historical_sources()
    refs = [FIRST_MANIFEST, *(reference(PREPARED / unit / 'launch_identity.json') for unit in NEW_UNITS)]
    helper = PREPARED / 'Baseline1CampaignPlan.java'
    manifest = reference(PREPARED / 'launch_identity.json')
    identities = [load_reference(ref) for ref in refs]
    parent.require(load_reference(manifest) == _inventory(refs, reference(helper))
                   and helper.read_text(encoding='utf-8') == _combined(identities), 'combined launch binding differs')
    suites = []
    for unit in UNITS:
        suite, _ = load_package(unit, sources)
        with runtime_scope(suite) as runtime:
            runtime._check_sources(suite)
        suites.append(suite)
    bind(previous._verify_combined, ALP_RUNS=ALP_RUNS)(helper, identities)
    return dict(status='OFFLINE_CHECKED', protected_core=reference(parent.CORE), physical_shifts=ALP_RUNS,
                compiled_java_indices=ALP_RUNS, launch_identity=manifest, budget=_current_budget(suites))


def prepare():
    parent.require(not PREPARED.exists() and parent.sha(parent.CORE) == parent.PROTECTED_SHA,
                   'existing three-seed preparation or changed PPO core')
    sources = historical_sources()
    suite, _ = load_package(UNITS[0], sources)
    work = [documents(unit, sources) for unit in NEW_UNITS]
    expanded = [suite, *(dict(settings, jobs=[j for phase in phases for j in phase['jobs']])
                         for settings, phases in work)]
    parent.require(not any(Path(s[key]).exists() for s in expanded for key in ('python_output', 'material_root')),
                   'physical output already exists for the combined launch')
    _current_budget(expanded)
    with TemporaryDirectory(prefix='.projection-three-', dir=PLAN) as tmp:
        stage = Path(tmp) / PREPARED.name
        for settings, phases in work:
            _stage_unit(stage / settings['unit'], settings, phases, sources)
        _stage_combined(stage)
        stage.rename(PREPARED)
    result = dict(check(), simulation_started=False, budget_registered=False, added_physical_shifts=0)
    parent.write(REPORT / 'configuration_verification.json', result)
    return result
