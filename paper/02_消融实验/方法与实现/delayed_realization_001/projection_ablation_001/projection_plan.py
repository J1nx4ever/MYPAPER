"""Freeze one Full s01 retraining arm against the archived seven-scenario u32 panel."""

import csv
from inspect import getmodule
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FunctionType, ModuleType

PLAN = Path(__file__).resolve().parent
GRAPH = PLAN.parents[1]
ROOT = GRAPH.parents[2]
sys.path.insert(0, str(GRAPH / 'gat_weak_ablation_001'))

import weak_plan as weak
from weak_plan import CAP, EVAL, GOLDEN_EVAL_SHA, RPC_PORT, TRAIN, bind, historical_sources, parent, previous, replica
from business_graph_summary_campaign_v1.plan_io import load_reference, reference

UNITS = ('projection-s01',)
VARIANTS = {'projection': 'full_no_window_projection'}
FIRST_RUN = 10100001
ALP_RUNS = CAP
ENTRY = PLAN / 'projection_run.py'
PREPARED = PLAN / 'prepared_001'
REPORT = ROOT / 'reports' / PLAN.relative_to(ROOT / 'change_plans')


def locations(unit):
    parent.require(unit in UNITS, 'unrecognized Full projection arm')
    campaign = 'bg128-full-no-window-projection-20261128-s01'
    output = ROOT / 'runs' / campaign
    return dict(campaign_id=campaign, python_output=str(output), material_root=str(output.with_name(campaign + '_materials')),
                control_directory=str(output / 'control'), budget_path=str(output / 'budget.sqlite'),
                report_directory=str(REPORT / unit), suite_path=str(PREPARED / 'suite.json'),
                run_index_base=FIRST_RUN, rpc_port=RPC_PORT)


def documents(unit, sources):
    from business_graph_projection_ablation_v1.models import architecture_contract

    build = bind(previous.documents, VARIANTS=VARIANTS, locations=locations, architecture_contract=architecture_contract)
    settings, phases = build(unit, sources)
    parent.require(weak.eval_sha(phases) == GOLDEN_EVAL_SHA, 'original Full fixed panel differs')
    baseline = sources['s01']['suite']['learner_config']
    parent.require(dict(settings['learner_config'], seed=baseline['seed']) == baseline,
                   'Full learner or optimization settings differ')
    settings.update(schema='bg128-full-window-projection-ablation-v1', fixed_evaluation_slot_sha256=GOLDEN_EVAL_SHA)
    return settings, phases


def _pins(sources):
    from business_graph_projection_ablation_v1.runtime import source_files
    from projection_budget import previous as recovered_inference, rosters

    files = set(source_files())
    files.update(PLAN / name for name in ('projection_run.py', 'projection_plan.py', 'projection_budget.py',
                                          'projection_report.py'))
    files.update((weak.PLAN / 'weak_plan.py', weak.PLAN / 'weak_budget.py'))
    files.update(_budget_files(recovered_inference, rosters))
    return dict(previous._pins(sources), **{str(path): parent.sha(path) for path in files})


def _budget_files(*roots):
    """Trace project imports from the effective ledger and the prepared-roster reader."""
    pending = list(roots)
    seen = set()
    files = set()
    while pending:
        module = pending.pop()
        if module is None or module in seen:
            continue
        seen.add(module)
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.suffix != '.py' or path.name == '__init__.py' or not path.is_relative_to(ROOT.parents[1]):
            continue
        files.add(path)
        for value in vars(module).values():
            if isinstance(value, ModuleType):
                pending.append(value)
            elif isinstance(value, (FunctionType, type)):
                pending.append(getmodule(value))
    return files


def load_package(unit, sources=None):
    load = bind(previous.load_package, documents=documents, _pins=_pins, historical_sources=historical_sources)
    suite, phases = load(unit, sources)
    with Path(suite['master_plan']['path']).open(encoding='utf-8', newline='') as stream:
        expected = [{key: str(job[key]) for key in parent.COLUMNS} for job in suite['jobs']]
        parent.require(list(csv.DictReader(stream)) == expected, 'Java physical run roster differs')
    check_java_binding(suite)
    return suite, phases


def check_java_binding(suite):
    """Rebuild the published bridge from the actual suite, entry script and master bytes."""
    master = PREPARED / 'master_plan.csv'
    table = PREPARED / 'scenarios.csv'
    with TemporaryDirectory(prefix='projection-java-binding-') as scratch:
        directory = Path(scratch)
        helper = bind(previous._render_helper, ENTRY=ENTRY)(suite, suite['jobs'], master, directory)
        rebuilt = previous._replace_once(helper.read_text(encoding='utf-8'), str(directory / table.name), str(table))
        parent.require(rebuilt.encode('utf-8') == Path(suite['java_helper']['path']).read_bytes()
                       and (directory / table.name).read_bytes() == table.read_bytes(),
                       'published Java suite, bridge SHA or sidecar binding differs')


def _launch_identity(suite, phases, *, suite_ref=None):
    refs = suite['phase_configs']
    return dict(
        campaign_id=suite['campaign_id'], unit=suite['unit'], baseline_seed=suite['baseline_seed'],
        suite=suite_ref or reference(suite['suite_path']), ablation=suite['ablation'], physical_shifts=CAP,
        training_shifts=TRAIN, evaluation_shifts=EVAL, training_updates=parent.UPDATES, rpc_port=RPC_PORT,
        fixed_evaluation_slot_sha256=GOLDEN_EVAL_SHA, baseline_completion=suite['baseline_completion'],
        python_output=suite['python_output'], anylogic_event_root=suite['material_root'],
        first=next(parent._identity_rows(phases, refs)), first_run=FIRST_RUN, last_run=FIRST_RUN + CAP - 1,
        identities=suite['identities'], java_helper=suite['java_helper'],
        phases=[dict(parent._phase_entry(cfg, ref), recording_id=cfg['recording_id'],
                     material_event_directory=cfg['jobs'][0]['material_event_directory'],
                     first_run=cfg['jobs'][0]['run_index'], last_run=cfg['jobs'][-1]['run_index'])
                for cfg, ref in zip(phases, refs, strict=True)])


def _stage(directory, settings, phases, sources):
    """Build and compile against staging paths, then bind the two CSV paths to the published directory."""
    def final_ref(path):
        return dict(path=str(PREPARED / path.relative_to(directory)), sha256=parent.sha(path))

    refs = []
    for phase in phases:
        path = directory / 'configs' / (phase['phase_id'] + '.json')
        parent.write(path, phase)
        refs.append(final_ref(path))
    jobs = [job for phase in phases for job in phase['jobs']]
    master, identities = (directory / name for name in ('master_plan.csv', 'identities.csv'))
    parent._write_rows(master, parent.COLUMNS, jobs)
    parent._write_rows(identities, parent.IDENTITY_COLUMNS, parent._identity_rows(phases, refs))
    helper = bind(previous._render_helper, ENTRY=ENTRY)(settings, jobs, master, directory)
    java = replica._java_check(directory, RPC_PORT)
    table = directory / 'scenarios.csv'
    source = helper.read_text(encoding='utf-8')
    for path in (master, table):
        source = previous._replace_once(source, str(path), str(PREPARED / path.name))
    parent.require(str(directory) not in source, 'temporary path remains in published Java')
    helper.write_text(source, encoding='utf-8')
    stored = dict(settings, phase_configs=refs, source_pins=_pins(sources), master_plan=final_ref(master),
                  scenario_table=final_ref(table), java_helper=final_ref(helper), identities=final_ref(identities),
                  java_validation=java)
    suite_path = directory / 'suite.json'
    parent.write(suite_path, stored)
    manifest = _launch_identity(stored, phases, suite_ref=final_ref(suite_path))
    parent.write(directory / 'launch_identity.json', manifest)


def prepare():
    from projection_budget import assert_available, budget_snapshot

    parent.require(not PREPARED.exists() and parent.sha(parent.CORE) == parent.PROTECTED_SHA,
                   'existing preparation or changed protected PPO core')
    sources = historical_sources()
    settings, phases = documents(UNITS[0], sources)
    parent.require(all(not Path(settings[key]).exists() for key in ('python_output', 'material_root')),
                   'physical run evidence already exists')
    expanded = dict(settings, jobs=[job for phase in phases for job in phase['jobs']])
    budget = assert_available([expanded], budget_snapshot())
    with TemporaryDirectory(prefix='.projection-package-', dir=PLAN) as staging:
        directory = Path(staging) / PREPARED.name
        _stage(directory, settings, phases, sources)
        directory.rename(PREPARED)
    suite, configs = load_package(UNITS[0], sources)
    launch = reference(PREPARED / 'launch_identity.json')
    parent.require(load_reference(launch) == _launch_identity(suite, configs), 'launch manifest differs')
    java = replica._java_check(PREPARED, RPC_PORT)
    parent.require(parent.sha(parent.CORE) == parent.PROTECTED_SHA, 'protected PPO core changed')
    result = dict(status='PASS_OFFLINE_NO_LISTENER', launch_identity=launch, budgets=budget,
                  java_validation=java, fixed_evaluation_slots=EVAL, fixed_evaluation_slot_sha256=GOLDEN_EVAL_SHA,
                  protected_core=reference(parent.CORE), simulation_started=False, budget_registered=False)
    parent.write(REPORT / 'configuration_verification.json', result)
    return result
