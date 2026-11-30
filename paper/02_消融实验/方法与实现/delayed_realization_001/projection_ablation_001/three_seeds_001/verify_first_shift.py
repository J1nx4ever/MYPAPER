"""Audit the first physical receipt against the corresponding archived Full scene."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from three_plan import PLAN, REPORT, UNITS, historical_sources, load_package, reference
from business_graph_summary_campaign_v1.plan_io import load_reference
from grade_event_memory_v1.events import build_memory
from grade_event_memory_v1.journal import read_journal


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    suite, phases = load_package(UNITS[0])
    job = phases[0]['jobs'][0]
    source = historical_sources()['s01']['training'][0]['jobs'][0]
    run = job['run_index']
    output = Path(suite['python_output'])
    claim = output / 'control/java_claims' / f'run_{run}.once.claim'
    folder = Path(job['python_output']) / 'episodes' / f'run_{run}'
    receipt_path = folder / 'material_receipt.json'
    receipt = read(receipt_path)
    ident = receipt['identity']
    phase_ref = suite['phase_configs'][0]
    require(receipt['normal_completion'] and receipt['four_windows'] == 4 and receipt['transitions'] > 0
            and ident['run_index'] == run and ident['recording_id'] == job['recording_id']
            and ident['environment_seed'] == job['experiment_seed']
            and ident['actor_sampling_seed'] == job['actor_sampling_seed']
            and receipt['phase_config'] == phase_ref and ident['config_sha256'] == phase_ref['sha256']
            and reference(phase_ref['path']) == phase_ref, 'first physical receipt differs')
    properties = dict(line.split('=', 1) for line in claim.read_text().splitlines())
    require(properties['config_sha256'] == properties['snapshot_sha256'] == ident['config_sha256']
            and int(properties['run_index']) == run and properties['campaign_id'] == suite['campaign_id'],
            'Java receipt differs')
    raw = receipt['raw_receipt']
    require(read(folder / 'receipt.json') == raw, 'raw receipt differs')
    episode, = read(folder / 'episodes.json')
    require(reference(folder/'episodes.json')['sha256'] == raw['dataset_files']['episodes.json'],
            'RPC dataset integrity check failed')
    actual = episode['start_info']['reward_components']
    expected = source['expected_rpc_config']
    control_folder = Path(source['python_output']) / 'episodes' / f"run_{source['run_index']}"
    control_ref = reference(control_folder / 'episodes.json')
    control, = load_reference(control_ref)
    control_rpc = control['start_info']['reward_components']
    require(control_ref['sha256'] == read(control_folder / 'receipt.json')['dataset_files']['episodes.json'],
            'archived Full RPC episode differs')
    require(job['scene_id'] == source['scene_id'] and job['expected_rpc_config'] == expected
            and all(actual.get(k) == control_rpc.get(k) == v for k, v in expected.items()),
            'AnyLogic START config differs from Full')
    journal_ref = receipt['references']['journal']
    journal = read_journal(journal_ref['path'])
    require(journal.header['source_kind'] == 'actual_anylogic' and journal.file_sha256 == journal_ref['sha256']
            and journal.header['config_sha256'] == phase_ref['sha256'] and journal.header['run_index'] == run
            and len(build_memory(journal.events).settlements) == 4, 'invalid actual settlements')
    init_ref = reference(Path(suite['arms'][0]['python_output']) / 'initialization_comparison.json')
    init = load_reference(init_ref)
    require(all(init['checks'].values()) and init['checks']['fresh_u0'] and init['checks']['empty_optimizers'],
            'fresh model or optimizer invariant differs')
    with sqlite3.connect(Path(suite['budget_path']).as_uri() + '?mode=ro', uri=True) as con:
        counts = dict(con.execute('select status,count(*) from slots group by status'))
        require(con.execute('select status from slots where run=?', (run,)).fetchone() == ('COMPLETE',),
                'first physical receipt is not sealed in ledger')
    model = load_reference(reference(REPORT / 'physical_model_verification.json'))
    build = Path.home() / '.AnyLogicUniversity/Workspace8.8' / (Path(model['model']['path']).stem + '_BUILD')
    java = build / 'src.generated/fusion/Baseline1CampaignPlan.java'
    require(Path(model['java_helper']['path']).read_text().rstrip() in java.read_text(), 'compiled helper differs')
    result = dict(verified_at=datetime.now(timezone.utc).isoformat(), campaign=suite['campaign_id'],
                  first_completed=run, matching_full_training_scene_run=source['run_index'],
                  source_scene=source['scene_id'], archived_full_rpc=control_ref, rpc_fields_equal_to_full=len(expected),
                  environment_seed=ident['environment_seed'], actor_sampling_seed=ident['actor_sampling_seed'],
                  recording_id=job['recording_id'], transitions=receipt['transitions'], actual_settlements=4,
                  physical_source=journal.header['source_kind'], panel=reference(PLAN/'prepared_001/launch_identity.json'),
                  phase_config=phase_ref, actor=receipt['references']['actor'], java_claim=reference(claim),
                  receipt=reference(receipt_path), journal=journal_ref, initialization=init_ref,
                  isolated_build=reference(build/'classes/fusion/RL_Training.class'), s01_ledger_counts=counts,
                  model=model['model'], protected_ppo_core=reference(suite['protected_core']['path']))
    audit = REPORT/'launch_confirmed.json'
    if not audit.exists():
        with audit.open('x', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write('\n')
    print(json.dumps({k:result[k] for k in ('first_completed','rpc_fields_equal_to_full','transitions',
                                          'actual_settlements','s01_ledger_counts')}))


if __name__ == '__main__':
    main()
