"""Prepare, verify and run the Full s01 explicit window projection ablation."""

from pathlib import Path

from projection_plan import (CAP, ENTRY, PREPARED, REPORT, UNITS, VARIANTS, _launch_identity, bind, load_package,
                             locations, parent, prepare)
from projection_budget import (LOCKS, ProjectionLedger, assert_available, authority_path, authorization,
                               budget_snapshot)
from projection_report import paired_report
from business_graph_projection_ablation_v1.runtime import runtime_scope
from business_graph_summary_campaign_v1.plan_io import load_reference, reference
from ablation_report import complete_report
import ablation_run as runner


def check():
    unit, = UNITS
    suite, phases = load_package(unit)
    manifest = reference(PREPARED / 'launch_identity.json')
    parent.require(load_reference(manifest) == _launch_identity(suite, phases), 'launch identity has changed')
    with runtime_scope(suite) as runtime:
        runtime._check_sources(suite)
    pending = [] if Path(suite['budget_path']).is_file() else [suite]
    return dict(status='OFFLINE_CHECKED', physical_shifts=CAP, launch_identity=manifest,
                fixed_evaluation_slot_sha256=suite['fixed_evaluation_slot_sha256'],
                budget=assert_available(pending, budget_snapshot()))


_lane = bind(runner._lane, LOCKS=LOCKS)
_intent = bind(runner._intent, ENTRY=ENTRY, authority_path=authority_path)
_start = bind(runner._start, UNITS=UNITS, locations=locations, _lane=_lane, _intent=_intent,
              assert_available=assert_available, budget_snapshot=budget_snapshot,
              authority_path=authority_path, authorization=authorization)
_summary = bind(complete_report, UNITS=UNITS, VARIANTS=VARIANTS, REPORT=REPORT, locations=locations)
controller = bind(runner.controller, UNITS=UNITS, _lane=_lane, _intent=_intent, AblationLedger=ProjectionLedger,
                  runtime_scope=runtime_scope, paired_report=paired_report, complete_report=_summary)


if __name__ == '__main__':
    main = bind(runner.main, UNITS=UNITS, locations=locations, load_package=load_package, prepare=prepare,
                _check=check, _start=_start, controller=controller, AblationLedger=ProjectionLedger)
    main()
