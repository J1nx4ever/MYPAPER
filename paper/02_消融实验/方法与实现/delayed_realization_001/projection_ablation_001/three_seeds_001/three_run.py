"""Prepare, check and run the Full s01–s03 explicit window projection ablations."""

from three_plan import ENTRY, UNITS, bind, check, load_package, locations, prepare
from three_budget import LOCKS, ProjectionLedger, assert_available, authority_path, authorization, budget_snapshot
from three_report import complete_report, paired_report
from business_graph_projection_ablation_v1.runtime import runtime_scope
import projection_run as first
import ablation_run as runner


_lane = bind(runner._lane, LOCKS=LOCKS)
_intent = bind(runner._intent, ENTRY=ENTRY, authority_path=authority_path)
_start_new = bind(runner._start, UNITS=UNITS, locations=locations, _lane=_lane, _intent=_intent,
                  assert_available=assert_available, budget_snapshot=budget_snapshot,
                  authority_path=authority_path, authorization=authorization)
_controller_new = bind(runner.controller, UNITS=UNITS, _lane=_lane, _intent=_intent, AblationLedger=ProjectionLedger,
                       runtime_scope=runtime_scope, paired_report=paired_report, complete_report=complete_report)


def start(suite):
    return first._start(suite) if suite['unit'] == UNITS[0] else _start_new(suite)


def controller(suite, phases, lane_fd):
    run = first.controller if suite['unit'] == UNITS[0] else _controller_new
    run(suite, phases, lane_fd)


def ledger(suite, phases):
    factory = first.ProjectionLedger if suite['unit'] == UNITS[0] else ProjectionLedger
    return factory(suite, phases)


if __name__ == '__main__':
    main = bind(runner.main, __doc__=__doc__, UNITS=UNITS, locations=locations, load_package=load_package,
                prepare=prepare, _check=check, _start=start, controller=controller, AblationLedger=ledger)
    main()
