"""Traditional Full Rescheduling Baseline over all unfinished movable operations."""

from dataclasses import dataclass
import time
from typing import Any, Dict, Sequence

import networkx as nx

from src.disruptions.disruption_event import DisruptionEvent
from src.rescheduling.affected_operation_selector import (
    OperationClassificationResult,
    classify_operations_at_reschedule_time,
)
from src.rescheduling.frozen_operation_manager import FrozenOperationManager
from src.rescheduling.graph_impact_analyzer import (
    GraphImpactReport,
    analyze_graph_disruption_impact,
)
from src.rescheduling.repair_optimizer import (
    RepairOptimizationOutcome,
    optimize_operation_subset,
)
from src.rescheduling.rescheduling_config import ReschedulingConfig
from src.rescheduling.schedule_repair import (
    ReschedulingValidationReport,
    validate_rescheduled_solution,
)
from src.scheduling.metrics import ScheduleMetrics
from src.scheduling.schedule_builder import BuiltSchedule, ScheduledOperation


@dataclass
class FullReschedulingResult:
    """Complete output of traditional Full Rescheduling over all non-completed/non-midflight ops."""

    schedule: BuiltSchedule
    metrics: ScheduleMetrics
    validation: ReschedulingValidationReport
    impact_report: GraphImpactReport
    classification: OperationClassificationResult
    movable_ops: Sequence[str]
    immutable_ops: Dict[str, ScheduledOperation]
    optimization_outcome: RepairOptimizationOutcome
    runtime_seconds: float


def run_full_rescheduling(
    graph: nx.DiGraph,
    baseline_ops: Sequence[ScheduledOperation],
    events: Sequence[DisruptionEvent],
    ctx: Dict[str, Any],
    config: ReschedulingConfig,
    schedule_id: str = "SCH_RESCHED_FULL",
) -> FullReschedulingResult:
    """Re-optimize ALL unfinished movable operations cleanly using the exact same constraints & estimator."""
    t0 = time.perf_counter()
    t_resched = (
        float(config.rescheduling_time)
        if config.rescheduling_time is not None
        else min((float(e.event_start_time) for e in events), default=0.0)
    )

    impact_report = analyze_graph_disruption_impact(
        graph=graph,
        baseline_ops=baseline_ops,
        events=events,
        rescheduling_time=t_resched,
        interruption_policy=config.interruption_policy,
    )
    classification = classify_operations_at_reschedule_time(
        baseline_ops=baseline_ops,
        impact_report=impact_report,
    )

    manager = FrozenOperationManager.from_classification(baseline_ops, classification)
    immutable_ops = manager.get_fixed_ops_for_full()
    movable_ops = sorted(
        manager.get_full_movable_ops(),
        key=lambda oid: (
            classification.by_operation[oid].planned_start,
            classification.by_operation[oid].planned_end,
            oid,
        ),
    )
    baseline_by_op = {op.operation_id: op for op in baseline_ops}

    # Traditional full rescheduling imposes NO frozen constraints and ZERO stability penalty
    opt_outcome = optimize_operation_subset(
        schedule_id=schedule_id,
        scenario_id=config.scenario_id,
        algorithm_name="FULL_RESCHEDULING_BASELINE",
        subset_ops=movable_ops,
        fixed_ops=immutable_ops,
        frozen_ops_for_validation=None,
        immutable_ops=immutable_ops,
        classification=classification,
        baseline_by_op=baseline_by_op,
        machine_outages=impact_report.machine_outages,
        ctx=ctx,
        config=config,
        change_penalty_weight=0.0,
    )

    runtime_s = round(time.perf_counter() - t0, 4)
    built = BuiltSchedule(
        schedule_id=opt_outcome.best_schedule.schedule_id,
        scenario_id=opt_outcome.best_schedule.scenario_id,
        algorithm=opt_outcome.best_schedule.algorithm,
        machine_strategy="full_reoptimization",
        schedule_version="14.0",
        operations=opt_outcome.best_schedule.operations,
        runtime_seconds=runtime_s,
        fallback_count=opt_outcome.best_schedule.fallback_count,
    )

    validation, metrics = validate_rescheduled_solution(
        built=built,
        ctx=ctx,
        machine_outages=impact_report.machine_outages,
        immutable_ops=immutable_ops,
        frozen_ops=None,
        rescheduling_time=classification.rescheduling_time,
        interruption_policy=classification.interruption_policy,
    )
    if not validation.is_feasible:
        raise RuntimeError(f"Full rescheduler produced infeasible schedule: {validation.errors}")

    return FullReschedulingResult(
        schedule=built,
        metrics=metrics,
        validation=validation,
        impact_report=impact_report,
        classification=classification,
        movable_ops=movable_ops,
        immutable_ops=immutable_ops,
        optimization_outcome=opt_outcome,
        runtime_seconds=runtime_s,
    )
