
"""Graph-Guided Selective Rescheduler
(Genome impact -> conflict expansion -> subset optimization).
"""

from dataclasses import dataclass
import time
from typing import Any, Dict, Sequence

import networkx as nx

from src.disruptions.disruption_event import DisruptionEvent
from src.rescheduling.affected_operation_selector import (
    OperationClassificationResult,
    classify_operations_at_reschedule_time,
)
from src.rescheduling.graph_impact_analyzer import (
    GraphImpactReport,
    analyze_graph_disruption_impact,
)
from src.rescheduling.repair_optimizer import (
    RepairOptimizationOutcome,
    optimize_operation_subset,
)
from src.rescheduling.multiobjective_repair_optimizer import (
    MultiObjectiveRepairOutcome,
    optimize_operation_subset_multiobjective,
)
from src.rescheduling.repair_set_builder import (
    RepairSetResult,
    build_selective_repair_set,
)
from src.rescheduling.rescheduling_config import ReschedulingConfig
from src.rescheduling.schedule_repair import (
    ReschedulingValidationReport,
    validate_rescheduled_solution,
)
from src.scheduling.metrics import ScheduleMetrics
from src.scheduling.schedule_builder import BuiltSchedule, ScheduledOperation


@dataclass
class SelectiveReschedulingResult:
    """Complete output and traceability record of Graph-Guided Selective Rescheduling."""

    schedule: BuiltSchedule
    metrics: ScheduleMetrics
    validation: ReschedulingValidationReport
    impact_report: GraphImpactReport
    classification: OperationClassificationResult
    repair_set_result: RepairSetResult
    optimization_outcome: RepairOptimizationOutcome | MultiObjectiveRepairOutcome
    runtime_seconds: float


def run_selective_rescheduling(
    graph: nx.DiGraph,
    baseline_ops: Sequence[ScheduledOperation],
    events: Sequence[DisruptionEvent],
    ctx: Dict[str, Any],
    config: ReschedulingConfig,
    schedule_id: str = "SCH_RESCHED_SELECTIVE",
) -> SelectiveReschedulingResult:
    """Execute Graph-Guided Selective Schedule Repair with controlled scope expansion."""

    t0 = time.perf_counter()

    t_resched = (
        float(config.rescheduling_time)
        if config.rescheduling_time is not None
        else min((float(e.event_start_time) for e in events), default=0.0)
    )

    # 1. Manufacturing Genome disruption impact analysis
    impact_report = analyze_graph_disruption_impact(
        graph=graph,
        baseline_ops=baseline_ops,
        events=events,
        rescheduling_time=t_resched,
        interruption_policy=config.interruption_policy,
    )

    # 2. Classify operations at decision time
    classification = classify_operations_at_reschedule_time(
        baseline_ops=baseline_ops,
        impact_report=impact_report,
    )

    # 3. Build selective repair set with conflict-driven scope expansion
    repair_set_result = build_selective_repair_set(
        graph=graph,
        baseline_ops=baseline_ops,
        impact_report=impact_report,
        classification=classification,
        ctx=ctx,
        max_expansion_rounds=config.max_scope_expansion_rounds,
        allow_machine_reassignment=config.allow_machine_reassignment,
    )

    manager = repair_set_result.manager

    fixed_ops = manager.get_fixed_ops_for_selective()

    baseline_by_op = {
        op.operation_id: op for op in baseline_ops
    }

    # 4. Optimize only the selective repair set.
    # Frozen and immutable operations remain fixed.
    if config.repair_strategy == "multiobjective_selective_nsga2":

        opt_outcome = optimize_operation_subset_multiobjective(
            schedule_id=schedule_id,
            scenario_id=config.scenario_id,
            algorithm_name="GRAPH_GUIDED_MULTI_OBJECTIVE_NSGA2",
            subset_ops=repair_set_result.ordered_repair_ops,
            fixed_ops=fixed_ops,
            frozen_ops_for_validation=manager.frozen_ops,
            immutable_ops=manager.immutable_ops,
            classification=classification,
            baseline_by_op=baseline_by_op,
            machine_outages=impact_report.machine_outages,
            ctx=ctx,
            config=config,
        )

        if opt_outcome.selected_solution is None:
            raise RuntimeError(
                "Multi-objective selective optimizer found no feasible repair solution."
            )

    else:

        opt_outcome = optimize_operation_subset(
            schedule_id=schedule_id,
            scenario_id=config.scenario_id,
            algorithm_name="GRAPH_GUIDED_SELECTIVE_RESCHEDULE",
            subset_ops=repair_set_result.ordered_repair_ops,
            fixed_ops=fixed_ops,
            frozen_ops_for_validation=manager.frozen_ops,
            immutable_ops=manager.immutable_ops,
            classification=classification,
            baseline_by_op=baseline_by_op,
            machine_outages=impact_report.machine_outages,
            ctx=ctx,
            config=config,
            change_penalty_weight=config.change_penalty_weight,
        )

    # 5. Build the final schedule using the selected optimizer result
    runtime_s = round(time.perf_counter() - t0, 4)

    built = BuiltSchedule(
        schedule_id=opt_outcome.best_schedule.schedule_id,
        scenario_id=opt_outcome.best_schedule.scenario_id,
        algorithm=opt_outcome.best_schedule.algorithm,
        machine_strategy=opt_outcome.best_schedule.machine_strategy,
        schedule_version=opt_outcome.best_schedule.schedule_version,
        operations=opt_outcome.best_schedule.operations,
        runtime_seconds=runtime_s,
        fallback_count=opt_outcome.best_schedule.fallback_count,
    )

    # 6. Independently validate the final rescheduled solution
    validation, metrics = validate_rescheduled_solution(
        built=built,
        ctx=ctx,
        machine_outages=impact_report.machine_outages,
        immutable_ops=manager.immutable_ops,
        frozen_ops=manager.frozen_ops,
        rescheduling_time=classification.rescheduling_time,
        interruption_policy=classification.interruption_policy,
    )

    if not validation.is_feasible:
        raise RuntimeError(
            f"Selective rescheduler produced infeasible schedule: "
            f"{validation.errors}"
        )

    # 7. Return complete result and optimization traceability
    return SelectiveReschedulingResult(
        schedule=built,
        metrics=metrics,
        validation=validation,
        impact_report=impact_report,
        classification=classification,
        repair_set_result=repair_set_result,
        optimization_outcome=opt_outcome,
        runtime_seconds=runtime_s,
    )
