"""Five-objective NSGA-II optimizer for disruption-aware selective rescheduling.

This module is intentionally separate from repair_optimizer.py. It reuses the
existing repair decoder and validator while preserving the feasible Pareto set.
"""

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.rescheduling.affected_operation_selector import OperationClassificationResult
from src.rescheduling.rescheduling_config import ReschedulingConfig
from src.rescheduling.schedule_repair import (
    _topological_sort_subset,
    decode_repaired_schedule,
    validate_rescheduled_solution,
)
from src.scheduling.metrics import ScheduleMetrics
from src.scheduling.schedule_builder import BuiltSchedule, ScheduledOperation
from src.optimization.nsga2.crowding_distance import compute_crowding_distances
from src.optimization.nsga2.non_dominated_sorting import fast_non_dominated_sort


OBJECTIVE_NAMES = (
    "makespan",
    "total_tardiness",
    "total_cost",
    "total_energy",
    "schedule_instability",
)

OBJECTIVE_UNITS = (
    "minutes",
    "minutes",
    "INR",
    "kWh",
    "ratio",
)


@dataclass
class RepairIndividual:
    """One candidate selective repair solution."""

    sequence: List[str]
    machine_overrides: Optional[Dict[str, str]]
    built_schedule: BuiltSchedule
    metrics: ScheduleMetrics
    reassignment_reasons: Dict[str, str]
    objectives: Tuple[float, float, float, float, float]
    feasible: bool
    rank: int = 0
    crowding_distance: float = 0.0


@dataclass
class MultiObjectiveRepairOutcome:
    """Pareto solutions and selected compromise solution from repair optimization."""

    pareto_front: List[RepairIndividual]
    selected_solution: Optional[RepairIndividual]
    candidate_evaluations: int
    generations_run: int
    objective_names: Tuple[str, ...] = OBJECTIVE_NAMES
    objective_units: Tuple[str, ...] = OBJECTIVE_UNITS
    @property
    def best_schedule(self) -> BuiltSchedule:
        """Expose the selected Pareto schedule through the legacy interface."""
        if self.selected_solution is None:
            raise RuntimeError(
                "Multi-objective optimizer found no feasible repair solution."
            )
        return self.selected_solution.built_schedule

    @property
    def reassignment_reasons(self) -> Dict[str, str]:
        """Expose machine reassignment explanations through the legacy interface."""
        if self.selected_solution is None:
            return {}
        return self.selected_solution.reassignment_reasons


def _schedule_instability(
    built: BuiltSchedule,
    baseline_by_op: Dict[str, ScheduledOperation],
) -> float:
    """Changed-operation fraction, consistent with the project's stability index."""
    if not baseline_by_op:
        return 0.0

    repaired_by_op = {
        operation.operation_id: operation
        for operation in built.operations
    }

    changed_count = 0

    for operation_id, baseline in baseline_by_op.items():
        repaired = repaired_by_op.get(operation_id)

        if repaired is None:
            changed_count += 1
            continue

        changed = (
            repaired.machine_id != baseline.machine_id
            or abs(repaired.start_time - baseline.start_time) > 1e-3
            or abs(repaired.end_time - baseline.end_time) > 1e-3
        )

        if changed:
            changed_count += 1

    return changed_count / max(1, len(baseline_by_op))


def _make_objectives(
    built: BuiltSchedule,
    metrics: ScheduleMetrics,
    baseline_by_op: Dict[str, ScheduledOperation],
) -> Tuple[float, float, float, float, float]:
    """Construct the five minimization objectives using established project KPIs."""
    values = (
        float(metrics.makespan),
        float(metrics.total_tardiness),
        float(metrics.total_cost),
        float(metrics.total_energy),
        float(_schedule_instability(built, baseline_by_op)),
    )

    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError(f"Invalid objective values: {values}")

    return values


def _random_topological_sequence(
    target_ops: Sequence[str],
    precedence_manager: Any,
    rng: random.Random,
) -> List[str]:
    """Create a randomized sequence while respecting subset precedence."""
    raw = list(target_ops)
    rng.shuffle(raw)
    return _topological_sort_subset(raw, raw, precedence_manager)


def _order_crossover(
    parent_a: Sequence[str],
    parent_b: Sequence[str],
    precedence_manager: Any,
    rng: random.Random,
) -> List[str]:
    """Order crossover followed by precedence repair."""
    size = len(parent_a)

    if size < 2:
        return list(parent_a)

    left, right = sorted(rng.sample(range(size), 2))
    child: List[Optional[str]] = [None] * size

    child[left:right + 1] = parent_a[left:right + 1]
    used = set(parent_a[left:right + 1])

    remaining = [gene for gene in parent_b if gene not in used]
    positions = list(range(right + 1, size)) + list(range(0, left))

    for position, gene in zip(positions, remaining):
        child[position] = gene

    completed = [gene for gene in child if gene is not None]
    return _topological_sort_subset(completed, completed, precedence_manager)


def _random_machine_overrides(
    target_ops: Sequence[str],
    compat_machine_sets: Dict[str, set],
    rng: random.Random,
    allow_reassignment: bool,
) -> Optional[Dict[str, str]]:
    """Generate compatible machine overrides; None delegates assignment to decoder."""
    if not allow_reassignment or rng.random() < 0.35:
        return None

    overrides: Dict[str, str] = {}

    for operation_id in target_ops:
        compatible = sorted(compat_machine_sets.get(operation_id, set()))

        if compatible and rng.random() < 0.75:
            overrides[operation_id] = rng.choice(compatible)

    return overrides or None


def _assign_ranks_and_crowding(
    population: List[RepairIndividual],
) -> List[List[int]]:
    """Assign Pareto ranks and crowding distances to a population."""
    if not population:
        return []

    objectives = [individual.objectives for individual in population]
    feasible_flags = [individual.feasible for individual in population]

    fronts, _ = fast_non_dominated_sort(
        objectives,
        feasible_flags=feasible_flags,
    )

    for rank, front in enumerate(fronts, start=1):
        distances = compute_crowding_distances(front, objectives)

        for index in front:
            population[index].rank = rank
            population[index].crowding_distance = distances.get(index, 0.0)

    return fronts


def _environmental_selection(
    combined: List[RepairIndividual],
    population_size: int,
) -> List[RepairIndividual]:
    """Select the next generation using rank and crowding distance."""
    fronts = _assign_ranks_and_crowding(combined)
    selected: List[RepairIndividual] = []

    for front in fronts:
        ordered_front = sorted(
            front,
            key=lambda index: combined[index].crowding_distance,
            reverse=True,
        )

        remaining = population_size - len(selected)

        if remaining <= 0:
            break

        selected.extend(combined[index] for index in ordered_front[:remaining])

    return selected


def _tournament(
    population: List[RepairIndividual],
    rng: random.Random,
    tournament_size: int,
) -> RepairIndividual:
    """Binary-style tournament generalized to configured tournament size."""
    contestants = rng.sample(
        population,
        k=min(max(1, tournament_size), len(population)),
    )

    return min(
        contestants,
        key=lambda individual: (
            individual.rank,
            -individual.crowding_distance,
        ),
    )


def _select_knee_solution(
    pareto_front: List[RepairIndividual],
) -> Optional[RepairIndividual]:
    """Select a normalized nearest-to-ideal compromise from the feasible front."""
    if not pareto_front:
        return None

    dimensions = len(OBJECTIVE_NAMES)
    minima = [
        min(ind.objectives[i] for ind in pareto_front)
        for i in range(dimensions)
    ]
    maxima = [
        max(ind.objectives[i] for ind in pareto_front)
        for i in range(dimensions)
    ]

    def distance(individual: RepairIndividual) -> float:
        normalized = []

        for i in range(dimensions):
            span = maxima[i] - minima[i]
            value = (
                (individual.objectives[i] - minima[i]) / span
                if span > 1e-12
                else 0.0
            )
            normalized.append(value)

        return math.sqrt(sum(value * value for value in normalized))

    return min(pareto_front, key=distance)


def optimize_operation_subset_multiobjective(
    schedule_id: str,
    scenario_id: str,
    algorithm_name: str,
    subset_ops: Sequence[str],
    fixed_ops: Dict[str, ScheduledOperation],
    frozen_ops_for_validation: Optional[Dict[str, ScheduledOperation]],
    immutable_ops: Dict[str, ScheduledOperation],
    classification: OperationClassificationResult,
    baseline_by_op: Dict[str, ScheduledOperation],
    machine_outages: Dict[str, List[Tuple[float, float, str]]],
    ctx: Dict[str, Any],
    config: ReschedulingConfig,
) -> MultiObjectiveRepairOutcome:
    """Optimize a selective repair subset using five-objective NSGA-II."""
    target_ops = sorted(set(subset_ops))
    precedence_manager = ctx["precedence_manager"]
    compatibility_sets = ctx["compat_machine_sets"]

    rng = random.Random(config.random_seed)
    candidate_evaluations = 0

    def evaluate(
        sequence: List[str],
        machine_overrides: Optional[Dict[str, str]],
    ) -> RepairIndividual:
        nonlocal candidate_evaluations

        built, reassignment_reasons = decode_repaired_schedule(
            schedule_id=schedule_id,
            scenario_id=scenario_id,
            algorithm_name=algorithm_name,
            repair_sequence=sequence,
            machine_overrides=machine_overrides,
            fixed_ops=fixed_ops,
            classification=classification,
            machine_outages=machine_outages,
            ctx=ctx,
            allow_machine_reassignment=config.allow_machine_reassignment,
        )

        validation_report, metrics = validate_rescheduled_solution(
            built=built,
            ctx=ctx,
            machine_outages=machine_outages,
            immutable_ops=immutable_ops,
            frozen_ops=frozen_ops_for_validation,
            rescheduling_time=float(classification.rescheduling_time),
            interruption_policy=classification.interruption_policy,
        )

        objectives = _make_objectives(
            built=built,
            metrics=metrics,
            baseline_by_op=baseline_by_op,
        )

        candidate_evaluations += 1

        return RepairIndividual(
            sequence=list(sequence),
            machine_overrides=(
                dict(machine_overrides) if machine_overrides else None
            ),
            built_schedule=built,
            metrics=metrics,
            reassignment_reasons=dict(reassignment_reasons),
            objectives=objectives,
            feasible=bool(validation_report.is_feasible),
        )

    if not target_ops:
        individual = evaluate([], None)
        front = [individual] if individual.feasible else []

        return MultiObjectiveRepairOutcome(
            pareto_front=front,
            selected_solution=_select_knee_solution(front),
            candidate_evaluations=candidate_evaluations,
            generations_run=0,
        )

    population_size = max(2, int(config.population_size))
    generations = max(0, int(config.generations))
    tournament_size = max(1, int(config.tournament_size))

    population: List[RepairIndividual] = []

    # Include deterministic domain-informed seeds.
    planned_sequence = sorted(
        target_ops,
        key=lambda operation_id: (
            classification.by_operation[operation_id].planned_start,
            classification.by_operation[operation_id].planned_end,
            operation_id,
        ),
    )

    due_sequence = sorted(
        target_ops,
        key=lambda operation_id: (
            float(
                ctx["orders"][
                    classification.by_operation[operation_id].order_id
                ]["due_time"]
            ),
            classification.by_operation[operation_id].planned_start,
            operation_id,
        ),
    )

    seed_sequences = [
        _topological_sort_subset(
            planned_sequence, planned_sequence, precedence_manager
        ),
        _topological_sort_subset(
            due_sequence, due_sequence, precedence_manager
        ),
    ]

    seen_sequences = set()

    for sequence in seed_sequences:
        key = tuple(sequence)

        if key not in seen_sequences and len(population) < population_size:
            seen_sequences.add(key)
            population.append(
                evaluate(
                    sequence,
                    _random_machine_overrides(
                        target_ops,
                        compatibility_sets,
                        rng,
                        config.allow_machine_reassignment,
                    ),
                )
            )

    while len(population) < population_size:
        sequence = _random_topological_sequence(
            target_ops,
            precedence_manager,
            rng,
        )

        population.append(
            evaluate(
                sequence,
                _random_machine_overrides(
                    target_ops,
                    compatibility_sets,
                    rng,
                    config.allow_machine_reassignment,
                ),
            )
        )

    _assign_ranks_and_crowding(population)

    generations_run = 0

    for generation in range(generations):
        offspring: List[RepairIndividual] = []

        while len(offspring) < population_size:
            parent_a = _tournament(population, rng, tournament_size)
            parent_b = _tournament(population, rng, tournament_size)

            if rng.random() < config.crossover_probability:
                child_sequence = _order_crossover(
                    parent_a.sequence,
                    parent_b.sequence,
                    precedence_manager,
                    rng,
                )
            else:
                child_sequence = list(parent_a.sequence)

            child_overrides = (
                dict(parent_a.machine_overrides)
                if parent_a.machine_overrides
                else None
            )

            if rng.random() < config.mutation_probability:
                if len(child_sequence) >= 2:
                    first, second = rng.sample(
                        range(len(child_sequence)), 2
                    )
                    child_sequence[first], child_sequence[second] = (
                        child_sequence[second],
                        child_sequence[first],
                    )

                    child_sequence = _topological_sort_subset(
                        child_sequence,
                        child_sequence,
                        precedence_manager,
                    )

                child_overrides = _random_machine_overrides(
                    target_ops,
                    compatibility_sets,
                    rng,
                    config.allow_machine_reassignment,
                )

            offspring.append(evaluate(child_sequence, child_overrides))

        population = _environmental_selection(
            population + offspring,
            population_size,
        )
        generations_run = generation + 1

    final_fronts = _assign_ranks_and_crowding(population)

    feasible_front: List[RepairIndividual] = []

    if final_fronts:
        feasible_front = [
            population[index]
            for index in final_fronts[0]
            if population[index].feasible
        ]

    feasible_front.sort(key=lambda individual: individual.objectives)

    return MultiObjectiveRepairOutcome(
        pareto_front=feasible_front,
        selected_solution=_select_knee_solution(feasible_front),
        candidate_evaluations=candidate_evaluations,
        generations_run=generations_run,
    )
