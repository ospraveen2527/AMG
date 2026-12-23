"""Configuration dataclass and canonical status constants for Phase 14 Rescheduling."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

SUPPORTED_POLICIES: Tuple[str, ...] = ("PREEMPTIVE_RESUME", "NON_PREEMPTIVE", "RESTART")
SUPPORTED_REPAIR_STRATEGIES: Tuple[str, ...] = ("greedy_repair", "selective_ga", "hybrid_selective_ga", "multiobjective_selective_nsga2")
SUPPORTED_TIME_SOURCES: Tuple[str, ...] = ("ml_selected", "phase7_estimator", "fallback")

OP_STATUS_COMPLETED = "COMPLETED"
OP_STATUS_IN_PROGRESS_UNAFFECTED = "IN_PROGRESS_UNAFFECTED"
OP_STATUS_INTERRUPTED_ACTIVE = "INTERRUPTED_ACTIVE"
OP_STATUS_AFFECTED_UNFINISHED = "AFFECTED_UNFINISHED"
OP_STATUS_UNAFFECTED_UNFINISHED = "UNAFFECTED_UNFINISHED"


@dataclass(frozen=True)
class ReschedulingConfig:
    """Reproducible configuration for Graph-Guided Selective & Full Rescheduling."""

    dataset_version: str = "v1"
    scenario_id: str = "SC001"
    experiment_id: str = "RESCH_EXP_01"
    schedule_source: str = "phase11_ga"  # "phase11_ga" | "phase12_pareto" | "phase7_fcfs"
    phase12_solution_id: str = "NSGA2_v1_S404_PF01"
    rescheduling_time: Optional[float] = None  # Defaults to earliest event start if None
    interruption_policy: str = "PREEMPTIVE_RESUME"
    processing_time_source: str = "ml_selected"
    repair_strategy: str = "hybrid_selective_ga"
    population_size: int = 28
    generations: int = 40
    crossover_probability: float = 0.80
    mutation_probability: float = 0.20
    elite_count: int = 2
    tournament_size: int = 3
    random_seed: int = 42
    max_scope_expansion_rounds: int = 6
    allow_machine_reassignment: bool = True
    allow_sequence_adjustment: bool = True
    change_penalty_weight: float = 0.25  # Gentle stability tie-breaker in selective repair
    shift: str = "SHIFT_1"
    default_workload: float = 0.45

    schema_dir: Path = Path("data/schemas")
    processed_dir: Optional[Path] = None
    graph_json_path: Path = Path("artifacts/manufacturing_graph/graph.json")
    selected_ml_dir: Path = Path("artifacts/ml_models/selected")
    phase11_best_schedule_json: Path = Path("artifacts/optimization/phase11/best_schedules/best_ga_schedule.json")
    phase12_pareto_json: Path = Path("artifacts/optimization/phase12/pareto_schedules/pareto_front_schedules.json")
    processed_output_dir: Path = Path("data/processed/rescheduling/phase14")
    artifacts_output_dir: Path = Path("artifacts/rescheduling/phase14")

    def __post_init__(self) -> None:
        if self.interruption_policy not in SUPPORTED_POLICIES:
            raise ValueError(f"Unsupported interruption_policy {self.interruption_policy!r}.")
        if self.repair_strategy not in SUPPORTED_REPAIR_STRATEGIES:
            raise ValueError(f"Unsupported repair_strategy {self.repair_strategy!r}.")
        if self.processing_time_source not in SUPPORTED_TIME_SOURCES:
            raise ValueError(f"Unsupported processing_time_source {self.processing_time_source!r}.")
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4.")
        if self.generations < 1:
            raise ValueError("generations must be >= 1.")
        if self.max_scope_expansion_rounds < 0:
            raise ValueError("max_scope_expansion_rounds must be >= 0.")

    @property
    def resolved_processed_dir(self) -> Path:
        return self.processed_dir if self.processed_dir is not None else Path("data/processed") / self.dataset_version

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        for key in (
            "schema_dir",
            "processed_dir",
            "graph_json_path",
            "selected_ml_dir",
            "phase11_best_schedule_json",
            "phase12_pareto_json",
            "processed_output_dir",
            "artifacts_output_dir",
        ):
            raw[key] = str(raw[key]) if raw[key] is not None else None
        return raw

