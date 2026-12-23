"""Tests for Phase 5 validation checks, anomaly detection, and cleaning rules."""

import copy
import csv
from pathlib import Path
import shutil

import pytest

from src.data_validation.anomaly_detection import detect_anomalies
from src.data_validation.duplicate_detection import detect_duplicates
from src.data_validation.loader import load_datasets
from src.data_validation.manufacturing_validation import validate_manufacturing_logic
from src.data_validation.missing_values import detect_missing_values
from src.data_validation.pipeline import (
    PipelineConfig,
    PipelineValidationError,
    run_validation_and_cleaning_pipeline,
)
from src.data_validation.range_validation import validate_ranges
from src.data_validation.referential_integrity import validate_referential_integrity
from src.data_validation.type_validation import validate_types


def _load_v1_raw():
    return load_datasets(Path("data/synthetic/v1"), Path("data/schemas"))


def test_machine_event_duration_rules_preserve_repair_milestones() -> None:
    raw, schemas, _ = _load_v1_raw()
    typed, _ = validate_types(raw, schemas)

    # The original dataset must retain its valid REPAIR milestone.
    repair = next(
        evt for evt in typed["machine_events"]
        if evt["event_type"] == "REPAIR"
    )
    assert repair["duration"] == 0

    # MATERIAL_DELAY legitimately has no specific machine.
    material_delay = next(
        evt for evt in typed["machine_events"]
        if evt["event_type"] == "MATERIAL_DELAY"
    )
    assert material_delay["machine_id"] is None

    valid_report = validate_manufacturing_logic(
        typed,
        min_ops_per_order=4,
        max_ops_per_order=8,
    )
    valid_event_rules = {
        issue["rule"] for issue in valid_report["issues"]
    }

    assert "event_duration_positive" not in valid_event_rules
    assert "event_machine_required" not in valid_event_rules

    # A zero-duration BREAKDOWN must be rejected.
    corrupted = copy.deepcopy(typed)
    breakdown = next(
        evt for evt in corrupted["machine_events"]
        if evt["event_type"] == "BREAKDOWN"
    )
    breakdown["duration"] = 0.0

    invalid_report = validate_manufacturing_logic(
        corrupted,
        min_ops_per_order=4,
        max_ops_per_order=8,
    )

    assert any(
        issue["rule"] == "event_duration_positive"
        and issue["entity"] == breakdown["event_id"]
        for issue in invalid_report["issues"]
    )



def test_missing_value_classification_required_vs_legitimate_vs_recoverable() -> None:
    raw, schemas, _ = _load_v1_raw()
    raw = copy.deepcopy(raw)
    # 1) Required field missing in orders
    raw["orders"][0]["due_time"] = "NULL"
    # 2) Optional recoverable field missing in operations
    raw["operations"][0]["quantity"] = ""
    # 3) Non-MATERIAL_DELAY machine event missing machine_id -> required missing error
    for evt in raw["machine_events"]:
        if evt["event_type"] == "BREAKDOWN":
            evt["machine_id"] = ""
            break

    report = detect_missing_values(raw, schemas)
    assert report["has_required_missing_errors"] is True
    assert report["required_missing_error_count"] == 2
    classes = {f["classification"] for f in report["findings"]}
    assert "REQUIRED_MISSING_ERROR" in classes
    assert "OPTIONAL_MISSING_RECOVERABLE" in classes
    assert "LEGITIMATE_NULL" in classes


def test_duplicate_detection_pk_row_obs_and_relationship() -> None:
    raw, schemas, _ = _load_v1_raw()
    typed, _ = validate_types(raw, schemas)
    typed = copy.deepcopy(typed)

    # Exact duplicate row in materials
    typed["materials"].append(dict(typed["materials"][0]))
    # Duplicate PK with different payload in orders
    dup_order = dict(typed["orders"][0])
    dup_order["quantity"] = 99
    typed["orders"].append(dup_order)
    # Duplicate semantic observation (different observation_id, identical rest)
    dup_obs = dict(typed["observations"][0])
    dup_obs["observation_id"] = "OBS99999"
    typed["observations"].append(dup_obs)
    # Duplicate sequence relationship in operations
    dup_op = dict(typed["operations"][0])
    dup_op["operation_id"] = "O001-99"
    typed["operations"].append(dup_op)

    report = detect_duplicates(typed)
    assert report["has_duplicates"] is True
    assert len(report["duplicate_complete_rows"]) >= 1
    assert len(report["duplicate_primary_keys"]) >= 2
    assert len(report["duplicate_observations"]) >= 1
    assert len(report["duplicate_relationships"]) >= 1


def test_type_validation_catches_bad_types_enums_patterns_and_logs_trim() -> None:
    raw, schemas, _ = _load_v1_raw()
    raw = copy.deepcopy(raw)
    raw["orders"][0]["quantity"] = "twenty"
    raw["machines"][0]["status"] = "BROKEN_UNKNOWN"
    raw["machines"][1]["machine_id"] = "BAD_ID"
    raw["orders"][1]["order_status"] = " PENDING "

    _, type_report = validate_types(raw, schemas)
    assert type_report["is_valid"] is False
    assert type_report["error_count"] == 3
    assert type_report["whitespace_or_format_normalizations"] >= 1


def test_range_and_foreign_key_validation_detect_errors() -> None:
    raw, schemas, _ = _load_v1_raw()
    typed, _ = validate_types(raw, schemas)
    typed = copy.deepcopy(typed)

    typed["orders"][0]["release_time"] = 500.0
    typed["orders"][0]["due_time"] = 100.0
    typed["observations"][0]["processing_time"] = 0.0
    typed["tools"][0]["condition_score"] = 1.5
    typed["operation_machine_compatibility"][2]["compatible"] = False
    typed["operation_machine_compatibility"][2]["compatibility_score"] = 0.85

    range_rep = validate_ranges(typed, schemas)
    assert range_rep["is_valid"] is False
    assert range_rep["violation_count"] == 4

    typed["orders"][1]["product_id"] = "PRD999"
    fk_rep = validate_referential_integrity(typed)
    assert fk_rep["is_valid"] is False
    assert fk_rep["invalid_fk_count"] >= 1


def test_manufacturing_logic_cycle_and_compatibility_checks() -> None:
    raw, schemas, _ = _load_v1_raw()
    typed, _ = validate_types(raw, schemas)
    typed = copy.deepcopy(typed)

    # Inject precedence cycle O001-05 -> O001-01
    typed["operation_precedence"].append(
        {"predecessor_operation_id": "O001-05", "successor_operation_id": "O001-01"}
    )
    # Assign incompatible Turning operation O001-02 to M03 Drilling
    for row in typed["operation_machine_compatibility"]:
        if row["operation_id"] == "O001-02" and row["machine_id"] == "M03":
            row["compatible"] = True
            row["compatibility_score"] = 0.80
            row["capability_level"] = 1
            break
    # Force an observation onto an incompatible machine
    typed["observations"][0]["operation_id"] = "O001-02"
    typed["observations"][0]["machine_id"] = "M04"

    mfg_rep = validate_manufacturing_logic(typed, min_ops_per_order=4, max_ops_per_order=8)
    assert mfg_rep["is_valid"] is False
    rules_hit = {issue["rule"] for issue in mfg_rep["issues"]}
    assert "precedence_dag_acyclic" in rules_hit
    assert "capability_compatibility_alignment" in rules_hit
    assert "observation_machine_compatibility" in rules_hit


def test_anomaly_detection_flags_suspicious_without_deleting() -> None:
    raw, schemas, _ = _load_v1_raw()
    typed, _ = validate_types(raw, schemas)
    typed = copy.deepcopy(typed)

    # Inject suspicious processing_time > 300 min and excessive energy > theoretical power bound
    typed["observations"][0]["processing_time"] = 450.0
    typed["observations"][1]["energy_kwh"] = 95.0

    anom_rep = detect_anomalies(typed)
    assert anom_rep["counts_by_classification"]["SUSPICIOUS_DATA"] >= 2
    assert len(typed["observations"]) == 150  # Non-destructive: no rows deleted


def test_cleaning_recovers_optional_quantity_dedups_exact_rows_and_preserves_conflicts(
    tmp_path: Path,
) -> None:
    corrupt_dir = tmp_path / "corrupt_v1"
    shutil.copytree("data/synthetic/v1", corrupt_dir)

    # 1. Remove optional operations.quantity on row 0 and add trailing spaces -> should clean & pass!
    ops_path = corrupt_dir / "operations.csv"
    with ops_path.open("r", encoding="utf-8", newline="") as handle:
        op_rows = list(csv.DictReader(handle))
        op_fields = list(op_rows[0].keys())
    op_rows[0]["quantity"] = ""
    op_rows[0]["operation_id"] = f" {op_rows[0]['operation_id']} "
    with ops_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=op_fields)
        writer.writeheader()
        writer.writerows(op_rows)

    # 2. Add an exact complete-row duplicate to materials.csv -> should clean & pass!
    mat_path = corrupt_dir / "materials.csv"
    with mat_path.open("r", encoding="utf-8", newline="") as handle:
        mat_rows = list(csv.DictReader(handle))
        mat_fields = list(mat_rows[0].keys())
    mat_rows.append(dict(mat_rows[0]))
    with mat_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mat_fields)
        writer.writeheader()
        writer.writerows(mat_rows)

    cfg = PipelineConfig(
        dataset_version="v1",
        input_dir=corrupt_dir,
        output_dir=tmp_path / "out_clean",
        report_dir=tmp_path / "rep_clean",
    )
    cleaned, reports = run_validation_and_cleaning_pipeline(cfg, export_outputs=True)
    assert reports["validation_report"]["revalidation_passed"] is True
    assert cleaned["operations"][0]["quantity"] == 20
    assert len(cleaned["materials"]) == 7
    methods = reports["cleaning_summary"]["actions_by_method"]
    assert methods.get("PARENT_ORDER_QUANTITY_RECOVERY", 0) >= 1
    assert methods.get("EXACT_DUPLICATE_ROW_REMOVAL", 0) == 1

    # 3. Conflicting duplicate PK in orders.csv -> must NOT silently delete, must fail strict revalidation!
    ord_path = corrupt_dir / "orders.csv"
    with ord_path.open("r", encoding="utf-8", newline="") as handle:
        ord_rows = list(csv.DictReader(handle))
        ord_fields = list(ord_rows[0].keys())
    conflict = dict(ord_rows[0])
    conflict["quantity"] = "99"
    ord_rows.append(conflict)
    with ord_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ord_fields)
        writer.writeheader()
        writer.writerows(ord_rows)

    cfg_fail = PipelineConfig(
        dataset_version="v1",
        input_dir=corrupt_dir,
        output_dir=tmp_path / "out_fail",
        report_dir=tmp_path / "rep_fail",
        strict=True,
    )
    with pytest.raises(PipelineValidationError):
        run_validation_and_cleaning_pipeline(cfg_fail, export_outputs=True)
