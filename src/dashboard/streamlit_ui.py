
"""Native Streamlit Community Cloud UI wrapping AMG-DM Communication Layer & Services."""

from typing import Any, Dict, List, Optional, Sequence
import streamlit as st

from src.communication.api import get_communication_manager
from src.dashboard.components.charts import (
    render_focused_genome_svg,
    render_gantt_svg,
    render_horizontal_bars_svg,
    render_pareto_scatter_svg,
)
from src.dashboard.components.tables import render_table
from src.dashboard.config import DEFAULT_CONFIG
from src.dashboard.navigation import NAV_ITEMS
from src.dashboard.services.disruption_service import get_stored_disruptions
from src.dashboard.services.experiment_service import get_research_experiments_overview
from src.dashboard.services.factory_service import get_factory_overview
from src.dashboard.services.graph_service import (
    extract_order_workflow_subgraph,
    get_genome_overview,
)
from src.dashboard.services.ml_service import get_ml_metadata_and_defaults
from src.dashboard.services.optimization_service import get_nsga2_analysis
from src.dashboard.services.report_service import REPORT_CATALOG, export_report_bytes
from src.dashboard.services.rescheduling_service import get_stored_rescheduling_results
from src.dashboard.services.scheduling_service import (
    filter_schedule_operations,
    get_scheduling_overview,
)

_TABLE_CSS = """
<style>
.st-amg-tbl table{width:100%;border-collapse:collapse;font-size:13px;font-family:Segoe UI,Arial,sans-serif;background:#fff;color:#0f172a;}
.st-amg-tbl th{background:#1e3a8a;color:#fff;text-align:left;padding:7px 9px;}
.st-amg-tbl td{padding:6px 9px;border-bottom:1px solid #cbd5e1;}
.st-amg-tbl .table-note{font-size:11px;color:#475569;margin-top:4px;}
</style>
"""


def _render_svg(svg_markup: str) -> None:
    st.html(
        f"<div style='background:#fff;padding:8px;border-radius:6px;border:1px solid #cbd5e1;overflow-x:auto;'>{svg_markup}</div>"
    )


def _render_html_table(
    rows: Sequence[Dict[str, Any]],
    columns: Optional[Sequence[tuple[str, str]]] = None,
    max_rows: int = 100,
) -> None:
    """Render styled HTML table safely without triggering native PyArrow/Pandas DLL loads."""
    st.html(f"{_TABLE_CSS}<div class='st-amg-tbl'>{render_table(rows, columns=columns, max_rows=max_rows)}</div>")


def _render_quality_classification_metrics(meta: Dict[str, Any]) -> None:
    """Display Phase 10 quality classification evaluation metrics."""

    report = meta.get("evaluation_report") or {}
    targets = report.get("targets") or {}
    quality = targets.get("quality_label") or {}
    comparison = quality.get("comparison") or {}
    rows = comparison.get("comparison_rows") or []

    st.subheader("Quality Classification Evaluation")
    st.caption("Positive class: Defect (1) | Metrics calculated on the test set")

    if not rows:
        st.warning("Classification evaluation report is unavailable.")
        return

    display_rows = []

    for row in rows:
        cm = row.get("test_confusion_matrix") or {}

        display_rows.append({
            "Model": row.get("name", "Unknown"),
            "Accuracy": row.get("test_accuracy"),
            "Precision": row.get("test_precision"),
            "Recall": row.get("test_recall"),
            "F1-score": row.get("test_f1"),
            "ROC-AUC": row.get("test_roc_auc"),
            "PR-AUC": row.get("test_pr_auc"),
            "TN": cm.get("tn"),
            "FP": cm.get("fp"),
            "FN": cm.get("fn"),
            "TP": cm.get("tp"),
        })

    _render_html_table(display_rows)

    st.caption(
        "Confusion Matrix: TN = True Negative, FP = False Positive, "
        "FN = False Negative, TP = True Positive."
    )

    st.warning(
        "Reliability limitation: Both classification models missed all "
        "three defects in the test set. Their 90% accuracy does not indicate "
        "reliable defect detection. The quality prediction remains unavailable."
    )


def render_streamlit_dashboard() -> None:
    """Launch the interactive 10-page + Communication Status AMG-DM Streamlit application."""
    st.set_page_config(
        page_title="AMG-DM — Adaptive Manufacturing Genome",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    comm_mgr = get_communication_manager()

    st.sidebar.title("AMG-DM")
    st.sidebar.caption("Adaptive Manufacturing Genome for Dynamic Manufacturing")
    page_labels = [item.title for item in NAV_ITEMS] + ["Communication Layer Status"]
    selected_title = st.sidebar.radio("Navigation", page_labels, index=0)

    mods = comm_mgr.registry.list_modules()
    st.sidebar.divider()
    st.sidebar.caption(
        f"Communication Layer: {sum(1 for m in mods if m.available)}/{len(mods)} modules active | "
        f"{len(comm_mgr.validator.loaded_schema_names)} schemas"
    )

    if selected_title == "Factory Overview":
        st.title("Factory Overview")
        st.caption("Provenance: Generated V1 Data, Phase 8 Simulated Execution, & Phase 11 GA Baseline")
        resp = comm_mgr.dispatch_dashboard_request("dashboard", "overview")
        data = get_factory_overview(DEFAULT_CONFIG)
        if not data["ok"]:
            st.error(data["error"])
            return
        k = data["kpis"]
        cols = st.columns(5)
        cols[0].metric("Machines", k["total_machines"], f"Avail: {k['available_machines']}")
        cols[1].metric("Orders", k["total_orders"], f"Pending: {k['pending_orders']}")
        cols[2].metric("Operations", k["total_operations"])
        cols[3].metric("GA Makespan", f"{k['current_schedule_makespan']:.2f} min", f"Tardiness: {k['current_schedule_tardiness']:.1f} m")
        cols[4].metric("Utilization", f"{k['machine_utilization_pct']:.2f}%", f"Comm: {resp.status.value}")

        util_items = [(f"{m['machine_id']} ({m['machine_type']})", float(m["planned_utilization_pct_ga"] or 0.0)) for m in data["machines"]]
        _render_svg(render_horizontal_bars_svg(util_items, "GA Planned Machine Utilization Breakdown", "%"))
        st.subheader("Machines Inventory")
        _render_html_table(data["machines"])
        st.subheader("Orders Backlog")
        _render_html_table(data["orders"])

    elif selected_title == "Manufacturing Genome":
        st.title("Manufacturing Genome Explorer (Phase 6)")
        ov = get_genome_overview(DEFAULT_CONFIG)
        if not ov["ok"]:
            st.error(ov["error"])
            return
        stats = ov["stats"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Genome Nodes", stats["total_nodes"])
        c2.metric("Relationships", stats["total_edges"])
        c3.metric("Flexible Ops", stats["fjsp_flexibility"]["operations_with_multiple_compatible_machines"])

        view_mode = st.radio("Exploration Mode", ["Node Neighborhood", "Order Route View"], horizontal=True)
        if view_mode == "Order Route View":
            order_id = st.selectbox("Select Order", ["O001", "O002", "O003", "O004", "O005"])
            sub = extract_order_workflow_subgraph(ov["graph"], order_id)
            if sub["ok"]:
                _render_svg(render_focused_genome_svg(sub["subgraph_nodes"], sub["subgraph_edges"], sub["center_node"], f"Order {order_id} Route & Machine Compatibility"))
        else:
            nt = st.selectbox("Filter Node Type", ["ALL"] + ov["node_types"])
            opts = [n["node_id"] for n in ov["nodes_catalog"] if nt == "ALL" or n["node_type"] == nt]
            nid = st.selectbox("Inspect Node", opts)
            rel_resp = comm_mgr.dispatch_dashboard_request("manufacturing_genome", "inspect_node", {"node_id": nid})
            if rel_resp.status.value == "SUCCESS":
                info = rel_resp.result
                _render_svg(render_focused_genome_svg(info["subgraph_nodes"], info["subgraph_edges"], nid, f"Neighborhood of {nid}"))
                col_a, col_b = st.columns(2)
                with col_a:
                    st.subheader(f"Incoming ({len(info['incoming'])})")
                    _render_html_table(info["incoming"])
                with col_b:
                    st.subheader(f"Outgoing ({len(info['outgoing'])})")
                    _render_html_table(info["outgoing"])

    elif selected_title == "ML Predictions":
        st.title("ML Predictions (Phase 10 Selected Models)")
        meta = get_ml_metadata_and_defaults(DEFAULT_CONFIG)
        q_stat = meta.get("quality_selection_status") or {}
        st.warning(f"Quality Classifier Notice: {q_stat.get('message', '')} {q_stat.get('selection_rationale', '')}")

        # Display quality classification evaluation metrics from Phase 10 report.
        _render_quality_classification_metrics(meta)

        presets = meta["presets"]
        preset_idx = st.selectbox("Load Validated V1 Preset", range(len(presets)), format_func=lambda i: presets[i]["preset_label"])
        base = dict(presets[preset_idx])

        with st.form("ml_pred_form"):
            c1, c2, c3, c4 = st.columns(4)
            base["quantity"] = c1.number_input("Quantity", min_value=1, max_value=10000, value=int(base["quantity"]))
            base["operation_complexity"] = c2.number_input("Op Complexity", min_value=1, max_value=10, value=int(base["operation_complexity"]))
            base["setup_time"] = c3.number_input("Setup Time (m)", min_value=0.0, max_value=240.0, value=float(base["setup_time"]))
            base["batch_size"] = c4.number_input("Batch Size", min_value=1, max_value=10000, value=int(base["batch_size"]))
            st.form_submit_button("Run Prediction via Communication Layer (No Retraining)")

        resp = comm_mgr.dispatch_dashboard_request("ml_prediction", "predict", {"features": base})
        if resp.status.value != "SUCCESS":
            st.error(resp.error.message if resp.error else "Prediction failed")
        else:
            pr = resp.result["predictions"]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Processing Time", f"{pr['predicted_processing_time_min']:.2f} min", pr.get("time_model_name"))
            mc2.metric("Estimated Cost", f"{pr['predicted_cost_inr']:.2f} INR", pr.get("cost_model_name"))
            mc3.metric("Energy Draw", f"{pr['predicted_energy_kwh']:.3f} kWh", pr.get("energy_model_name"))
            mc4.metric("Quality Risk", "UNAVAILABLE (Not Selected)", "V1 imbalance")

    elif selected_title == "Scheduling & Gantt":
        st.title("Scheduling & GA Gantt Comparison")
        data = get_scheduling_overview(DEFAULT_CONFIG)
        if not data["ok"]:
            st.error(data["error"])
            return
        algo = st.selectbox("Algorithm", data["algorithms"], index=data["algorithms"].index("GA") if "GA" in data["algorithms"] else 0)
        sched = data["schedules_by_algo"][algo]
        all_ops = sched["operations"]
        c1, c2 = st.columns(2)
        m_filt = c1.selectbox("Machine", ["ALL"] + sorted({str(o["machine_id"]) for o in all_ops}))
        o_filt = c2.selectbox("Order", ["ALL"] + sorted({str(o["order_id"]) for o in all_ops}))
        filt = filter_schedule_operations(all_ops, machine_filter=m_filt, order_filter=o_filt)
        st.info(f"Makespan: {sched['makespan']:.2f} min | Tardiness: {sched['total_tardiness']:.2f} min | Utilization: {sched['machine_utilization_pct']:.2f}% | Source: {sched['estimation_source']}")
        _render_svg(render_gantt_svg(filt, f"{algo} Schedule ({sched['schedule_id']})"))
        st.subheader("ML-Aligned Algorithm Comparison (Phase 11)")
        _render_html_table(data["ml_aligned_comparison"])
        st.subheader(f"Operations ({len(filt)})")
        _render_html_table(filt)

    elif selected_title == "NSGA-II Pareto":
        st.title("NSGA-II Multi-Objective Pareto Analysis (Phase 12)")
        data = get_nsga2_analysis(DEFAULT_CONFIG)
        if not data["ok"]:
            st.error(data["error"])
            return
        st.info(data["tradeoff_disclaimer"])
        sols = data["solutions"]
        sel_id = st.selectbox("Select Pareto Solution", [s["solution_id"] for s in sols])
        c1, c2 = st.columns(2)
        with c1:
            _render_svg(render_pareto_scatter_svg(sols, "makespan", "total_cost", "Makespan (m)", "Cost (INR)", sel_id, "Makespan vs Cost"))
            _render_svg(render_pareto_scatter_svg(sols, "makespan", "total_tardiness", "Makespan (m)", "Tardiness (m)", sel_id, "Makespan vs Tardiness"))
        with c2:
            _render_svg(render_pareto_scatter_svg(sols, "makespan", "total_energy", "Makespan (m)", "Energy (kWh)", sel_id, "Makespan vs Energy"))
            _render_svg(render_pareto_scatter_svg(sols, "total_cost", "total_energy", "Cost (INR)", "Energy (kWh)", sel_id, "Cost vs Energy"))
        _render_html_table(sols)

    elif selected_title == "Disruption Simulation":
        st.title("Disruption Detection & Simulation (Phase 13)")
        with st.form("live_disr"):
            c1, c2, c3, c4 = st.columns(4)
            ev_type = c1.selectbox("Type", ["MACHINE_BREAKDOWN", "MACHINE_DOWNTIME", "MAINTENANCE", "PROCESSING_DELAY"])
            m_id = c2.selectbox("Machine", ["M01", "M02", "M03", "M04"])
            st_t = c3.number_input("Start (min)", min_value=0.0, max_value=2000.0, value=125.0)
            dur = c4.number_input("Duration (min)", min_value=1.0, max_value=600.0, value=45.0)
            policy = st.selectbox("Policy", ["PREEMPTIVE_RESUME", "NON_PREEMPTIVE", "RESTART"])
            run_btn = st.form_submit_button("Run Disruption via Communication Layer")
        if run_btn:
            resp = comm_mgr.dispatch_dashboard_request(
                "disruption_detection",
                "simulate_disruption",
                {"event_type": ev_type, "machine_id": m_id, "start_time": st_t, "duration": dur, "interruption_policy": policy},
            )
            if resp.status.value == "SUCCESS":
                st.success(f"Makespan: {resp.result['impact_metrics']['original_makespan']} -> {resp.result['impact_metrics']['disrupted_makespan']} min")
                st.json(resp.result["impact_metrics"])
            else:
                st.error(resp.error.message if resp.error else "Failed")
        stored = get_stored_disruptions(DEFAULT_CONFIG)
        st.subheader("Stored Phase 13 Scenarios")
        _render_html_table(stored["impact_metrics"])

    elif selected_title == "Selective Rescheduling":
        st.title("Full vs Graph-Guided Selective Rescheduling (Phase 14)")
        stored = get_stored_rescheduling_results(DEFAULT_CONFIG)
        if not stored["ok"]:
            st.error(stored["error"])
            return
        exps = [r["experiment_id"] for r in stored["pairwise"]]
        exp_id = st.selectbox("Inspect Scenario", exps)
        pw = next(r for r in stored["pairwise"] if r["experiment_id"] == exp_id)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Makespan (Full vs Sel)", f"{pw['makespan_full']} vs {pw['makespan_selective']} m")
        c2.metric("Changed Ops", f"{pw['changed_ops_full']} vs {pw['changed_ops_selective']}")
        c3.metric("Stability (SSI)", f"{pw['stability_full']} vs {pw['stability_selective']}")
        c4.metric("Frozen / Expanded", f"{pw['frozen_ops_retained']} / {pw['expanded_unfrozen_ops']}")

        full_ops = [r for r in stored["full_ops"] if r["experiment_id"] == exp_id]
        sel_ops = [r for r in stored["selective_ops"] if r["experiment_id"] == exp_id]
        _render_svg(render_gantt_svg(full_ops, f"Full Rescheduling ({exp_id})"))
        _render_svg(render_gantt_svg(sel_ops, f"Graph-Guided Selective Repair ({exp_id})"))
        st.subheader("Operation Audit Explanations")
        _render_html_table([r for r in stored["explanations"] if r["experiment_id"] == exp_id])

    elif selected_title == "Decision Explainability":
        st.title("Multi-Layer Decision Explainability")
        ml_meta = get_ml_metadata_and_defaults(DEFAULT_CONFIG)
        fi = ml_meta.get("feature_importances", {}).get("processing_time", [])[:10]
        _render_svg(render_horizontal_bars_svg([(x["feature"], float(x["importance"])) for x in fi], "Processing Time Linear Weights (Non-Causal)"))
        resch = get_stored_rescheduling_results(DEFAULT_CONFIG)
        st.subheader("Phase 14 Traceable Operation Explanations (RESCH01)")
        _render_html_table([r for r in resch["explanations"] if r["experiment_id"] == "RESCH01_M01_BREAKDOWN_PREEMPT"][:15])

    elif selected_title == "Research Experiments":
        st.title("Consolidated Research Experiments & Hypothesis Evaluation")
        exp = get_research_experiments_overview(DEFAULT_CONFIG)
        hyp = exp["hypothesis"]
        st.info(f"**Central Research Question:** {hyp['research_question']}\n\n**Verdict:** `{hyp['verdict']}` — {hyp['rationale']}")
        st.subheader("6-Criterion Evidence Matrix")
        _render_html_table(hyp["criteria"])
        st.subheader("ML-Aligned Scheduling & Optimization Benchmark")
        _render_html_table(exp["scheduling_optimization_rows"])
        st.subheader("Full vs Selective Pairwise Comparison")
        _render_html_table(exp["rescheduling_pairwise"])

    elif selected_title == "Report Generation":
        st.title("Verified Report Generation (CSV / Markdown / HTML / PDF)")
        r_key = st.selectbox("Report Pack", list(REPORT_CATALOG.keys()), format_func=lambda k: REPORT_CATALOG[k])
        fmt = st.selectbox("Format", ["pdf", "csv", "md", "html"])
        out = export_report_bytes(r_key, fmt, DEFAULT_CONFIG, save_copy=False)
        if out["ok"]:
            st.download_button(
                label=f"Download {out['filename']}",
                data=out["content"],
                file_name=out["filename"],
                mime=out["media_type"],
            )
        else:
            st.error(out["error"])

    elif selected_title == "Communication Layer Status":
        st.title("Communication Layer Registry, Events & Audit Logs")
        st.subheader("Registered Functional Modules")
        _render_html_table([m.model_dump() for m in comm_mgr.registry.list_modules()])
        st.subheader("Recent Domain Events")
        _render_html_table([e.model_dump(mode="json") for e in comm_mgr.event_bus.list_events(limit=50)])
        st.subheader("Recent Routed Requests")
        _render_html_table(comm_mgr.logger.get_recent_request_logs(limit=50))
