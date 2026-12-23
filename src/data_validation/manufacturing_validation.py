"""Manufacturing domain logic and graph-structure validation."""

from collections import defaultdict, deque
from typing import Any, Dict, List, Set, Tuple

from src.data_generation.compatibility import PROCESS_MACHINE_CAPABILITIES


def _detect_precedence_cycles(
    operation_ids: Set[str],
    precedence_rows: List[Dict[str, Any]],
) -> List[str]:
    """Detect precedence cycles using NetworkX if available, else Kahn's algorithm."""
    try:
        import networkx as nx  # type: ignore

        graph = nx.DiGraph()
        graph.add_nodes_from(operation_ids)
        for edge in precedence_rows:
            pred = edge.get("predecessor_operation_id")
            succ = edge.get("successor_operation_id")
            if pred in operation_ids and succ in operation_ids:
                graph.add_edge(pred, succ)
        cycles = list(nx.simple_cycles(graph))
        return [" -> ".join(c + [c[0]]) for c in cycles[:10]]
    except ImportError:
        adj: Dict[str, List[str]] = defaultdict(list)
        in_degree: Dict[str, int] = {node: 0 for node in operation_ids}
        for edge in precedence_rows:
            pred = str(edge.get("predecessor_operation_id"))
            succ = str(edge.get("successor_operation_id"))
            if pred in operation_ids and succ in operation_ids:
                adj[pred].append(succ)
                in_degree[succ] += 1

        queue = deque([n for n, deg in in_degree.items() if deg == 0])
        visited = 0
        while queue:
            curr = queue.popleft()
            visited += 1
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(operation_ids):
            cyclic_nodes = sorted([n for n, deg in in_degree.items() if deg > 0])
            return [f"Cycle involving operations: {cyclic_nodes[:10]}"]
        return []


def validate_manufacturing_logic(
    datasets: Dict[str, List[Dict[str, Any]]],
    min_ops_per_order: int = 1,
    max_ops_per_order: int = 20,
) -> Dict[str, Any]:
    """Validate routing completeness, DAG precedence, capabilities, quantities, and events."""
    issues: List[Dict[str, Any]] = []

    machines = {str(r["machine_id"]): r for r in datasets.get("machines", [])}
    products = {str(r["product_id"]): r for r in datasets.get("products", [])}
    processes = {str(r["process_id"]): r for r in datasets.get("processes", [])}
    orders = {str(r["order_id"]): r for r in datasets.get("orders", [])}
    operations = {str(r["operation_id"]): r for r in datasets.get("operations", [])}
    precedence = datasets.get("operation_precedence", [])
    compatibility = datasets.get("operation_machine_compatibility", [])
    observations = datasets.get("observations", [])
    events = datasets.get("machine_events", [])

    # 1. Every order has operations with valid contiguous sequence numbers
    ops_by_order: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for op in operations.values():
        ops_by_order[str(op["order_id"])].append(op)

    for order_id, order in orders.items():
        order_ops = ops_by_order.get(order_id, [])
        if not order_ops:
            issues.append({"rule": "order_has_operations", "entity": order_id, "message": "Order has zero operations."})
            continue
        if not (min_ops_per_order <= len(order_ops) <= max_ops_per_order):
            issues.append(
                {
                    "rule": "order_operation_count",
                    "entity": order_id,
                    "message": f"Order has {len(order_ops)} ops outside [{min_ops_per_order}, {max_ops_per_order}].",
                }
            )

        seqs = sorted(int(op["sequence_number"]) for op in order_ops)
        expected_seqs = list(range(1, len(order_ops) + 1))
        if seqs != expected_seqs:
            issues.append(
                {
                    "rule": "operation_sequence_continuity",
                    "entity": order_id,
                    "message": f"Expected sequence numbers {expected_seqs}, found {seqs}.",
                }
            )

        # Quantity consistency with parent order
        order_qty = int(order["quantity"])
        for op in order_ops:
            op_qty = op.get("quantity")
            batch = op.get("batch_size")
            if op_qty is not None and int(op_qty) > order_qty:
                issues.append(
                    {
                        "rule": "operation_quantity_consistency",
                        "entity": op["operation_id"],
                        "message": f"Operation quantity {op_qty} exceeds order quantity {order_qty}.",
                    }
                )
            if batch is not None and int(batch) > order_qty:
                issues.append(
                    {
                        "rule": "operation_batch_consistency",
                        "entity": op["operation_id"],
                        "message": f"Operation batch_size {batch} exceeds order quantity {order_qty}.",
                    }
                )

    # 2. Precedence relationships: no self-loops, same-order check, and DAG acyclicity
    for idx, edge in enumerate(precedence):
        pred = str(edge.get("predecessor_operation_id"))
        succ = str(edge.get("successor_operation_id"))
        if pred == succ:
            issues.append({"rule": "precedence_no_self_loop", "entity": pred, "message": f"Self-loop at row {idx}."})
        elif pred in operations and succ in operations:
            if operations[pred]["order_id"] != operations[succ]["order_id"]:
                issues.append(
                    {
                        "rule": "precedence_same_order",
                        "entity": f"{pred}->{succ}",
                        "message": "Precedence edge spans across different orders.",
                    }
                )

    for cycle_msg in _detect_precedence_cycles(set(operations.keys()), precedence):
        issues.append({"rule": "precedence_dag_acyclic", "entity": "operation_precedence", "message": cycle_msg})

    # 3. Every operation has >= 1 compatible machine & capability alignment
    compat_machines_by_op: Dict[str, Set[str]] = defaultdict(set)
    for idx, row in enumerate(compatibility):
        if row.get("compatible") is True:
            op_id = str(row["operation_id"])
            m_id = str(row["machine_id"])
            compat_machines_by_op[op_id].add(m_id)
            if op_id in operations and m_id in machines:
                proc_id = str(operations[op_id]["process_id"])
                m_type = str(machines[m_id]["machine_type"])
                if (proc_id, m_type) not in PROCESS_MACHINE_CAPABILITIES:
                    issues.append(
                        {
                            "rule": "capability_compatibility_alignment",
                            "entity": f"{op_id}@{m_id}",
                            "message": f"Machine type {m_type} cannot perform process {proc_id} (row {idx}).",
                        }
                    )

    for op_id, op in operations.items():
        if str(op["process_id"]) not in processes:
            issues.append({"rule": "valid_operation_process", "entity": op_id, "message": "Invalid process_id."})
        if not compat_machines_by_op.get(op_id):
            issues.append(
                {
                    "rule": "operation_has_compatible_machine",
                    "entity": op_id,
                    "message": "Operation has zero compatible machines.",
                }
            )

    # 4. Observation manufacturing consistency
    for idx, obs in enumerate(observations):
        op_id = str(obs["operation_id"])
        m_id = str(obs["machine_id"])
        if op_id in operations:
            op = operations[op_id]
            if str(obs["process_id"]) != str(op["process_id"]):
                issues.append(
                    {
                        "rule": "observation_process_match",
                        "entity": obs["observation_id"],
                        "message": f"Observation process {obs['process_id']} != operation process {op['process_id']} (row {idx}).",
                    }
                )
            order = orders.get(str(op["order_id"]))
            if order is not None:
                if str(obs["product_id"]) != str(order["product_id"]):
                    issues.append(
                        {
                            "rule": "observation_product_match",
                            "entity": obs["observation_id"],
                            "message": "Observation product_id does not match parent order product_id.",
                        }
                    )
                prod = products.get(str(order["product_id"]))
                if prod is not None and str(obs["material_id"]) != str(prod["material_id"]):
                    issues.append(
                        {
                            "rule": "observation_material_match",
                            "entity": obs["observation_id"],
                            "message": "Observation material_id does not match product material_id.",
                        }
                    )
        if m_id in machines and str(obs["machine_type"]) != str(machines[m_id]["machine_type"]):
            issues.append(
                {
                    "rule": "observation_machine_type_match",
                    "entity": obs["observation_id"],
                    "message": "Observation machine_type does not match machine master record.",
                }
            )
        if m_id not in compat_machines_by_op.get(op_id, set()):
            issues.append(
                {
                    "rule": "observation_machine_compatibility",
                    "entity": obs["observation_id"],
                    "message": f"Observation executed on incompatible machine {m_id} for {op_id}.",
                }
            )

    # 5. Machine event validity
    for idx, evt in enumerate(events):
        event_type = evt.get("event_type")
        event_id = evt.get("event_id")

        if event_type != "MATERIAL_DELAY" and evt.get("machine_id") is None:
            issues.append(
                {
                    "rule": "event_machine_required",
                    "entity": event_id,
                    "message": f"Non-MATERIAL_DELAY event at row {idx} missing machine_id.",
                }
            )

        st = evt.get("start_time")
        dur = evt.get("duration")

        if isinstance(st, (int, float)) and isinstance(dur, (int, float)):
            if st < 0 or dur < 0:
                issues.append(
                    {
                        "rule": "event_timestamps_valid",
                        "entity": event_id,
                        "message": "Event start_time and duration must be nonnegative.",
                    }
                )

            # Zero duration is reserved for REPAIR completion milestones.
            if dur == 0 and event_type != "REPAIR":
                issues.append(
                    {
                        "rule": "event_duration_positive",
                        "entity": event_id,
                        "message": (
                            f"{event_type} events must have a positive duration; "
                            "zero duration is reserved for REPAIR completion milestones."
                        ),
                    }
                )

    return {
        "is_valid": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
    }
