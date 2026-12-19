from .config import TH
import pandas as pd
import numpy as np
import networkx as nx


def detect_round_tripping(
    tx: pd.DataFrame, min_cycle: int = TH["cycle_min"], max_cycle: int = TH["cycle_max"]
) -> tuple:
    """Build a directed transaction graph and search for short cycles (money returning to origin) —
    the network-analysis signature of round-tripping / layering."""
    G = nx.DiGraph()
    wire_tx = tx[tx.channel == "Wire"]
    for _, row in wire_tx.iterrows():
        G.add_edge(row.customer_id, row.counterparty_id, weight=row.amount)
    cycles = []
    try:
        for cycle in nx.simple_cycles(G, length_bound=max_cycle):
            if min_cycle <= len(cycle) <= max_cycle:
                cycles.append(cycle)
    except TypeError:
        # older networkx without length_bound
        for cycle in nx.simple_cycles(G):
            if min_cycle <= len(cycle) <= max_cycle:
                cycles.append(cycle)
    # Canonical rotations make evidence independent of hash iteration order.
    cycles = sorted(min(c[i:] + c[:i] for i in range(len(c))) for c in cycles)
    flags = []
    seen = set()
    for cyc in cycles:
        for node in cyc:
            if node.startswith("CUST") and node not in seen:
                seen.add(node)
                flags.append(
                    {
                        "customer_id": node,
                        "rule": "ROUND_TRIPPING",
                        "reason": f"Participant in a {len(cyc)}-hop circular wire pattern "
                        f"({' -> '.join(cyc)} -> {cyc[0]})",
                    }
                )
    return pd.DataFrame(flags, columns=["customer_id", "rule", "reason"]), cycles, G
