"""Directed wire cycles with time and fee constraints."""

from itertools import product
import networkx as nx
import pandas as pd
from .config import TH


def plausible(cycle: list, graph: nx.DiGraph) -> bool:
    """Try each starting edge and event combination, including repeat transfers."""
    edges = [graph[u][v]["events"] for u, v in zip(cycle, cycle[1:] + cycle[:1])]
    for events in product(*edges):
        start = min(range(len(events)), key=lambda i: events[i][0])
        ordered = events[start:] + events[:start]
        if ordered[-1][0] - ordered[0][0] > pd.Timedelta(days=TH["cycle_days"]):
            continue
        if all(
            t < u and TH["cycle_retention"] * a <= b <= a
            for (t, a), (u, b) in zip(ordered, ordered[1:])
        ):
            return True
    return False


def detect_round_tripping(tx: pd.DataFrame) -> tuple:
    """Find complete cycles with sequential payments and limited fee decay."""
    graph = nx.DiGraph()
    internal = tx.channel.eq("Wire") & tx.counterparty_id.isin(tx.customer_id)
    for row in tx[internal].itertuples():
        graph.add_edge(row.customer_id, row.counterparty_id)
        graph[row.customer_id][row.counterparty_id].setdefault("events", []).append(
            (row.timestamp, row.amount)
        )
    cycles = sorted(
        min(c[i:] + c[:i] for i in range(len(c)))
        for c in nx.simple_cycles(graph, length_bound=TH["cycle_max"])
        if len(c) >= TH["cycle_min"] and plausible(c, graph)
    )
    flags = {}
    for cycle in cycles:
        for cid in cycle:
            flags.setdefault(
                cid,
                (
                    cid,
                    "ROUND_TRIPPING",
                    "Sequential wire cycle " + " → ".join(cycle + [cycle[0]]),
                ),
            )
    return (
        pd.DataFrame(flags.values(), columns=["customer_id", "rule", "reason"]),
        cycles,
        graph,
    )
