from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx


def dashboard(out: Path, cycles: list, graph: nx.DiGraph, counts: list) -> None:
    """Export wire cycles and customer counts."""
    out.mkdir(exist_ok=True, parents=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    nodes = sorted({node for cycle in cycles for node in cycle})
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(sorted(graph.subgraph(nodes).edges()))
    pos = {}
    components = sorted(nx.weakly_connected_components(g), key=min)
    for i, group in enumerate(components):
        x, y = 4 * (i % 2), -3 * (i // 2)
        rings = [c for c in cycles if c[0] in group]
        if len(rings) == 1:
            pos.update(nx.circular_layout(rings[0], center=(x, y)))
        elif (
            len(rings) == 2 and len(rings[0]) == len(rings[1]) == 4 and len(group) == 7
        ):
            # Place overlapping rings on opposite sides of their shared customer.
            shared = next(iter(set(rings[0]) & set(rings[1])))
            for ring, side in zip(rings, (-1, 1)):
                j = ring.index(shared)
                a, b, c, d = ring[j:] + ring[:j]
                pos.update(
                    {
                        a: (x, y),
                        b: (x + 0.8 * side, y + 0.85),
                        c: (x + 1.6 * side, y),
                        d: (x + 0.8 * side, y - 0.85),
                    }
                )
        else:
            component = nx.Graph()
            component.add_nodes_from(sorted(group))
            component.add_edges_from(sorted(g.subgraph(group).edges()))
            pos.update(nx.kamada_kawai_layout(component, center=(x, y)))
    ax.margins(0.18)
    nx.draw_networkx(
        g,
        pos=pos,
        node_color="#a6dfdb",
        node_size=1200,
        font_size=8,
        ax=ax,
        labels={node: node.removeprefix("CUST") for node in g},
        edge_color="#24565c",
        arrowsize=18,
    )
    ax.set_title("Circular wire transfers · development")
    ax.axis("off")
    fig.savefig(out / "network.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(
        [
            "Customers",
            "Any flag",
            "High or critical",
            "High or critical with multiple flags",
        ],
        counts,
        color="#167479",
    )
    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()
    ax.set_title("Investigation funnel · development")
    fig.savefig(out / "funnel.png", bbox_inches="tight")
    plt.close(fig)


def precision_recall(out: Path, curves: dict) -> None:
    """Plot both clean ranking curves."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, (recall, precision)), color in zip(
        curves.items(), ["#126c71", "#ae4825"]
    ):
        ax.plot(recall, precision, label=name, color=color)
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Composite score · any injected typology",
        ylim=(0, 1.05),
    )
    ax.legend()
    fig.savefig(out / "precision-recall.png", bbox_inches="tight")
    plt.close(fig)
