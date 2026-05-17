"""
route_optimization.py
---------------------
Implements Dijkstra's Algorithm and a Genetic Algorithm for collection
route planning — both algorithms described in Section IV-C of the paper.
Uses NetworkX for graph construction.
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import random
from pathlib import Path
from typing import List, Tuple

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RNG = np.random.default_rng(42)
random.seed(42)


# ── Graph construction ─────────────────────────────────────────────────────────

def build_bin_graph(n_bins: int = 20, area_km: float = 5.0) -> nx.Graph:
    """
    Build a random planar graph representing bins in an urban grid.
    Edge weights = geographic distance (km) × fill-level penalty.
    """
    G = nx.Graph()

    # Place bins on a random grid
    positions = {i: (RNG.uniform(0, area_km), RNG.uniform(0, area_km)) for i in range(n_bins)}
    fill_levels = {i: int(RNG.uniform(10, 100)) for i in range(n_bins)}  # % full

    for i in range(n_bins):
        G.add_node(i, pos=positions[i], fill=fill_levels[i])

    # Connect each bin to its 3 nearest neighbours
    for i in range(n_bins):
        distances = sorted(
            [(j, np.linalg.norm(np.array(positions[i]) - np.array(positions[j])))
             for j in range(n_bins) if j != i],
            key=lambda x: x[1],
        )
        for j, dist in distances[:3]:
            if not G.has_edge(i, j):
                fill_penalty = (G.nodes[j]["fill"] / 100) * 0.3
                weight = dist * (1 + fill_penalty)
                G.add_edge(i, j, distance=round(dist, 3), weight=round(weight, 3))

    return G


# ── Dijkstra route optimisation ────────────────────────────────────────────────

def dijkstra_route(G: nx.Graph, start: int, threshold: int = 75) -> Tuple[List[int], float]:
    """
    Compute the shortest-path collection tour for bins above the fill threshold.
    Uses NetworkX's Dijkstra implementation.
    """
    priority_bins = [n for n, d in G.nodes(data=True) if d["fill"] >= threshold]
    if not priority_bins:
        return [], 0.0

    # Greedy nearest-next Dijkstra tour
    route = [start]
    remaining = set(priority_bins)
    if start in remaining:
        remaining.discard(start)

    current = start
    total_dist = 0.0

    while remaining:
        # shortest path distance from current to each remaining bin
        best_node, best_dist = min(
            ((n, nx.dijkstra_path_length(G, current, n, weight="weight"))
             for n in remaining),
            key=lambda x: x[1],
        )
        route.append(best_node)
        total_dist += best_dist
        remaining.discard(best_node)
        current = best_node

    # Return to depot
    return_dist = nx.dijkstra_path_length(G, current, start, weight="weight")
    route.append(start)
    total_dist += return_dist

    return route, round(total_dist, 3)


# ── Genetic Algorithm ──────────────────────────────────────────────────────────

def genetic_algorithm_route(
    G: nx.Graph,
    target_bins: List[int],
    pop_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.1,
) -> Tuple[List[int], float]:
    """
    Heuristic GA route optimisation for large-scale deployments.
    Chromosome: permutation of target_bins.
    """
    if not target_bins:
        return [], 0.0

    def route_cost(perm: List[int]) -> float:
        cost = 0.0
        for a, b in zip(perm, perm[1:]):
            try:
                cost += nx.dijkstra_path_length(G, a, b, weight="weight")
            except nx.NetworkXNoPath:
                cost += 999
        return cost

    # Initialise population
    population = [random.sample(target_bins, len(target_bins)) for _ in range(pop_size)]
    best_route = min(population, key=route_cost)
    best_cost  = route_cost(best_route)
    history    = [best_cost]

    for gen in range(generations):
        # Tournament selection
        parents = []
        for _ in range(pop_size):
            contestants = random.sample(population, 4)
            parents.append(min(contestants, key=route_cost))

        # Single-point crossover
        children = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[min(i + 1, pop_size - 1)]
            cx = random.randint(1, len(p1) - 1)
            child = p1[:cx] + [g for g in p2 if g not in p1[:cx]]
            children.append(child)
            children.append(p2[:cx] + [g for g in p1 if g not in p2[:cx]])

        # Mutation (swap two genes)
        for child in children:
            if random.random() < mutation_rate:
                a, b = random.sample(range(len(child)), 2)
                child[a], child[b] = child[b], child[a]

        population = children[:pop_size]
        gen_best   = min(population, key=route_cost)
        gen_cost   = route_cost(gen_best)

        if gen_cost < best_cost:
            best_cost  = gen_cost
            best_route = gen_best

        history.append(best_cost)

    return best_route, round(best_cost, 3), history


def run_route_optimization() -> None:
    """Build graph, run both algorithms, print comparison, save plots."""
    G = build_bin_graph(n_bins=20)

    # ── Dijkstra
    d_route, d_cost = dijkstra_route(G, start=0, threshold=75)
    print("\n── Route Optimisation (Section IV-C) ─────────────────────────────")
    print(f"  Dijkstra route : {d_route}")
    print(f"  Dijkstra cost  : {d_cost:.3f} (weighted km)")

    # ── GA
    priority_bins = [n for n, data in G.nodes(data=True) if data["fill"] >= 75]
    ga_result = genetic_algorithm_route(G, target_bins=priority_bins)
    ga_route, ga_cost, ga_history = ga_result
    print(f"  GA route       : {ga_route}")
    print(f"  GA cost        : {ga_cost:.3f} (weighted km)")
    print(f"  GA improvement : {((d_cost - ga_cost) / d_cost * 100):.1f}% vs greedy Dijkstra")

    _plot_graph(G, d_route, ga_route)
    _plot_ga_convergence(ga_history)


def _plot_graph(G: nx.Graph, dijkstra_route: List[int], ga_route: List[int]) -> None:
    """Draw the bin graph with both routes overlaid."""
    pos   = nx.get_node_attributes(G, "pos")
    fills = [G.nodes[n]["fill"] for n in G.nodes]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, route, title, color in [
        (axes[0], dijkstra_route, "Dijkstra's Algorithm Route", "#1565C0"),
        (axes[1], ga_route,       "Genetic Algorithm Route",    "#B71C1C"),
    ]:
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#BDBDBD", width=0.8)
        node_colors = [f/100 for f in fills]
        nodes = nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                                       cmap=cm.RdYlGn_r, node_size=400, vmin=0, vmax=1)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=7)

        # Draw route edges
        route_edges = [(route[i], route[i+1]) for i in range(len(route)-1)
                       if G.has_edge(route[i], route[i+1])]
        nx.draw_networkx_edges(G, pos, edgelist=route_edges, ax=ax,
                               edge_color=color, width=2.5, arrows=True)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")

    plt.suptitle("Route Optimisation — Dijkstra vs Genetic Algorithm", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "route_optimization.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[route_optim] Saved → {path}")


def _plot_ga_convergence(history: List[float]) -> None:
    """Plot GA fitness (cost) convergence over generations."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history, color="#B71C1C", linewidth=1.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Route Cost (weighted km)")
    ax.set_title("Genetic Algorithm Convergence", fontsize=12, fontweight="bold")
    ax.fill_between(range(len(history)), history, alpha=0.15, color="#B71C1C")
    plt.tight_layout()
    path = OUTPUT_DIR / "ga_convergence.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[route_optim] Saved → {path}")
