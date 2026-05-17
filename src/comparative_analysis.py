"""
comparative_analysis.py
-----------------------
Benchmarks the proposed system against prior published works.
Reproduces Fig III and Fig IV from Section V of the paper.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def get_prior_works_data() -> pd.DataFrame:
    """
    Manually encoded comparison table from the paper (Fig III / Fig IV).
    Prior works cited: Al Mamun et al., Gupta et al., Reddy et al.,
    Khan & Pathak, Jadhav & Joshi, Choudhary et al.
    """
    data = {
        "System": [
            "Al Mamun et al.\n(2020)",
            "Gupta et al.\n(2021)",
            "Reddy et al.\n(2022)",
            "Khan & Pathak\n(2021)",
            "Jadhav & Joshi\n(2018)",
            "Proposed System\n(This Work)",
        ],
        "Fill Accuracy (%)": [92.0, 89.5, 91.2, 93.0, 88.5, 97.8],
        "Latency (s)":       [5.8,  6.2,  8.2,  5.1,  7.5,  2.4],
        "Power (mW)":        [480,  540,  510,  450,  520,  310],
        "Efficiency (%)":    [88.0, 85.5, 87.0, 89.0, 84.0, 96.4],
        "Multi-Sensor":      [False, False, True, False, False, True],
        "Cloud Integration": [True,  True,  True, True,  False, True],
        "Route Optimization":[False, True,  True, False, False, True],
        "Year":              [2020,  2021,  2022, 2021,  2018,  2024],
    }
    return pd.DataFrame(data)


def run_comparative_analysis() -> None:
    df = get_prior_works_data()
    proposed = df[df["System"].str.contains("Proposed")].iloc[0]

    print("\n── Comparative Analysis vs Prior Works (Fig III/IV) ──────────────")
    print(df[["System", "Fill Accuracy (%)", "Latency (s)",
              "Power (mW)", "Efficiency (%)"]].to_string(index=False))

    latency_improv  = (df[~df["System"].str.contains("Proposed")]["Latency (s)"].mean()
                       - proposed["Latency (s)"]) / \
                       df[~df["System"].str.contains("Proposed")]["Latency (s)"].mean() * 100
    power_improv    = (df[~df["System"].str.contains("Proposed")]["Power (mW)"].mean()
                       - proposed["Power (mW)"]) / \
                       df[~df["System"].str.contains("Proposed")]["Power (mW)"].mean() * 100

    print(f"\n  Latency improvement over prior avg : {latency_improv:.1f}%")
    print(f"  Power   improvement over prior avg : {power_improv:.1f}%")

    _plot_comparative_bar(df)
    _plot_radar(df)
    _plot_feature_heatmap(df)


def _plot_comparative_bar(df: pd.DataFrame) -> None:
    """Grouped bar chart — four key metrics for all systems."""
    metrics = ["Fill Accuracy (%)", "Latency (s)", "Power (mW)", "Efficiency (%)"]
    x = np.arange(len(df))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#E91E63"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(x, df[metric], color=colors, edgecolor="black", width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(df["System"], fontsize=7)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_ylabel(metric)

        # Highlight proposed system bar
        bars[-1].set_edgecolor("gold")
        bars[-1].set_linewidth(2.5)

        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.005,
                    f"{bar.get_height()}", ha="center", va="bottom", fontsize=7)

    plt.suptitle("Fig III — Comparative Analysis: Proposed vs Prior Works",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "comparative_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[comparative] Saved → {path}")


def _plot_radar(df: pd.DataFrame) -> None:
    """Radar / spider chart for multi-dimensional comparison."""
    metrics = ["Fill Accuracy (%)", "Efficiency (%)"]
    # Normalise latency and power (lower is better → invert)
    df_norm = df.copy()
    df_norm["Latency Score"]   = 100 - (df["Latency (s)"] / df["Latency (s)"].max()) * 40
    df_norm["Power Score"]     = 100 - (df["Power (mW)"] / df["Power (mW)"].max()) * 40
    radar_cols = ["Fill Accuracy (%)", "Efficiency (%)", "Latency Score", "Power Score"]

    N = len(radar_cols)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    colors = ["#BDBDBD"] * (len(df) - 1) + ["#E91E63"]
    alphas = [0.2] * (len(df) - 1) + [0.4]

    for i, (_, row) in enumerate(df_norm.iterrows()):
        values = [row[c] for c in radar_cols]
        values += values[:1]
        ax.plot(angles, values, color=colors[i], linewidth=1.5 if i < len(df) - 1 else 2.5,
                label=row["System"].replace("\n", " "))
        ax.fill(angles, values, color=colors[i], alpha=alphas[i])

    ax.set_thetagrids(np.degrees(angles[:-1]), radar_cols)
    ax.set_ylim(50, 105)
    ax.set_title("System Performance Radar Chart", fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)

    plt.tight_layout()
    path = OUTPUT_DIR / "radar_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[comparative] Saved → {path}")


def _plot_feature_heatmap(df: pd.DataFrame) -> None:
    """Binary feature support heatmap across systems."""
    features = ["Multi-Sensor", "Cloud Integration", "Route Optimization"]
    matrix = df[features].astype(int).values

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix.T, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["System"], fontsize=7, rotation=20, ha="right")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)

    for r in range(len(features)):
        for c in range(len(df)):
            ax.text(c, r, "✓" if matrix[c, r] else "✗",
                    ha="center", va="center", fontsize=14,
                    color="white" if matrix[c, r] else "black")

    ax.set_title("Fig IV — Feature Support Across Systems", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "feature_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[comparative] Saved → {path}")
