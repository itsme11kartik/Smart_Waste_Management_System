"""
cloud_analysis.py
-----------------
Analyses cloud layer stress-test results and the CNN-to-SNN conversion
energy comparison described in Section V-C and Section VI-C.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RNG = np.random.default_rng(42)


# ── Cloud stress test ──────────────────────────────────────────────────────────

def simulate_cloud_stress_test(n_records: int = 1000) -> pd.DataFrame:
    """
    Simulate 1,000-node cloud stress test.
    Targets: avg processing 1.2 s, 99.3% data integrity.
    """
    processing_times = np.abs(RNG.normal(1.2, 0.25, n_records))
    integrity = RNG.random(n_records) < 0.993  # 99.3% success

    df = pd.DataFrame({
        "record_id": range(n_records),
        "processing_time_s": processing_times.round(3),
        "data_integrity": integrity,
        "node_id": RNG.integers(1, 1001, n_records),
    })
    return df


def run_cloud_analysis() -> None:
    df = simulate_cloud_stress_test()

    integrity_pct  = df["data_integrity"].mean() * 100
    avg_processing = df["processing_time_s"].mean()
    p99_processing = df["processing_time_s"].quantile(0.99)

    print("\n── Cloud Stress-Test Summary (Section V-E) ──────────────────────")
    print(f"  Records tested        : {len(df)}")
    print(f"  Data integrity        : {integrity_pct:.2f}%  (target: 99.3%)")
    print(f"  Avg processing time   : {avg_processing:.3f} s  (target: 1.2 s)")
    print(f"  P99 processing time   : {p99_processing:.3f} s")

    _plot_cloud_processing(df)
    _plot_snn_cnn_comparison()


def _plot_cloud_processing(df: pd.DataFrame) -> None:
    """Histogram of cloud processing times."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["processing_time_s"], bins=40, color="#1565C0", edgecolor="black", alpha=0.8)
    axes[0].axvline(1.2, color="red", linestyle="--", label="Target 1.2 s")
    axes[0].set_title("Cloud Processing Time Distribution", fontweight="bold")
    axes[0].set_xlabel("Processing Time (s)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    # Integrity per node (sample 50 nodes)
    node_integrity = (
        df.groupby("node_id")["data_integrity"]
        .mean()
        .mul(100)
        .reset_index()
        .sample(50, random_state=42)
        .sort_values("node_id")
    )
    axes[1].bar(range(len(node_integrity)), node_integrity["data_integrity"],
                color="#43A047", edgecolor="black", alpha=0.75)
    axes[1].axhline(99.3, color="red", linestyle="--", label="Target 99.3%")
    axes[1].set_ylim(90, 101)
    axes[1].set_title("Data Integrity % — Sample of 50 Nodes", fontweight="bold")
    axes[1].set_xlabel("Node Index (sample)")
    axes[1].set_ylabel("Data Integrity (%)")
    axes[1].legend()

    plt.suptitle("Cloud Layer Stress-Test Results (1 000 Nodes)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "cloud_stress_test.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[cloud_analysis] Saved → {path}")


# ── SNN vs CNN comparison ──────────────────────────────────────────────────────

def _plot_snn_cnn_comparison() -> None:
    """
    Bar chart comparing CNN vs SNN on energy, inference time, and accuracy.
    Values from Section VI-C of the paper.
    """
    metrics = {
        "Energy (mJ)":        {"CNN": 9.8,  "SNN": 3.2},
        "Inference Time (ms)": {"CNN": 25.5, "SNN": 8.5},
        "Accuracy (%)":        {"CNN": 97.6, "SNN": 94.8},
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = {"CNN": "#1565C0", "SNN": "#E65100"}

    for ax, (metric, vals) in zip(axes, metrics.items()):
        bars = ax.bar(list(vals.keys()), list(vals.values()),
                      color=list(colors.values()), edgecolor="black", width=0.4)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_ylabel(metric)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{bar.get_height()}", ha="center", va="bottom", fontsize=11, fontweight="bold")

        if "Energy" in metric or "Time" in metric:
            reduction = (vals["CNN"] - vals["SNN"]) / vals["CNN"] * 100
            ax.set_title(f"{metric}\n↓ {reduction:.1f}% reduction with SNN",
                         fontsize=10, fontweight="bold")

    cnn_patch = mpatches.Patch(color="#1565C0", label="CNN (baseline)")
    snn_patch = mpatches.Patch(color="#E65100", label="SNN (neuromorphic)")
    fig.legend(handles=[cnn_patch, snn_patch], loc="upper center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, 1.02))

    plt.suptitle("CNN-to-SNN Conversion Analysis (Section VI-C)", fontsize=13, fontweight="bold",
                 y=1.06)
    plt.tight_layout()
    path = OUTPUT_DIR / "snn_cnn_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[cloud_analysis] Saved → {path}")
