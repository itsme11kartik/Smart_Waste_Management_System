"""
power_analysis.py
-----------------
Models and visualises active/sleep power consumption.
Reproduces Section V-D figures from the paper.
Target: Active 310 mW, Sleep 45 mW, Daily ~6.8 Wh.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Design targets (Section V-D, Section III-C)
TARGET_ACTIVE_MW = 310
TARGET_SLEEP_MW  = 45
TARGET_DAILY_WH  = 6.8
MAX_ACTIVE_MW    = 350


def run_power_analysis(df: pd.DataFrame) -> dict:
    """Summarise power consumption; verify targets are met."""
    active = df[df["state"] == "active"]["power_mw"]
    sleep  = df[df["state"] == "sleep"]["power_mw"]

    # Duty-cycle weighted daily energy (assuming 60 % active, 40 % sleep over 24 h)
    avg_power_mw = active.mean() * 0.6 + sleep.mean() * 0.4
    daily_wh     = avg_power_mw * 24 / 1000

    summary = {
        "Active Mean (mW)":  round(active.mean(), 2),
        "Active Std (mW)":   round(active.std(), 2),
        "Active Max (mW)":   round(active.max(), 2),
        "Sleep Mean (mW)":   round(sleep.mean(), 2),
        "Sleep Std (mW)":    round(sleep.std(), 2),
        "Estimated Daily Wh": round(daily_wh, 2),
        "Under 350 mW limit": bool(active.mean() < MAX_ACTIVE_MW),
        "Under 50 mW sleep":  bool(sleep.mean() < 50),
    }

    print("\n── Power Consumption Summary (Section V-D) ─────────────────────")
    for k, v in summary.items():
        print(f"  {k:<30} {v}")
    return summary


def plot_power_distribution(df: pd.DataFrame) -> None:
    """Histogram of active vs sleep power consumption."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    active = df[df["state"] == "active"]["power_mw"]
    sleep  = df[df["state"] == "sleep"]["power_mw"]

    axes[0].hist(active, bins=30, color="#1565C0", edgecolor="black", alpha=0.85)
    axes[0].axvline(TARGET_ACTIVE_MW, color="green", linestyle="--",
                    label=f"Target {TARGET_ACTIVE_MW} mW")
    axes[0].axvline(MAX_ACTIVE_MW, color="red", linestyle="--",
                    label=f"Limit {MAX_ACTIVE_MW} mW")
    axes[0].set_title("Active Mode Power Consumption", fontweight="bold")
    axes[0].set_xlabel("Power (mW)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    axes[1].hist(sleep, bins=25, color="#43A047", edgecolor="black", alpha=0.85)
    axes[1].axvline(TARGET_SLEEP_MW, color="blue", linestyle="--",
                    label=f"Target {TARGET_SLEEP_MW} mW")
    axes[1].axvline(50, color="red", linestyle="--", label="Limit 50 mW")
    axes[1].set_title("Sleep Mode Power Consumption", fontweight="bold")
    axes[1].set_xlabel("Power (mW)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.suptitle("Power Consumption Distributions — Active vs Sleep", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUTPUT_DIR / "power_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[power_analysis] Saved → {path}")


def plot_power_timeline(df: pd.DataFrame) -> None:
    """Step plot of power consumption over time showing duty-cycling."""
    sample = df.head(100).copy()
    colors = sample["state"].map({"active": "#1565C0", "sleep": "#43A047"})

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.step(sample["timestamp"], sample["power_mw"], where="post", linewidth=1.3, color="#333")
    ax.fill_between(sample["timestamp"], sample["power_mw"], step="post",
                    color=colors, alpha=0.4)
    ax.axhline(MAX_ACTIVE_MW, color="red", linestyle="--", linewidth=1, label="Max 350 mW")
    ax.axhline(50, color="green", linestyle=":", linewidth=1, label="Sleep limit 50 mW")
    ax.set_ylabel("Power (mW)")
    ax.set_title("Power Consumption Timeline — Duty Cycling Active/Sleep")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    path = OUTPUT_DIR / "power_timeline.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[power_analysis] Saved → {path}")


def plot_energy_breakdown(summary: dict) -> None:
    """Pie chart of daily energy consumption breakdown."""
    # 60% active, 40% sleep of 24 h
    active_wh = summary["Active Mean (mW)"] * 0.6 * 24 / 1000
    sleep_wh  = summary["Sleep Mean (mW)"]  * 0.4 * 24 / 1000
    total     = active_wh + sleep_wh

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        [active_wh, sleep_wh],
        labels=["Active (60%)", "Sleep (40%)"],
        autopct="%1.1f%%",
        colors=["#1565C0", "#43A047"],
        startangle=90,
        explode=[0.05, 0],
    )
    ax.set_title(f"Daily Energy Budget — {total:.2f} Wh\n(Target: {TARGET_DAILY_WH} Wh)",
                 fontsize=12, fontweight="bold")
    path = OUTPUT_DIR / "energy_breakdown.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[power_analysis] Saved → {path}")
