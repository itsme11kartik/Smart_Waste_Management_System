"""
main.py
-------
End-to-end analysis pipeline for the IoT Smart Waste Management research paper.
Run: python main.py

Outputs are saved to the outputs/ directory.
"""

import sys
import time
from pathlib import Path

# Allow imports from src/ and data/
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "data"))

# ── 1. Data generation ─────────────────────────────────────────────────────────
from generate_data import generate_sensor_telemetry, generate_communication_logs, generate_power_log

# ── 2. Analysis modules ────────────────────────────────────────────────────────
from sensor_analysis import (
    run_sensor_analysis,
    plot_sensor_accuracy,
    plot_sensor_timeseries,
    plot_error_distributions,
    plot_fill_alerts,
)
from communication_analysis import (
    run_communication_analysis,
    plot_latency_comparison,
    plot_packet_loss,
    plot_latency_over_time,
)
from power_analysis import (
    run_power_analysis,
    plot_power_distribution,
    plot_power_timeline,
    plot_energy_breakdown,
)
from route_optimization import run_route_optimization
from cloud_analysis import run_cloud_analysis
from comparative_analysis import run_comparative_analysis


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def main() -> None:
    t0 = time.time()
    print("IoT Smart Waste Management — Data Analysis Pipeline")
    print("Research Paper: Kartik & Shikha Tuteja, Chitkara University")

    # ── Step 1: Generate datasets ──────────────────────────────────────────────
    section("STEP 1 — Generating Synthetic Sensor Data")
    sensor_df = generate_sensor_telemetry(n=1000)
    comm_df   = generate_communication_logs(n=1000)
    power_df  = generate_power_log(n=500)

    # ── Step 2: Sensor analysis ────────────────────────────────────────────────
    section("STEP 2 — Sensor Accuracy & Reliability (Table II)")
    sensor_summary = run_sensor_analysis(sensor_df)
    plot_sensor_accuracy(sensor_df)
    plot_sensor_timeseries(sensor_df)
    plot_error_distributions(sensor_df)
    plot_fill_alerts(sensor_df)

    # ── Step 3: Communication analysis ────────────────────────────────────────
    section("STEP 3 — Communication Performance (Table III)")
    comm_summary = run_communication_analysis(comm_df)
    plot_latency_comparison(comm_df)
    plot_packet_loss(comm_df)
    plot_latency_over_time(comm_df)

    # ── Step 4: Power analysis ─────────────────────────────────────────────────
    section("STEP 4 — Power Consumption (Section V-D)")
    power_summary = run_power_analysis(power_df)
    plot_power_distribution(power_df)
    plot_power_timeline(power_df)
    plot_energy_breakdown(power_summary)

    # ── Step 5: Route optimisation ─────────────────────────────────────────────
    section("STEP 5 — Route Optimisation (Section IV-C)")
    run_route_optimization()

    # ── Step 6: Cloud & SNN/CNN ────────────────────────────────────────────────
    section("STEP 6 — Cloud Stress-Test & SNN vs CNN (Sections V-E, VI-C)")
    run_cloud_analysis()

    # ── Step 7: Comparative analysis ──────────────────────────────────────────
    section("STEP 7 — Comparison vs Prior Works (Fig III/IV)")
    run_comparative_analysis()

    # ── Done ───────────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ✅ Pipeline complete in {elapsed:.1f}s")
    print(f"  📁 All outputs saved to: outputs/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
