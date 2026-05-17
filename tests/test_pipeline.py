"""
test_pipeline.py
----------------
Basic unit tests for the analysis pipeline.
Run: python -m pytest tests/
"""

import sys
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

from generate_data import generate_sensor_telemetry, generate_communication_logs, generate_power_log
from sensor_analysis import compute_accuracy, run_sensor_analysis
from communication_analysis import run_communication_analysis
from power_analysis import run_power_analysis


# ── Data generation tests ──────────────────────────────────────────────────────

class TestDataGeneration:
    def test_sensor_telemetry_shape(self):
        df = generate_sensor_telemetry(n=100)
        assert len(df) == 100
        assert "fill_obs_cm" in df.columns
        assert "gas_obs_ppm" in df.columns
        assert "weight_obs_kg" in df.columns

    def test_fill_level_bounds(self):
        df = generate_sensor_telemetry(n=500)
        assert df["fill_pct"].between(0, 100).all()
        assert df["weight_obs_kg"].ge(0).all()

    def test_communication_log_channels(self):
        df = generate_communication_logs(n=200)
        assert set(df["channel"].unique()).issubset({"WiFi", "GSM"})

    def test_power_log_states(self):
        df = generate_power_log(n=200)
        assert set(df["state"].unique()).issubset({"active", "sleep"})
        assert df["power_mw"].ge(0).all()


# ── Sensor analysis tests ──────────────────────────────────────────────────────

class TestSensorAnalysis:
    def test_compute_accuracy_perfect(self):
        gt = np.array([10.0, 20.0, 30.0])
        obs = np.array([10.0, 20.0, 30.0])
        result = compute_accuracy(gt, obs)
        assert result["MAE"] == 0.0
        assert result["Accuracy (%)"] == 100.0

    def test_compute_accuracy_with_noise(self):
        rng = np.random.default_rng(0)
        gt = rng.uniform(0, 100, 500)
        obs = gt + rng.normal(0, 1.8, 500)
        result = compute_accuracy(gt, obs)
        assert result["Accuracy (%)"] > 90.0

    def test_sensor_summary_index(self):
        df = generate_sensor_telemetry(n=200)
        summary = run_sensor_analysis(df)
        assert "HC-SR04 Ultrasonic" in summary.index
        assert "MQ-135 Gas Sensor" in summary.index
        assert "HX711 Load Sensor" in summary.index


# ── Communication analysis tests ───────────────────────────────────────────────

class TestCommunicationAnalysis:
    def test_summary_channels(self):
        df = generate_communication_logs(n=300)
        summary = run_communication_analysis(df)
        assert "WiFi" in summary.index or "GSM" in summary.index

    def test_latency_positive(self):
        df = generate_communication_logs(n=300)
        assert (df["latency_s"] >= 0).all()

    def test_packet_loss_range(self):
        df = generate_communication_logs(n=1000)
        wifi_loss = df[df["channel"] == "WiFi"]["packet_lost"].mean()
        gsm_loss  = df[df["channel"] == "GSM"]["packet_lost"].mean()
        # Should be in expected order: GSM has higher loss
        assert wifi_loss < gsm_loss or abs(wifi_loss - gsm_loss) < 0.05


# ── Power analysis tests ───────────────────────────────────────────────────────

class TestPowerAnalysis:
    def test_active_under_limit(self):
        df = generate_power_log(n=300)
        summary = run_power_analysis(df)
        assert summary["Under 350 mW limit"] is True

    def test_sleep_under_limit(self):
        df = generate_power_log(n=300)
        summary = run_power_analysis(df)
        assert summary["Under 50 mW sleep"] is True

    def test_daily_wh_reasonable(self):
        df = generate_power_log(n=300)
        summary = run_power_analysis(df)
        # Should be within ±2 Wh of target 6.8 Wh
        assert abs(summary["Estimated Daily Wh"] - 6.8) < 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
