"""
generate_data.py
----------------
Generates realistic synthetic sensor telemetry based on the experimental
parameters reported in the research paper (Table II, Table III, Section V).

Outputs:
    data/sensor_telemetry.csv   – 1 000 timestamped sensor readings
    data/communication_logs.csv – Wi-Fi / GSM transmission records
    data/power_log.csv          – Active / sleep power cycle records
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

# ── paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent
DATA_DIR.mkdir(exist_ok=True)


def generate_sensor_telemetry(n: int = 1000) -> pd.DataFrame:
    """
    Simulate readings from HC-SR04 (ultrasonic), MQ-135 (gas), HX711 (load).
    Ground-truth values are sampled first; observed values add realistic noise
    matching the variance figures in Table II.
    """
    timestamps = pd.date_range("2024-01-01", periods=n, freq="30s")

    # Ground truth fill level 0–100 cm (bin depth = 100 cm)
    fill_gt = np.clip(
        np.cumsum(RNG.normal(0.3, 0.8, n)) % 100, 0, 100
    )
    # HC-SR04: ±1.8 cm variance, 97.8 % accuracy
    fill_obs = fill_gt + RNG.normal(0, 1.8, n)
    fill_obs = np.clip(fill_obs, 0, 100)

    # Gas concentration ground truth (ppm, 10-1000 range)
    gas_gt = np.abs(RNG.normal(350, 120, n))
    # MQ-135: ±4.8 % variance
    gas_obs = gas_gt * (1 + RNG.normal(0, 0.048, n))
    gas_obs = np.clip(gas_obs, 10, 1000)

    # Weight ground truth (0–10 kg)
    weight_gt = np.clip(
        np.cumsum(RNG.normal(0.005, 0.01, n)) % 10, 0, 10
    )
    # HX711: ±42 g variance
    weight_obs = weight_gt + RNG.normal(0, 0.042, n)
    weight_obs = np.clip(weight_obs, 0, 10)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "fill_gt_cm": fill_gt.round(2),
        "fill_obs_cm": fill_obs.round(2),
        "fill_pct": (fill_obs / 100 * 100).round(1),
        "gas_gt_ppm": gas_gt.round(1),
        "gas_obs_ppm": gas_obs.round(1),
        "weight_gt_kg": weight_gt.round(3),
        "weight_obs_kg": weight_obs.round(3),
        "bin_id": RNG.integers(1, 21, n),          # 20 bins in the network
        "node_id": RNG.integers(1, 1001, n),        # up to 1000 nodes
    })

    # Alert flags (thresholds from Section III-C)
    df["fill_alert"] = df["fill_pct"] >= 75
    df["gas_alert"] = df["gas_obs_ppm"] >= 800

    path = DATA_DIR / "sensor_telemetry.csv"
    df.to_csv(path, index=False)
    print(f"[generate_data] Saved {len(df)} sensor records → {path}")
    return df


def generate_communication_logs(n: int = 1000) -> pd.DataFrame:
    """
    Simulate Wi-Fi (ESP8266) and GSM (SIM900A) transmission events.
    Latency distributions match Table III means; packet loss rates match too.
    """
    timestamps = pd.date_range("2024-01-01", periods=n, freq="30s")

    # Wi-Fi: avg 2.4 s latency, 3.2 % loss
    wifi_latency = RNG.normal(2.4, 0.4, n)
    wifi_loss = RNG.random(n) < 0.032

    # GSM: avg 3.8 s latency, 7.7 % loss
    gsm_latency = RNG.normal(3.8, 0.7, n)
    gsm_loss = RNG.random(n) < 0.077

    # Assign channel: prefer Wi-Fi, fall back to GSM
    channel = RNG.choice(["WiFi", "GSM"], n, p=[0.75, 0.25])

    latency = np.where(channel == "WiFi", wifi_latency, gsm_latency)
    packet_loss = np.where(channel == "WiFi", wifi_loss, gsm_loss)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "channel": channel,
        "latency_s": np.abs(latency).round(3),
        "packet_lost": packet_loss.astype(bool),
        "payload_bytes": RNG.integers(128, 512, n),
    })

    path = DATA_DIR / "communication_logs.csv"
    df.to_csv(path, index=False)
    print(f"[generate_data] Saved {len(df)} communication records → {path}")
    return df


def generate_power_log(n: int = 500) -> pd.DataFrame:
    """
    Simulate power consumption cycles (active vs sleep).
    Active target: 310 mW  |  Sleep target: 45 mW  (Section V-D)
    """
    states = RNG.choice(["active", "sleep"], n, p=[0.6, 0.4])
    power_mw = np.where(
        states == "active",
        RNG.normal(310, 15, n),   # active: ~310 mW
        RNG.normal(45, 5, n),     # sleep:  ~45 mW
    )
    power_mw = np.abs(power_mw)

    timestamps = pd.date_range("2024-01-01", periods=n, freq="60s")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "state": states,
        "power_mw": power_mw.round(2),
    })

    path = DATA_DIR / "power_log.csv"
    df.to_csv(path, index=False)
    print(f"[generate_data] Saved {len(df)} power records → {path}")
    return df


if __name__ == "__main__":
    generate_sensor_telemetry()
    generate_communication_logs()
    generate_power_log()
    print("[generate_data] All datasets generated.")
