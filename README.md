# 🗑️ IoT-Based Smart Waste Management System — Data Analysis

> **Research Paper:** *IoT-Based Smart Waste Management System for Sustainable Urban Infrastructure*  
> **Author:** Kartik, Chitkara University, Rajpura, India  
> **Supervisor:** Prof. Shikha Tuteja

---

## 📌 Project Overview

This repository contains the complete **data analysis pipeline** for the IoT-based Smart Waste Management System described in the research paper. It simulates realistic sensor telemetry, runs statistical analysis, visualizes key metrics, and benchmarks results against prior published systems — all in Python.

---

## 📁 Project Structure

```
smart_waste_management/
├── data/
│   └── generate_data.py          # Synthetic sensor data generator
├── src/
│   ├── sensor_analysis.py        # Sensor accuracy & reliability analysis
│   ├── communication_analysis.py # Wi-Fi vs GSM latency & packet analysis
│   ├── power_analysis.py         # Power consumption modelling
│   ├── route_optimization.py     # Dijkstra + Genetic Algorithm route solver
│   ├── cloud_analysis.py         # Cloud stress-test & SNN/CNN comparison
│   └── comparative_analysis.py   # Benchmark against prior works
├── outputs/                      # Auto-generated charts & CSV exports
├── tests/
│   └── test_pipeline.py          # Basic unit tests
├── main.py                       # Run all analyses end-to-end
├── requirements.txt
└── README.md
```

---

## 🔧 Libraries Used

| Library | Purpose |
|---|---|
| **pandas** | Data wrangling & tabular analysis |
| **numpy** | Numerical computation |
| **matplotlib** | Static charts & figures |
| **seaborn** | Statistical visualisations |
| **scipy** | Statistical tests & signal processing |
| **networkx** | Graph modelling for route optimisation |
| **scikit-learn** | ML metrics, regression, preprocessing |
| **plotly** | Interactive dashboards |

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/smart-waste-management-analysis.git
cd smart-waste-management-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full analysis pipeline
python main.py
```

All output charts are saved to `outputs/`.

---

## 📊 Key Results Reproduced

| Metric | Value |
|---|---|
| Composite System Efficiency | **96.4%** |
| HC-SR04 Fill Detection Accuracy | **97.8%** |
| Wi-Fi Average Latency | **2.4 s** |
| Active Power Consumption | **310 mW** |
| Cloud Data Integrity | **99.3%** |
| SNN Energy Reduction vs CNN | **67.3%** |

---

## 📜 Citation

```
Kartik and S. Tuteja, "IoT-Based Smart Waste Management System for Sustainable
Urban Infrastructure," Chitkara University, Rajpura, India, 2024.
```
