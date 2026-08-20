# 🌱 SmartEco: AI-Powered Smart Campus Sustainability Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-lightgrey.svg)](https://palletsprojects.com/p/flask/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SmartEco** is an end-to-end intelligent sustainability and resource management dashboard designed for modern smart campuses. Utilizing machine learning models trained on time-series campus operational patterns, SmartEco predicts resource demand 24 hours in advance, detects real-time anomalies (e.g., night energy spikes, water pipe leaks, waste compactor overflow risks), and provides facility managers with actionable AI insights.

---

## 📸 Overview & Dashboard Preview

SmartEco features a modern web dashboard built with Tailwind CSS and Chart.js:
- **⚡ Electricity Demand Forecasting (kWh)**: Dynamic 24-hour load forecasting driven by Random Forest regressors ($R^2 = 93.3\%$).
- **💧 Water Flow Rate Prediction (LPM)**: Proactive monitoring of morning/evening consumption peaks and leak detection ($R^2 = 54.4\%$).
- **🗑️ Waste Bin Accumulation (%)**: Predictive tracking of hourly accumulation and automated collection cycles ($R^2 = 83.6\%$).
- **🌿 Campus Eco-Efficiency Index**: A composite score (0–100) reflecting real-time sustainability efficiency.
- **🚨 Automated Incident & Anomaly Detection**: Instant warning notifications paired with AI-driven remediation guidance.
- **🧠 Explainable AI (XAI)**: Feature importance breakdowns detailing how occupancy, time of day, and day of week influence demand.
- **🎛️ Live Simulation Engine**: Interactive sliders allowing facility teams to simulate scenarios (e.g. exams, vacations, night events) or run an automated 24-hour loop.

---

## 🏗️ Architecture & Project Structure

```
SmartEco/
├── app.py                     # Flask web server & REST API endpoints
├── templates/
│   └── index.html             # Interactive Glassmorphism UI (Tailwind + Chart.js)
├── models/                    # Trained Production Random Forest Models (.pkl)
│   ├── forecast_electricity.pkl
│   ├── forecast_water.pkl
│   └── forecast_waste.pkl
├── backups/                   # Tier-B Backup Forecast Curves (JSON fallback)
│   ├── forecast_backup_electricity.json
│   ├── forecast_backup_water.json
│   ├── forecast_backup_waste.json
│   └── sample_outputs/
├── data/                      # Training & Sample Datasets (CSV)
│   ├── sample_data.csv
│   └── sustainability_data.csv
├── delivery/                  # Drop-in ML Engine Delivery Package for Backend Teams
│   └── ml_package/
│       ├── predict_api.py
│       ├── forecast_*.pkl
│       └── README_FOR_DEV.md
├── ml/                        # ML Research, Artifacts & Training Pipeline
│   ├── REN_STARTER_ALL_IN_ONE.py
│   ├── requirements.txt
│   ├── artifacts/             # Feature importances & JSON backups
│   └── data/
├── src/                       # Source Training & Data Preparation Modules
│   ├── create_training_data.py
│   ├── data_preparation.py
│   ├── train_forecast.py
│   ├── predict_api.py
│   └── run_all.py             # Master pipeline runner
└── model_specification.txt    # Frozen ML Interface Contract Specification
```

---

## 🔒 Frozen ML Interface Contract

SmartEco strictly adheres to a frozen schema for seamless integration:

### Input Features (3 Features)
1. `hour`: `int` ($0 \to 23$)
2. `day_of_week`: `int` ($0 = \text{Monday} \dots 6 = \text{Sunday}$)
3. `occupancy`: `float` ($0.0 \to 1.0$)

### Output Format
24-point hourly forecast vector:
```json
{
  "success": true,
  "resource": "electricity",
  "forecast": [
    { "h": 0, "hour_label": "14:00", "y": 77.22 },
    { "h": 1, "hour_label": "15:00", "y": 81.45 }
  ],
  "confidence": 0.933,
  "model_used": "RandomForestRegressor (v2.1)"
}
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/HariharanSP-13/SmartEco.git
cd SmartEco
```

### 2. Install Dependencies
```bash
pip install -r ml/requirements.txt
pip install flask
```
*(Or install core dependencies directly: `pip install pandas numpy scikit-learn joblib flask`)*

### 3. Run the ML Pipeline (Data Generation + Model Training)
```bash
python ml/REN_STARTER_ALL_IN_ONE.py
```
*Or run the full pipeline setup script:*
```bash
python src/run_all.py
```

### 4. Launch the Web Application
```bash
python app.py
```
Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser to view and interact with the live sustainability dashboard!

---

## 📡 REST API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Main Interactive Web Dashboard |
| `/api/all_forecasts` | `POST` / `GET` | Returns 24h predictions for Electricity, Water, Waste, KPI metrics & Anomaly status |
| `/api/forecast` | `POST` / `GET` | Single resource forecast query (`resource=electricity\|water\|waste`) |
| `/api/historical` | `GET` | Recent 48-hour sensor logs from the dataset |

---

## 🛡️ Reliability & Fail-Safe Architecture
* **Tier-A (Active ML)**: Trained Random Forest models deliver calibrated demand forecasts based on real campus occupancy and circadian cycles.
* **Tier-B (Automatic Fallback)**: If a model file is missing or corrupted, the system seamlessly serves predefined seasonal baseline JSON curves with zero downtime or frontend disruption.

---

## 👥 Contributors & Acknowledgements
- **Author / Developer**: [Hariharan SP](https://github.com/HariharanSP-13)
- Built for Campus Sustainability & Smart City Energy Efficiency.
