"""
SmartEco - AI Smart Campus Sustainability Dashboard
Flask Web Application
"""
import os
import sys
import json
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, jsonify, request, send_from_directory

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BACKUPS_DIR = os.path.join(BASE_DIR, "backups")
DATA_DIR = os.path.join(BASE_DIR, "data")
ML_ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml", "artifacts")

# Load models and backups into memory
MODELS = {}
BACKUPS = {}
FEATURE_IMPORTANCES = {}

def load_resources():
    for resource in ['electricity', 'water', 'waste']:
        model_path = os.path.join(MODELS_DIR, f"forecast_{resource}.pkl")
        backup_path = os.path.join(BACKUPS_DIR, f"forecast_backup_{resource}.json")
        
        if os.path.exists(model_path):
            try:
                MODELS[resource] = joblib.load(model_path)
                print(f"[SmartEco] Loaded {resource} model successfully.")
            except Exception as e:
                print(f"[SmartEco] Error loading {resource} model: {e}")
                MODELS[resource] = None
        else:
            MODELS[resource] = None
            
        if os.path.exists(backup_path):
            try:
                with open(backup_path, 'r', encoding='utf-8') as f:
                    BACKUPS[resource] = json.load(f)
            except Exception as e:
                print(f"[SmartEco] Error loading backup for {resource}: {e}")
                BACKUPS[resource] = None

    # Load feature importances if available
    fi_path = os.path.join(ML_ARTIFACTS_DIR, "feature_importances.json")
    if os.path.exists(fi_path):
        try:
            with open(fi_path, 'r', encoding='utf-8') as f:
                FEATURE_IMPORTANCES.update(json.load(f))
        except Exception:
            pass

load_resources()

def predict_single_resource(resource: str, hour: int, day_of_week: int, occupancy: float):
    """Generate 24h predictions for a given resource."""
    model_data = MODELS.get(resource)
    
    if not model_data:
        # Return Tier-B fallback
        return {
            "success": False,
            "resource": resource,
            "forecast": BACKUPS.get(resource, {}).get("forecast", []),
            "confidence": 0.50,
            "model_used": "backup_fallback"
        }
    
    try:
        model = model_data['model']
        scaler = model_data['scaler']
        features = model_data['feature_names']
        
        predictions = []
        for h_ahead in range(24):
            future_hour = (hour + h_ahead) % 24
            future_day = (day_of_week + (hour + h_ahead) // 24) % 7
            
            # Feature dictionary matching trained model
            feat_dict = {
                'hour': future_hour,
                'day_of_week': future_day,
                'occupancy': occupancy * (0.95 ** (h_ahead / 6.0)),  # gentle decay
                'hour_sin': np.sin(2 * np.pi * future_hour / 24),
                'hour_cos': np.cos(2 * np.pi * future_hour / 24),
                'day_sin': np.sin(2 * np.pi * future_day / 7),
                'day_cos': np.cos(2 * np.pi * future_day / 7)
            }
            
            X = np.array([[feat_dict[f] for f in features]])
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)[0]
            
            predictions.append({
                "h": h_ahead,
                "hour_label": f"{future_hour:02d}:00",
                "y": max(0.0, round(float(pred), 2))
            })
            
        return {
            "success": True,
            "resource": resource,
            "forecast": predictions,
            "confidence": round(float(model_data.get('test_score', 0.9)), 3),
            "train_score": round(float(model_data.get('train_score', 0.95)), 3),
            "model_used": "RandomForestRegressor (v2.1)"
        }
    except Exception as e:
        return {
            "success": False,
            "resource": resource,
            "error": str(e),
            "forecast": BACKUPS.get(resource, {}).get("forecast", []),
            "confidence": 0.50,
            "model_used": "backup_fallback"
        }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/forecast', methods=['GET', 'POST'])
def api_forecast():
    if request.method == 'POST':
        data = request.get_json(silent=True) or request.form.to_dict() or {}
        hour = int(data.get('hour', datetime.now().hour))
        day = int(data.get('day_of_week', datetime.now().weekday()))
        occ = float(data.get('occupancy', 0.75))
        resource = data.get('resource', 'electricity')
    else:
        hour = int(request.args.get('hour', datetime.now().hour))
        day = int(request.args.get('day_of_week', datetime.now().weekday()))
        occ = float(request.args.get('occupancy', 0.75))
        resource = request.args.get('resource', 'electricity')
    
    result = predict_single_resource(resource, hour, day, occ)
    return jsonify(result)

@app.route('/api/all_forecasts', methods=['GET', 'POST'])
def api_all_forecasts():
    if request.method == 'POST':
        data = request.get_json(silent=True) or request.form.to_dict() or {}
        hour = int(data.get('hour', 14))
        day = int(data.get('day_of_week', 2))
        occ = float(data.get('occupancy', 0.75))
    else:
        hour = int(request.args.get('hour', 14))
        day = int(request.args.get('day_of_week', 2))
        occ = float(request.args.get('occupancy', 0.75))
    
    elec = predict_single_resource('electricity', hour, day, occ)
    water = predict_single_resource('water', hour, day, occ)
    waste = predict_single_resource('waste', hour, day, occ)
    
    # Calculate Eco Index (0-100)
    current_elec = elec['forecast'][0]['y'] if elec.get('forecast') else 50
    current_water = water['forecast'][0]['y'] if water.get('forecast') else 20
    current_waste = waste['forecast'][0]['y'] if waste.get('forecast') else 30
    
    # Anomaly checks
    anomalies = []
    if hour in [0, 1, 2, 3, 4, 23] and current_elec > 120:
        anomalies.append({
            "type": "energy_night_spike",
            "severity": "high",
            "title": "Abnormal Night Energy Spike",
            "description": f"Night electricity consumption ({current_elec} kWh) is unusually elevated. Check HVAC / Lab equipment.",
            "recommendation": "Initiate smart setback on AHU-04 and verify vacant floor lighting."
        })
    if current_water > 45:
        anomalies.append({
            "type": "water_leak_detected",
            "severity": "critical",
            "title": "High Water Flow Rate Alert",
            "description": f"Water flow is at {current_water} LPM, which exceeds standard expected variance.",
            "recommendation": "Dispatch maintenance to inspect Main Block Restrooms & Cooling Tower valves."
        })
    if current_waste > 75:
        anomalies.append({
            "type": "waste_overflow_risk",
            "severity": "warning",
            "title": "Bin Capacity Near Critical (>75%)",
            "description": f"Waste fill level reached {current_waste}%. Approaching overflow limit.",
            "recommendation": "Notify custodial team for prompt off-schedule compactor collection."
        })
    
    # Overall Sustainability Score (higher is better)
    eco_score = max(10, min(100, int(100 - (current_elec * 0.25 + current_water * 0.4 + current_waste * 0.3))))
    
    return jsonify({
        "timestamp": datetime.now().isoformat(),
        "input_state": {
            "hour": hour,
            "day_of_week": day,
            "occupancy": occ
        },
        "eco_score": eco_score,
        "current_readings": {
            "electricity": {"value": current_elec, "unit": "kWh", "status": "Normal" if current_elec < 120 else "High"},
            "water": {"value": current_water, "unit": "LPM", "status": "Normal" if current_water < 35 else "Elevated"},
            "waste": {"value": current_waste, "unit": "%", "status": "Normal" if current_waste < 70 else "High"}
        },
        "forecasts": {
            "electricity": elec,
            "water": water,
            "waste": waste
        },
        "anomalies": anomalies,
        "feature_importances": FEATURE_IMPORTANCES or {
            "energy": [{"factor": "occupancy", "impact_pct": 58.2}, {"factor": "hour", "impact_pct": 32.1}, {"factor": "day_of_week", "impact_pct": 9.7}],
            "water": [{"factor": "hour", "impact_pct": 51.4}, {"factor": "occupancy", "impact_pct": 39.8}, {"factor": "day_of_week", "impact_pct": 8.8}],
            "waste": [{"factor": "hour", "impact_pct": 64.0}, {"factor": "occupancy", "impact_pct": 24.5}, {"factor": "day_of_week", "impact_pct": 11.5}]
        }
    })

@app.route('/api/historical')
def api_historical():
    """Return sample historical records from sustainability_data.csv"""
    csv_path = os.path.join(DATA_DIR, "sustainability_data.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(BASE_DIR, "ml", "data", "campus_data.csv")
        
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # return last 48 records
        records = df.tail(48).to_dict(orient='records')
        return jsonify({
            "total_rows": len(df),
            "recent_records": records
        })
    return jsonify({"total_rows": 0, "recent_records": []})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"==================================================")
    print(f"SmartEco Dashboard running at http://127.0.0.1:{port}")
    print(f"==================================================")
    app.run(host='0.0.0.0', port=port, debug=False)
