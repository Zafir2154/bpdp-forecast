"""Flask app: BPDB evening-peak demand & load-shedding risk forecaster.

The model bundle and feature_columns.json are loaded ONCE at import time.
Run:  python app.py        (or: flask --app app run)
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src import features as F
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "artifacts" / "load_forecast_model.joblib"))
FEATURES_PATH = Path(os.getenv("FEATURES_PATH", BASE_DIR / "artifacts" / "feature_columns.json"))

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    raise SystemExit("Model artifacts not found. Run `python -m src.train` first.")

BUNDLE = joblib.load(MODEL_PATH)                                   # loaded once
FEATS = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))      # loaded once
FEATURE_COLUMNS: list[str] = FEATS["feature_columns"]
if FEATURE_COLUMNS != BUNDLE["feature_columns"]:
    raise SystemExit("feature_columns.json does not match the model bundle - re-run training.")
import sklearn  # noqa: E402
if BUNDLE.get("versions", {}).get("sklearn") != sklearn.__version__:
    print(f"WARNING: model trained with scikit-learn {BUNDLE.get('versions', {}).get('sklearn')} "
          f"but {sklearn.__version__} is installed. Re-run `python -m src.train` if predictions look wrong.")
DEFAULTS = FEATS["serving_defaults"]
DATA_START = date.fromisoformat(FEATS["data_start"])
DATA_END = date.fromisoformat(FEATS["data_end"])
MAX_DATE = date(2035, 12, 31)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

# name -> (kind, min, max, required, label)
FIELDS = {
    "date": ("date", None, None, True, "Date"),
    "holiday_cat": ("choice", None, None, True, "Holiday category"),
    "temp_max_c": ("float", 15, 48, True, "Dhaka max temperature (°C)"),
    "min_gen_forecast_mw": ("float", 2000, 20000, False, "Minimum generation forecast to 8:00 (MW)"),
    "gas_limit_mw": ("float", 0, 12000, True, "Gas/LF limitation (MW)"),
    "coal_limit_mw": ("float", 0, 8000, True, "Coal supply limitation (MW)"),
    "hydro_limit_mw": ("float", 0, 1000, True, "Low Kaptai water level (MW)"),
    "shutdown_mw": ("float", 0, 15000, True, "Plants under shutdown/maintenance (MW)"),
    "demand_lag_1d": ("float", 3000, 25000, True, "Peak demand 1 day ago (MW)"),
    "demand_lag_7d": ("float", 3000, 25000, True, "Peak demand 7 days ago (MW)"),
    "demand_lag_14d": ("float", 3000, 25000, True, "Peak demand 14 days ago (MW)"),
    "demand_roll_mean_7": ("float", 3000, 25000, False, "7-day mean demand (MW)"),
    "demand_roll_std_7": ("float", 0, 6000, False, "7-day demand std (MW)"),
    "cap_ref_mw": ("float", 3000, 25000, False, "30-day peak generation (MW)"),
    "shed_lag_1d": ("float", 0, 8000, False, "Load shedding 1 day ago (MW)"),
    "shed_lag_7d": ("float", 0, 8000, False, "Load shedding 7 days ago (MW)"),
    "shed_roll_mean_7": ("float", 0, 8000, False, "7-day mean load shedding (MW)"),
}


def validate(raw: dict) -> tuple[dict, dict]:
    clean, errors = {}, {}
    for name, (kind, lo, hi, required, label) in FIELDS.items():
        v = raw.get(name)
        if v is None or (isinstance(v, str) and not v.strip()):
            if required:
                errors[name] = f"{label} is required."
            else:
                clean[name] = None
            continue
        try:
            if kind == "date":
                d = datetime.strptime(str(v).strip(), "%Y-%m-%d").date()
                if not DATA_START <= d <= MAX_DATE:
                    raise ValueError(f"Date must be between {DATA_START} and {MAX_DATE}.")
                clean[name] = d
            elif kind == "choice":
                c = int(str(v).strip())
                if c not in F.HOLIDAY_LABELS:
                    raise ValueError("Choose one of 0, 1, 2 or 3.")
                clean[name] = c
            else:
                x = float(str(v).strip())
                if x != x or x in (float("inf"), float("-inf")):
                    raise ValueError("Must be a finite number.")
                if not lo <= x <= hi:
                    raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
                clean[name] = x
        except ValueError as exc:
            msg = str(exc)
            errors[name] = msg if "must be" in msg.lower() or "choose" in msg.lower() else f"{label}: invalid value."
    return clean, errors


def cross_checks(c: dict) -> list[str]:
    warns = []
    if abs(c["demand_lag_1d"] / c["demand_lag_7d"] - 1) > 0.25:
        warns.append("Demand 1 day ago differs from 7 days ago by more than 25% - check the lag inputs.")
    if c["date"] > DATA_END + timedelta(days=60):
        warns.append("Date is far beyond the training data; lag inputs matter more the further out you forecast.")
    return warns


def scenario_flags(c: dict, total_constraint: float) -> dict:
    t = c["temp_max_c"]
    summer = c["date"].month in F.SUMMER_MONTHS
    level = "heatwave" if (summer and t >= 36) else "hot" if (summer and t > F.HEATWAVE_C) else "normal"
    return {"heat": level, "constraint_stress": total_constraint >= DEFAULTS["constraint_p75"],
            "total_constraint_mw": round(total_constraint), "constraint_p75_mw": round(DEFAULTS["constraint_p75"])}


@app.get("/")
def index():
    meta = {"data_end": FEATS["data_end"], "default_date": (DATA_END + timedelta(days=1)).isoformat(),
            "tiers": F.TIERS, "demand_model": FEATS["demand_model"], "shedding_model": FEATS["shedding_model"],
            "trained_through": FEATS["trained_through"], "constraint_p75": round(DEFAULTS["constraint_p75"]),
            "test_metrics": BUNDLE.get("test_metrics", {})}
    return render_template("index.html", meta=meta, holiday_options=F.HOLIDAY_LABELS)


@app.post("/predict")
def predict():
    raw = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    if not isinstance(raw, dict):
        return jsonify({"ok": False, "errors": {"_": "Send a JSON object or form fields."}}), 400
    clean, errors = validate(raw)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 422

    X, approximated = F.build_serving_row(clean, FEATURE_COLUMNS, DEFAULTS)
    base = clean[BUNDLE["demand_base_col"]]                       # model predicts y - lag_7d
    demand = float(BUNDLE["demand_model"].predict(X)[0]) + base
    shed = max(0.0, float(BUNDLE["shedding_model"].predict(X)[0]))
    tier = F.shed_tier(shed)
    idx = F.TIER_NAMES.index(tier)
    total_constraint = float(X["total_constraint_mw"].iloc[0])

    return jsonify({
        "ok": True,
        "date": clean["date"].isoformat(), "weekday": clean["date"].strftime("%A"),
        "predicted_demand_mw": round(demand),
        "predicted_load_shedding_mw": round(shed),
        "risk": {"tier": tier, "index": idx, **{k: F.TIERS[idx][k] for k in ("low", "high", "meaning")}},
        "scenario": scenario_flags(clean, total_constraint),
        "approximated_inputs": approximated,
        "warnings": cross_checks(clean),
        "model": {"demand": FEATS["demand_model"], "shedding": FEATS["shedding_model"],
                  "trained_through": FEATS["trained_through"]},
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "trained_through": FEATS["trained_through"], "n_features": len(FEATURE_COLUMNS)})


@app.errorhandler(404)
def not_found(_):
    return jsonify({"ok": False, "errors": {"_": "Not found."}}), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "errors": {"_": "Request too large."}}), 413


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1")
