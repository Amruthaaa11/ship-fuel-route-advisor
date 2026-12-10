"""
verify_model.py

Runs live sanity checks on the trained fuel-prediction model
(best_fuel_model.pkl + model_features.pkl) and prints a short report.

Intended to replace the hardcoded Tab 3 in desktop_app.py: instead of
showing fixed numbers, Tab 3 should call the checks in this file and
display their live results.

Checks performed:
  1. Model + feature list load correctly.
  2. Speed monotonicity: does predicted fuel rise as speed increases,
     holding everything else fixed? (Known issue per project notes —
     this currently may FAIL outside the 9-14.5 kn range.)
  3. Trim sensitivity: how much does predicted fuel change when trim
     is varied, holding everything else fixed? (Real data shows ~0
     effect once voyage is controlled, so a model showing a large
     trim effect is suspect.)
  4. Accuracy on real data, if a real-data CSV is available (R^2,
     MAE) — reported honestly, not hidden.

Usage:
    python verify_model.py
    python verify_model.py --model best_fuel_model.pkl --features model_features.pkl --data real_data.csv

If --data is omitted or the file isn't found, the accuracy check is
skipped with a clear note rather than silently faked.
"""

import argparse
import sys
import joblib
import numpy as np
import pandas as pd


SPEED_MIN_SAFE = 9.0
SPEED_MAX_SAFE = 14.5


def load_model(model_path, features_path):
    try:
        model = joblib.load(model_path)
    except Exception as e:
        print(f"[FAIL] Could not load model from '{model_path}': {e}")
        sys.exit(1)

    try:
        features = joblib.load(features_path)
    except Exception as e:
        print(f"[FAIL] Could not load feature list from '{features_path}': {e}")
        sys.exit(1)

    print(f"[OK] Loaded model from '{model_path}'")
    print(f"[OK] Loaded {len(features)} features from '{features_path}'")
    return model, features


def make_baseline_row(features):
    """
    Build one plausible input row using the midpoints of the real-data
    ranges described in the project notes. Any feature not recognized
    gets a 0, so this still runs even if the feature list changes.
    """
    defaults = {
        "speed": 11.0,          # mid of 9-14.5 kn safe range
        "trim": 0.0,
        "draft": 12.4,          # mid of 10.7-14.2 m
        "cargo": 36000.0,       # mid of 0-72,700 MT
        "wind_speed": 10.0,
        "wind_direction": 0.0,
    }
    row = {}
    for f in features:
        key = f.lower()
        matched = False
        for d_key, d_val in defaults.items():
            if d_key in key:
                row[f] = d_val
                matched = True
                break
        if not matched:
            row[f] = 0.0
    return row


def find_feature(features, name_fragment):
    for f in features:
        if name_fragment in f.lower():
            return f
    return None


def check_speed_monotonicity(model, features):
    print("\n--- Check: speed monotonicity ---")
    speed_feat = find_feature(features, "speed")
    if speed_feat is None or speed_feat.lower() == "speed_cubed":
        speed_feat = find_feature(features, "speed") or "speed"

    base_row = make_baseline_row(features)
    speeds = np.linspace(5.0, 20.0, 16)
    preds = []

    for s in speeds:
        row = dict(base_row)
        if speed_feat in row:
            row[speed_feat] = s
        if "speed_cubed" in features:
            row["speed_cubed"] = s ** 3
        X = pd.DataFrame([row])[features]
        pred = model.predict(X)[0]
        preds.append(pred)

    preds = np.array(preds)
    diffs = np.diff(preds)
    n_violations = int(np.sum(diffs < 0))

    safe_mask = (speeds[:-1] >= SPEED_MIN_SAFE) & (speeds[1:] <= SPEED_MAX_SAFE)
    safe_diffs = diffs[safe_mask]
    n_violations_safe = int(np.sum(safe_diffs < 0)) if len(safe_diffs) else 0

    print(f"Speed range tested: {speeds[0]:.1f}-{speeds[-1]:.1f} kn")
    print(f"Non-monotonic steps (full range): {n_violations} / {len(diffs)}")
    print(f"Non-monotonic steps ({SPEED_MIN_SAFE}-{SPEED_MAX_SAFE} kn only): "
          f"{n_violations_safe} / {max(len(safe_diffs), 1)}")

    if n_violations_safe == 0:
        print(f"[PASS] Fuel rises monotonically with speed inside "
              f"{SPEED_MIN_SAFE}-{SPEED_MAX_SAFE} kn.")
    else:
        print(f"[FAIL] Fuel does NOT rise monotonically even inside the "
              f"restricted {SPEED_MIN_SAFE}-{SPEED_MAX_SAFE} kn range. "
              f"Model needs retraining with a monotonic/physics constraint.")

    if n_violations > n_violations_safe:
        print(f"[WARN] Outside the restricted range, monotonicity breaks down "
              f"further — do not expose speeds beyond {SPEED_MIN_SAFE}-"
              f"{SPEED_MAX_SAFE} kn in the UI until retrained.")

    return n_violations_safe == 0


def check_trim_sensitivity(model, features):
    print("\n--- Check: trim sensitivity ---")
    trim_feat = find_feature(features, "trim")
    if trim_feat is None:
        print("[SKIP] No trim feature found in model_features.pkl.")
        return None

    base_row = make_baseline_row(features)
    trims = np.linspace(-2.0, 2.0, 9)
    preds = []
    for t in trims:
        row = dict(base_row)
        row[trim_feat] = t
        X = pd.DataFrame([row])[features]
        preds.append(model.predict(X)[0])

    preds = np.array(preds)
    spread = preds.max() - preds.min()
    print(f"Predicted fuel range across trim {trims[0]:.1f} to {trims[-1]:.1f}: "
          f"{spread:.3f} MT/day")

    # Real data shows ~0 slope once voyage is controlled.
    if spread > 1.0:
        print(f"[WARN] Model shows a {spread:.2f} MT/day swing from trim alone. "
              f"Real data shows ~0 effect once voyage is controlled (confounded "
              f"with draft) — any trim-based 'savings' shown in the app for this "
              f"model are likely an artifact of simulated training data, not a "
              f"real physical effect.")
    else:
        print("[OK] Trim sensitivity is small, consistent with real-data findings.")

    return spread


def check_accuracy_on_real_data(model, features, data_path):
    print("\n--- Check: accuracy on real data ---")
    if not data_path:
        print("[SKIP] No --data path given; skipping real-data accuracy check.")
        return None

    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"[SKIP] Could not read '{data_path}': {e}")
        return None

    missing = [f for f in features if f not in df.columns]
    target_col = None
    for candidate in ("fuel", "fuel_mt_day", "fuel_consumption"):
        if candidate in df.columns:
            target_col = candidate
            break

    if missing or target_col is None:
        print(f"[SKIP] Data file is missing required columns "
              f"(missing features: {missing}, target found: {target_col}).")
        return None

    from sklearn.metrics import r2_score, mean_absolute_error

    X = df[features]
    y = df[target_col]
    preds = model.predict(X)

    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)

    print(f"Rows evaluated: {len(df)}")
    print(f"R^2 on this data: {r2:.3f}")
    print(f"MAE: {mae:.3f} MT/day")
    print("[NOTE] Per project notes, honest R^2 on UNSEEN voyages is 0.06-0.11. "
          "If this number is much higher, confirm these rows were not used in "
          "training (in-sample numbers will look better than reality).")

    return {"r2": r2, "mae": mae, "n": len(df)}


def main():
    parser = argparse.ArgumentParser(description="Run live checks on the fuel model.")
    parser.add_argument("--model", default="best_fuel_model.pkl")
    parser.add_argument("--features", default="model_features.pkl")
    parser.add_argument("--data", default=None,
                         help="Optional path to a real-data CSV with the model's "
                              "feature columns plus a fuel/target column.")
    args = parser.parse_args()

    print("=" * 60)
    print("FUEL MODEL — LIVE VERIFICATION REPORT")
    print("=" * 60)

    model, features = load_model(args.model, args.features)

    monotonic_ok = check_speed_monotonicity(model, features)
    trim_spread = check_trim_sensitivity(model, features)
    accuracy = check_accuracy_on_real_data(model, features, args.data)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Speed monotonic in safe range ({SPEED_MIN_SAFE}-{SPEED_MAX_SAFE} kn): "
          f"{'PASS' if monotonic_ok else 'FAIL'}")
    if trim_spread is not None:
        print(f"Trim-driven fuel swing: {trim_spread:.3f} MT/day "
              f"({'suspiciously large' if trim_spread > 1.0 else 'small, as expected'})")
    if accuracy is not None:
        print(f"Real-data R^2: {accuracy['r2']:.3f} over {accuracy['n']} rows")
    else:
        print("Real-data R^2: not evaluated (no --data supplied or data unusable)")

    if not monotonic_ok:
        print("\nACTION NEEDED: retrain with a monotonic/physics-based speed "
              "term, or keep the hard speed-input cap in the UI, before "
              "showing speed-savings numbers to users.")


if __name__ == "__main__":
    main()
