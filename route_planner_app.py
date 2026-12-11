"""
Weather-Based Route Planning & Fuel Advisory System  (single file, runs on its own)

Run in VS Code:   open this file and press the Run button   (or:  python route_planner_app.py)
Quick check:      python route_planner_app.py --selftest      (no window, no internet)

Needs only: Python 3 with Tkinter, numpy, matplotlib.
Optional:   joblib (+ pandas/scikit-learn, whatever your model needs) to use YOUR trained fuel model,
            searoute (only if you add ports that are not in the built-in route table).

The app shows ONE route: the one with the LEAST FUEL (and so the lowest fuel charge), whatever the zones are.
Red / green zones are reported for that route (distance inside each) but never reject a route.
Ship climate zones (red = avoid, green = favourable). Three ways to get them, in this order of preference:
  1. The button "Build climate zones from Open-Meteo": downloads about 3 years of real daily wave data (ERA5-Ocean) once,
     works out for every 2 degree sea cell and every month how often the sea is rough or calm, and saves
     climate_zones_openmeteo.json next to this file. After that it works offline.
  2. Your own ship_climate_zones.json (the "Select climate zone file" button loads any file of this format).
  3. Nothing loaded: zones are worked out from the forecast weather itself (red = rough, green = calm).
  File format (JSON; "months" is optional and makes a zone seasonal, "polygon" can be replaced by "bbox"):
    {"zones": [
       {"name": "Monsoon swell belt", "color": "red",   "months": [6, 7, 8, 9],
        "polygon": [[lat, lon], [lat, lon], [lat, lon], ...]},
       {"name": "Calm lane",          "color": "green", "bbox": [lat_min, lat_max, lon_min, lon_max]}
    ]}
  FOR TESTING ONLY: a zone may also carry "wave_m" and/or "wind_kn" (head seas). Inside that zone the planner then uses
  those conditions instead of the real weather, which lets you stage a storm and see the route change.

What is built in (no extra files, no extra packages):
  - sea routes for every pair of the ports in PORTS (a direct route plus up to two weather-avoidance routes, all
    compared behind the scenes; only the best one is shown)
  - a coarse land map for the chart
  - live weather from Open-Meteo (internet), or the last weather you captured (works offline)
Your fuel model: put best_fuel_model.pkl and model_features.pkl next to this file, or use the
"Select fuel model files" button in the window. Without them a PLACEHOLDER formula is used (red note in the window).
"""
import base64
import gzip
import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon as MplPolygon

# =====================================================================================
#  SETTINGS: everything you may want to change is in this block
# =====================================================================================
MODEL_FILE = "best_fuel_model.pkl"          # your trained model
FEATURES_FILE = "model_features.pkl"        # the list of column names the model was trained with
FEATURE_ALIASES = {"speed_cubed": "speed**3"}   # tell the app what a model column is, for example:
#                                             {"Speed_Squared": "speed**2", "Vessel Speed": "speed"}
#                                             the right-hand side may use: speed, draft, cargo, wind, trim
#                                             and + - * / ** ( )   e.g. "speed**3", "draft*cargo"
HEADWIND_IS_POSITIVE = True                 # True: +5 kn "effective wind" means a headwind in your model
TRIM_GRID = np.round(np.arange(0.0, 2.55, 0.1), 2)   # trims searched on every leg (0.0 to 2.5 m)
USE_OPTIMAL_TRIM = True                     # False: always use FIXED_TRIM
FIXED_TRIM = 1.0

SPEED_RANGE_KN = (7.0, 16.5)
DRAFT_RANGE_M = (10.7, 14.2)
FORECAST_WINDOW_DAYS = 7                    # departure must be within this many days from now
FORECAST_DAYS = 10                          # hourly forecast length to download (lower it if the API refuses)
CAUTION_WAVE_M = 3.5                        # a route reaching this wave height is flagged "Rough"
FUEL_PRICE_USD_PER_MT = 600.0              # default fuel price used for the fuel charge (editable in the window)

# Ship climate zones (red = avoid, green = favourable)
ZONE_FILE = "ship_climate_zones.json"       # your own zone data, next to this script
OPENMETEO_ZONE_FILE = "climate_zones_openmeteo.json"   # written by the "Build climate zones from Open-Meteo" button
CLIMATE_YEARS = 3                           # years of past daily waves used (the last full calendar years)
CLIMATE_GRID_DEG = 2.0                      # size of one zone cell in degrees
CLIMATE_BATCH = 10                          # sea cells requested per download
# Every sea cell is RED or GREEN for each month. A cell is RED in a month when ANY of these is true, otherwise GREEN:
CLIMATE_RED_SHARE = 0.20                    #   waves reached RED_WAVE_M on at least this share of days
CLIMATE_ROUGH_MEAN_M = 2.5                  #   its average daily-maximum wave is at least this ("rough" sea)
CLIMATE_RELATIVE_RED_PCT = 20               #   it is among the roughest this % of all sea cells that month ...
CLIMATE_RELATIVE_MIN_M = 1.5                #   ... and its average daily-maximum wave is at least this (so calm seas are never red)
RED_TOLERANCE_NM = 0.0                      # red-zone distance above this is reported as a note (it never rejects a route)
RED_WAVE_M, RED_WIND_KN = 3.5, 34.0         # no zone file: weather at or above this is RED  (rough waves / gale wind)
GREEN_WAVE_M, GREEN_WIND_KN = 2.0, 20.0     # no zone file: weather at or below BOTH of these is GREEN (calm)
SAMPLE_INTERVAL_H = 6.0                     # look at the weather every 6 hours of steaming
WAVE_SPEED_LOSS_COEFF = 0.005               # speed loss = coeff * Hs^2 * heading factor (4 m head seas ~ 8 %)
MAX_SPEED_LOSS = 0.30
GRID_DEG = 0.25                             # nearby points share one forecast
CACHE_TTL_S = 3600
HTTP_TIMEOUT_S = 20
DEFAULT_WAVE_M = 0.5                        # used where the marine API has no value (very near land)

# Offline weather: the button "Capture weather for offline use" saves a REAL forecast (all of the area below) to a file
# next to this script. "Use offline weather" then replays it with no internet, for any port pair.
SNAPSHOT_FILE = "last_weather_capture.json.gz"
SNAPSHOT_AREA = (-2.0, 30.0, 50.0, 112.0)   # lat min, lat max, lon min, lon max that is captured
SNAPSHOT_GRID_DEG = 2.0                     # spacing of the captured points (ocean points only)
SNAPSHOT_DAYS = 10                          # days of hourly forecast saved (a long voyage needs several days after the capture)
SNAPSHOT_MAX_GAP_NM = 240.0                 # replay refuses a point that is further than this from captured data

# Ports. The built-in route table covers these 10. A port you add here works too, but only with the
# `searoute` package installed, and it gets a single direct route (no avoidance alternatives).
PORTS = {
    "Chennai": {"country": "India", "lat": 13.09, "lon": 80.30},
    "Visakhapatnam": {"country": "India", "lat": 17.69, "lon": 83.30},
    "Tuticorin": {"country": "India", "lat": 8.76, "lon": 78.19},
    "Kochi": {"country": "India", "lat": 9.97, "lon": 76.27},
    "Mumbai (JNPT)": {"country": "India", "lat": 18.95, "lon": 72.95},
    "Mundra": {"country": "India", "lat": 22.74, "lon": 69.70},
    "Colombo": {"country": "Sri Lanka", "lat": 6.95, "lon": 79.85},
    "Singapore": {"country": "Singapore", "lat": 1.26, "lon": 103.82},
    "Port Klang": {"country": "Malaysia", "lat": 3.00, "lon": 101.39},
    "Jebel Ali": {"country": "UAE", "lat": 25.01, "lon": 55.06},
}

# Window colours (same navy style as the Trim and Joint apps)
NAVY, BG, ACCENT = "#0b3a6b", "#e8eef4", "#0b6bb5"
FONT = ("Segoe UI", 9)
DATE_FORMAT = "%Y-%m-%d %H:%M"
ROUTE_COLOR = "#0b3a6b"                    # the single optimal route
ZONE_COLORS = {"red": "#d62828", "green": "#2e9e5b"}
REJECTED_COLORS = ["#e07b00", "#7b3fa0"]   # dashed lines for the routes that were not chosen


# =====================================================================================
#  GEOMETRY
# =====================================================================================
EARTH_RADIUS_NM = 3440.065


def fmt_sailing(hours):
    """171.4 -> '171.4 h (7 d 3 h)'  (hours at sea, weather included, and the same in days + hours)"""
    whole = int(round(hours))
    return f"{hours:.1f} h ({whole // 24} d {whole % 24} h)"


def haversine_nm(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Compass bearing from point 1 to point 2 (0 = north, 90 = east)."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def cumulative_nm(points):
    """Distance from the start to every point (array, first value 0)."""
    out = [0.0]
    for a, b in zip(points, points[1:]):
        out.append(out[-1] + haversine_nm(a[0], a[1], b[0], b[1]))
    return np.array(out)


def densify(points, step_nm=25.0):
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        n = max(1, math.ceil(haversine_nm(a[0], a[1], b[0], b[1]) / step_nm))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def great_circle_points(a, b, n=40):
    """Straight-line fallback (ignores land!)."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    d = 2 * math.asin(math.sqrt(math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2))
    if d == 0:
        return [a, b]
    pts = []
    for i in range(n + 1):
        f = i / n
        A, B = math.sin((1 - f) * d) / math.sin(d), math.sin(f * d) / math.sin(d)
        x = A * math.cos(la1) * math.cos(lo1) + B * math.cos(la2) * math.cos(lo2)
        y = A * math.cos(la1) * math.sin(lo1) + B * math.cos(la2) * math.sin(lo2)
        z = A * math.sin(la1) + B * math.sin(la2)
        pts.append((math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))))
    return pts


# =====================================================================================
#  ROUTE LIBRARY: built-in sea routes (see the data block at the bottom of this file)
# =====================================================================================
_ROUTES = None


def _routes_table():
    """Decode the built-in routes once. Each route is a list of (lat, lon) points about 25 nm apart."""
    global _ROUTES
    if _ROUTES is None:
        raw = json.loads(zlib.decompress(base64.b64decode(_ROUTE_BLOB)))
        _ROUTES = {}
        for key, routes in raw.items():
            _ROUTES[key] = {}
            for name, flat in routes.items():
                lat, lon = flat[0], flat[1]
                pts = [(lat / 100.0, lon / 100.0)]
                for i in range(2, len(flat), 2):  # the numbers after the first pair are steps from the previous point
                    lat += flat[i]
                    lon += flat[i + 1]
                    pts.append((lat / 100.0, lon / 100.0))
                _ROUTES[key][name] = pts
    return _ROUTES


def get_candidates(origin, dest):
    """Candidate routes for a port pair: list of {"name", "points", "notes"}; the first is always Direct."""
    a, b = sorted([origin, dest])
    entry = _routes_table().get(f"{a}|{b}")
    if entry:
        flip = origin != a  # the table stores each pair once; reverse it for the other direction
        out = [{"name": n, "points": p[::-1] if flip else list(p), "notes": []} for n, p in entry.items()]
        if len(out) < 3:
            out[0]["notes"].append(
                f"Only {len(out)} route option(s) exist for this port pair (other alternatives would cross land or be too similar)."
            )
        return out

    # A port pair that is not in the built-in table (for example a port you added to PORTS).
    o, d = PORTS[origin], PORTS[dest]
    try:
        import searoute as sr

        feature = sr.searoute([o["lon"], o["lat"]], [d["lon"], d["lat"]], units="naut", append_orig_dest=True)
        pts = densify([(lat, lon) for lon, lat in feature["geometry"]["coordinates"]])
        note = "This port pair is not in the built-in route table; a single route from the 'searoute' package is used."
    except Exception:
        pts = densify(great_circle_points((o["lat"], o["lon"]), (d["lat"], d["lon"])))
        note = "This port pair is not in the built-in route table and 'searoute' is not installed: a straight line is used and may cross land."
    return [{"name": "Direct", "points": pts, "notes": [note]}]


def sample_route(points, speed_kn, departure, interval_h=SAMPLE_INTERVAL_H):
    """Positions every `interval_h` hours of steaming at the planned speed (the last one is the destination)."""
    cum = cumulative_nm(points)
    total = float(cum[-1])
    dists = list(np.arange(0.0, total, speed_kn * interval_h)) + [total]
    lats, lons = [p[0] for p in points], [p[1] for p in points]
    samples = []
    for d in dists:
        idx = max(min(int(np.searchsorted(cum, d, side="right")) - 1, len(points) - 2), 0)
        samples.append(
            {
                "lat": float(np.interp(d, cum, lats)),
                "lon": float(np.interp(d, cum, lons)),
                "distance_nm": float(d),
                "time": departure + timedelta(hours=d / speed_kn),
                "heading": bearing_deg(*points[idx], *points[idx + 1]),
                "progress_pct": 100.0 * d / total if total else 100.0,
            }
        )
    return samples


# =====================================================================================
#  WEATHER: Open-Meteo (live) and a saved capture of it (offline)
#  Directions are meteorological: where the wind / waves come FROM, in degrees.
# =====================================================================================
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_CREDIT = {"name": "Open-Meteo", "url": "https://open-meteo.com/"}


class WeatherError(RuntimeError):
    """The weather service could not be reached or returned something unusable."""


class PlanningError(ValueError):
    """An input the planner refuses (shown to the user as a warning)."""


class WeatherPoint:
    def __init__(self, wave_m, wave_from, wind_kn, wind_from):
        self.wave_m, self.wave_from, self.wind_kn, self.wind_from = wave_m, wave_from, wind_kn, wind_from


def _grid(value):
    return round(round(value / GRID_DEG) * GRID_DEG, 4)


def _http_json(url, params):
    full = url + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote, safe=",")
    request = urllib.request.Request(full, headers={"User-Agent": "RoutePlanningApp/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            reason = json.loads(exc.read().decode("utf-8")).get("reason", "")
        except Exception:
            reason = ""
        raise WeatherError(f"The weather service refused the request (HTTP {exc.code}). {reason}".strip()) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise WeatherError(f"Cannot reach the weather service ({exc.__class__.__name__}).") from exc


class OpenMeteoProvider:
    """Real forecast wind and waves. Free for non-commercial use; show the credit link wherever it is displayed."""

    credit = OPEN_METEO_CREDIT

    def __init__(self):
        self._cache = {}
        self._missing = 0
        self._beyond = 0

    def prefetch(self, points):
        keys = {(_grid(la), _grid(lo)) for la, lo in points}
        need = [k for k in keys if not self._fresh(k)]
        for i in range(0, len(need), 20):  # a few batched requests instead of one per point
            self._download(need[i : i + 20])

    def at(self, lat, lon, when):
        key = (_grid(lat), _grid(lon))
        if not self._fresh(key):
            self._download([key])
        entry, t = self._cache[key], when.timestamp()
        wave, wave_dir, b1 = self._pick(entry["marine"], t, "wave_height", "wave_direction")
        wind, wind_dir, b2 = self._pick(entry["wind"], t, "wind_speed_10m", "wind_direction_10m")
        if math.isnan(wave):
            wave, self._missing = DEFAULT_WAVE_M, self._missing + 1
        wind = 0.0 if math.isnan(wind) else wind
        wind_dir = 0.0 if math.isnan(wind_dir) else wind_dir
        wave_dir = wind_dir if math.isnan(wave_dir) else wave_dir
        self._beyond += 1 if (b1 or b2) else 0
        return WeatherPoint(float(wave), float(wave_dir), float(wind), float(wind_dir))

    def pop_notes(self):
        notes = []
        if self._beyond:
            notes.append(f"{self._beyond} weather lookups were beyond the forecast range; the last available forecast was used.")
        if self._missing:
            notes.append(f"{self._missing} lookups had no wave data (near land); {DEFAULT_WAVE_M} m was assumed.")
        self._beyond = self._missing = 0
        return notes

    def _fresh(self, key):
        e = self._cache.get(key)
        return bool(e) and time.time() - e["fetched"] < CACHE_TTL_S

    def _download(self, keys):
        common = {
            "latitude": ",".join(str(k[0]) for k in keys),
            "longitude": ",".join(str(k[1]) for k in keys),
            "timezone": "UTC",
            "forecast_days": FORECAST_DAYS,
        }
        marine = _http_json(MARINE_URL, {**common, "hourly": "wave_height,wave_direction,wave_period"})
        wind = _http_json(FORECAST_URL, {**common, "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "kn"})
        marine = marine if isinstance(marine, list) else [marine]  # one location -> dict, many -> list
        wind = wind if isinstance(wind, list) else [wind]
        now = time.time()
        for key, m, w in zip(keys, marine, wind):
            self._cache[key] = {"fetched": now, "marine": self._parse(m), "wind": self._parse(w)}

    @staticmethod
    def _parse(block):
        hourly = block.get("hourly") or {}
        times = np.array([datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp() for t in hourly.get("time", [])])
        out = {"t": times}
        for name, values in hourly.items():
            if name != "time":
                out[name] = np.array(values, dtype=float)  # None becomes nan
        return out

    @staticmethod
    def _pick(block, t, value_name, dir_name):
        times = block["t"]
        if len(times) == 0:
            return math.nan, math.nan, True
        value = block.get(value_name, np.full(len(times), np.nan))
        direction = block.get(dir_name, np.full(len(times), np.nan))
        ok = ~np.isnan(value)
        v = float(np.interp(t, times[ok], value[ok])) if ok.any() else math.nan
        i = int(np.abs(times - t).argmin())  # directions: nearest hour (never average across 0/360)
        return v, float(direction[i]), bool(t > times[-1])


def snapshot_path():
    try:
        return Path(__file__).resolve().parent / SNAPSHOT_FILE
    except NameError:  # running inside a notebook cell
        return Path.cwd() / SNAPSHOT_FILE


def _clean(values, decimals):
    return [None if math.isnan(v) else round(float(v), decimals) for v in values]


def capture_snapshot(progress=None):
    """Download a real forecast for a grid of ocean points and save it. Needs internet. Returns the number of points saved."""
    lat0, lat1, lon0, lon1 = SNAPSHOT_AREA
    land = _land_grid()
    step = (_LAND_LAT1 - _LAND_LAT0) / _LAND_ROWS
    nodes = []
    for lat in np.arange(lat0, lat1 + 1e-9, SNAPSHOT_GRID_DEG):
        for lon in np.arange(lon0, lon1 + 1e-9, SNAPSHOT_GRID_DEG):
            row, col = int((lat - _LAND_LAT0) / step), int((lon - _LAND_LON0) / step)
            if not (0 <= row < land.shape[0] and 0 <= col < land.shape[1]) or not land[row, col]:
                nodes.append((round(float(lat), 2), round(float(lon), 2)))  # keep ocean points only

    saved, t0, hours = [], None, None
    for i in range(0, len(nodes), 20):
        chunk = nodes[i : i + 20]
        common = {"latitude": ",".join(str(n[0]) for n in chunk), "longitude": ",".join(str(n[1]) for n in chunk),
                  "timezone": "UTC", "forecast_days": SNAPSHOT_DAYS}
        marine = _http_json(MARINE_URL, {**common, "hourly": "wave_height,wave_direction"})
        wind = _http_json(FORECAST_URL, {**common, "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "kn"})
        marine = marine if isinstance(marine, list) else [marine]
        wind = wind if isinstance(wind, list) else [wind]
        for (lat, lon), m, w in zip(chunk, marine, wind):
            pm, pw = OpenMeteoProvider._parse(m), OpenMeteoProvider._parse(w)
            t = pm["t"]
            if len(t) == 0 or "wave_height" not in pm or "wind_speed_10m" not in pw:
                continue
            if t0 is None:
                t0, hours = float(t[0]), len(t)
            if len(t) != hours or float(t[0]) != t0:
                continue  # a point on a different time axis: skip it
            def on_axis(name):  # wind comes from another API: put it on the marine time axis
                v, ok = pw[name], ~np.isnan(pw[name])
                return np.interp(t, pw["t"][ok], v[ok]) if ok.any() else np.full(len(t), np.nan)
            saved.append({"lat": lat, "lon": lon, "wave": _clean(pm["wave_height"], 2),
                          "wave_dir": _clean(pm.get("wave_direction", np.full(len(t), np.nan)), 0),
                          "wind": _clean(on_axis("wind_speed_10m"), 1), "wind_dir": _clean(on_axis("wind_direction_10m"), 0)})
        if progress:
            progress(min(i + 20, len(nodes)), len(nodes))
    if not saved:
        raise WeatherError("The weather service returned no data for the capture.")

    path = snapshot_path()
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"version": 1, "captured_at": time.time(), "t0": t0, "nodes": saved}, f, separators=(",", ":"))
    os.replace(tmp, path)  # the old file is only replaced once the new one is complete
    return len(saved)


def snapshot_summary():
    """(capture time text, number of points) of the saved file, or None if there is none."""
    path = snapshot_path()
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        return datetime.fromtimestamp(data["captured_at"], timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), len(data["nodes"])
    except (OSError, ValueError, KeyError):
        return None


class SnapshotWeatherProvider:
    """Offline mode: replays the REAL forecast saved by capture_snapshot().

    The departure you type is replayed from the moment of the capture (a forecast cannot be replayed for another
    date), so the saved weather is used as if you sailed right when it was captured."""

    needs_forecast_window = False  # any departure date works in replay

    def __init__(self, path=None):
        path = path or snapshot_path()
        if not path.exists():
            raise WeatherError("No offline weather has been captured yet. Press 'Capture weather for offline use' once while you have internet.")
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
            nodes = data["nodes"]
            self.captured_at, self.t0 = float(data["captured_at"]), float(data["t0"])
            self.lat = np.array([n["lat"] for n in nodes], dtype=float)
            self.lon = np.array([n["lon"] for n in nodes], dtype=float)

            def table(key):
                return np.array([[np.nan if v is None else v for v in n[key]] for n in nodes], dtype=float)

            self.wave, self.wave_dir, self.wind, self.wind_dir = table("wave"), table("wave_dir"), table("wind"), table("wind_dir")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise WeatherError("The saved weather file is damaged. Capture the weather again while you have internet.") from exc
        self.hours = self.wave.shape[1]
        self.shift_s = 0.0
        self.stamp = datetime.fromtimestamp(self.captured_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        self.credit = {"name": f"Open-Meteo, captured {self.stamp}", "url": "https://open-meteo.com/"}
        self._beyond = self._missing = 0

    def start_voyage(self, departure):
        self.shift_s = self.captured_at - departure.timestamp()  # the departure moment = the capture moment

    def prefetch(self, points):
        pass

    def at(self, lat, lon, when):
        idx = (when.timestamp() + self.shift_s - self.t0) / 3600.0  # hours since the first saved hour
        if idx > self.hours - 1:
            self._beyond += 1
        idx = min(max(idx, 0.0), self.hours - 1.0)

        dist = np.hypot((self.lat - lat) * 60.0, (self.lon - lon) * 60.0 * math.cos(math.radians(lat)))  # nm, approximate
        order = np.argsort(dist)[:4]
        nearest = float(dist[order[0]])
        if nearest > SNAPSHOT_MAX_GAP_NM:
            raise WeatherError(f"The captured weather does not cover this area (the nearest saved point is {nearest:.0f} nm away). "
                               "Capture the weather again while you have internet.")
        use = [k for k in order if dist[k] <= max(150.0, 1.5 * nearest)]  # blend the nearby saved points
        hours = np.arange(self.hours)

        def blend(table):
            vals, wts = [], []
            for k in use:
                ok = ~np.isnan(table[k])
                if ok.any():
                    vals.append(float(np.interp(idx, hours[ok], table[k][ok])))
                    wts.append(1.0 / (float(dist[k]) + 20.0) ** 2)
            return float(np.average(vals, weights=wts)) if vals else math.nan

        def direction(table):  # never average directions: take the nearest saved point that has one
            h = int(round(idx))
            return next((float(table[k][h]) for k in use if not math.isnan(table[k][h])), math.nan)

        wave, wind, wind_dir, wave_dir = blend(self.wave), blend(self.wind), direction(self.wind_dir), direction(self.wave_dir)
        if math.isnan(wave):
            wave, self._missing = DEFAULT_WAVE_M, self._missing + 1
        wind = 0.0 if math.isnan(wind) else wind
        wind_dir = 0.0 if math.isnan(wind_dir) else wind_dir
        wave_dir = wind_dir if math.isnan(wave_dir) else wave_dir
        return WeatherPoint(wave, wave_dir, wind, wind_dir)

    def pop_notes(self):
        notes = [f"Offline mode: real forecast captured {self.stamp}, replayed as if departing at the capture time "
                 "(the departure date you typed is not used)."]
        if self._beyond:
            notes.append(f"{self._beyond} lookups were beyond the saved forecast; its last hour was used.")
        if self._missing:
            notes.append(f"{self._missing} lookups had no wave data (near land); {DEFAULT_WAVE_M} m was assumed.")
        self._beyond = self._missing = 0
        return notes


# =====================================================================================
#  SHIP CLIMATE ZONES: red (avoid) and green (favourable) areas
#  From ship_climate_zones.json when it exists; otherwise worked out from the weather along the route.
# =====================================================================================
class ZoneError(ValueError):
    """The climate zone file could not be used."""


def _point_in_polygon(lat, lon, poly):
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        (yi, xi), (yj, xj) = poly[i], poly[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def weather_zone(w):
    """Zone colour of a weather point when no zone file is loaded: "red", "green" or None."""
    if w.wave_m >= RED_WAVE_M or w.wind_kn >= RED_WIND_KN:
        return "red"
    if w.wave_m <= GREEN_WAVE_M and w.wind_kn <= GREEN_WIND_KN:
        return "green"
    return None


class ClimateZones:
    def __init__(self, zones=None, source=None):
        self.zones = zones or []   # each: {"name", "color", "poly" [(lat, lon)...], "months" set or None}
        self.source = source       # file name, or None = zones come from the weather

    @property
    def from_file(self):
        return self.source is not None

    @classmethod
    def load(cls, path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            raise ZoneError(f"Cannot read the climate zone file: {exc}") from exc
        raw = data.get("zones") if isinstance(data, dict) else data
        if not isinstance(raw, list) or not raw:
            raise ZoneError('The climate zone file needs a non-empty list called "zones".')
        zones = []
        for n, z in enumerate(raw, 1):
            name = str(z.get("name", f"Zone {n}")) if isinstance(z, dict) else f"Zone {n}"
            try:
                color = str(z.get("color", "")).strip().lower()
                if color not in ZONE_COLORS:
                    raise ZoneError(f'Zone "{name}": "color" must be "red" or "green".')
                cells = deg = None
                if "cells" in z:  # a list of grid cells (lower-left corner [lat, lon]) all of size cell_deg
                    deg = float(z.get("cell_deg", CLIMATE_GRID_DEG))
                    cells = {(int(round(float(a) / deg)), int(round(float(b) / deg))) for a, b in z["cells"]}
                    poly = []
                elif "polygon" in z:
                    poly = [(float(a), float(b)) for a, b in z["polygon"]]
                elif "bbox" in z:
                    la0, la1, lo0, lo1 = (float(v) for v in z["bbox"])
                    poly = [(la0, lo0), (la0, lo1), (la1, lo1), (la1, lo0)]
                else:
                    raise ZoneError(f'Zone "{name}" needs a "polygon", a "bbox" or "cells".')
                if cells is None and len(poly) < 3:
                    raise ZoneError(f'Zone "{name}": a polygon needs at least 3 points.')
                storm = None
                if z.get("wave_m") is not None or z.get("wind_kn") is not None:
                    storm = (float(z.get("wave_m", 1.0)), float(z.get("wind_kn", 10.0)))
                months = {int(m) for m in z["months"]} if z.get("months") else None
                if months and not months <= set(range(1, 13)):
                    raise ZoneError(f'Zone "{name}": "months" must be numbers 1 to 12.')
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                if isinstance(exc, ZoneError):
                    raise
                raise ZoneError(f'Zone "{name}" is not written correctly ({exc}).') from exc
            zones.append({"name": name, "color": color, "poly": poly, "months": months, "cells": cells, "deg": deg, "storm": storm})
        return cls(zones, Path(path).name)

    @classmethod
    def auto(cls):
        """The Open-Meteo climate zones if they were built, else your ship_climate_zones.json, else weather-derived zones."""
        path = _find_file(OPENMETEO_ZONE_FILE) or _find_file(ZONE_FILE)
        return cls.load(path) if path else cls()

    @property
    def count(self):
        return sum(len(z["cells"]) if z["cells"] is not None else 1 for z in self.zones)

    @staticmethod
    def _hit(z, lat, lon):
        if z["cells"] is not None:
            return (math.floor(lat / z["deg"] + 1e-9), math.floor(lon / z["deg"] + 1e-9)) in z["cells"]
        return _point_in_polygon(lat, lon, z["poly"])

    def storm_at(self, lat, lon, when):
        """(wave_m, wind_kn) forced by a test zone at this position and time, or None."""
        for z in self.zones:
            if z.get("storm") and (not z["months"] or when.month in z["months"]) and self._hit(z, lat, lon):
                return z["storm"]
        return None

    @property
    def has_storms(self):
        return any(z.get("storm") for z in self.zones)

    def classify(self, lat, lon, when):
        """"red", "green" or None for a position and time. Red wins where zones overlap."""
        found = None
        for z in self.zones:
            if z["months"] and when.month not in z["months"]:
                continue
            if self._hit(z, lat, lon):
                if z["color"] == "red":
                    return "red"
                found = "green"
        return found

    def drawable(self, when):
        """Zones active in the month of `when`, for the chart."""
        out = []
        for z in self.zones:
            if z["months"] and when.month not in z["months"]:
                continue
            if z["cells"] is not None:
                d = z["deg"]
                out += [{"name": z["name"], "color": z["color"], "cell": True,
                         "poly": [(i * d, j * d), (i * d, (j + 1) * d), ((i + 1) * d, (j + 1) * d), ((i + 1) * d, j * d)]}
                        for i, j in z["cells"]]
            else:
                out.append({"name": z["name"], "color": z["color"], "poly": z["poly"]})
        return out


def climate_zones_path():
    try:
        return Path(__file__).resolve().parent / OPENMETEO_ZONE_FILE
    except NameError:  # running inside a notebook cell
        return Path.cwd() / OPENMETEO_ZONE_FILE


def _http_json_retry(url, params, tries=3):
    for k in range(tries):
        try:
            return _http_json(url, params)
        except WeatherError as exc:  # the free service limits how fast you may ask: wait and try again
            if k < tries - 1 and ("429" in str(exc) or "limit" in str(exc).lower()):
                time.sleep(20 * (k + 1))
                continue
            raise


def build_climate_zones(progress=None):
    """Download past daily wave heights (Open-Meteo Marine API, ERA5-Ocean) for every sea cell of SNAPSHOT_AREA and save
    red / green zones for each month. Needs internet once. Returns (cells with data, path)."""
    deg = CLIMATE_GRID_DEG
    lat0, lat1, lon0, lon1 = SNAPSHOT_AREA
    land = _land_grid()
    step = (_LAND_LAT1 - _LAND_LAT0) / _LAND_ROWS
    nodes = []  # lower-left corner of every cell whose centre is sea
    for la in np.arange(math.floor(lat0 / deg) * deg, lat1, deg):
        for lo in np.arange(math.floor(lon0 / deg) * deg, lon1, deg):
            row, col = int((la + deg / 2 - _LAND_LAT0) / step), int((lo + deg / 2 - _LAND_LON0) / step)
            if not (0 <= row < land.shape[0] and 0 <= col < land.shape[1]) or not land[row, col]:
                nodes.append((round(float(la), 4), round(float(lo), 4)))

    year = datetime.now(timezone.utc).year
    first, last = year - CLIMATE_YEARS, year - 1
    stats, used = {}, 0  # stats[(lat, lon)][month] = (average daily-maximum wave, share of days at or above RED_WAVE_M)
    for i in range(0, len(nodes), CLIMATE_BATCH):
        chunk = nodes[i : i + CLIMATE_BATCH]
        data = _http_json_retry(MARINE_URL, {
            "latitude": ",".join(f"{la + deg / 2:.3f}" for la, _ in chunk),
            "longitude": ",".join(f"{lo + deg / 2:.3f}" for _, lo in chunk),
            "start_date": f"{first}-01-01", "end_date": f"{last}-12-31", "daily": "wave_height_max", "timezone": "UTC"})
        data = data if isinstance(data, list) else [data]
        for (la, lo), block in zip(chunk, data):
            daily = (block or {}).get("daily") or {}
            times, values = daily.get("time") or [], daily.get("wave_height_max") or []
            if not times or len(times) != len(values):
                continue
            v = np.array([np.nan if x is None else x for x in values], dtype=float)
            months = np.array([int(t[5:7]) for t in times])
            used += 1
            for m in range(1, 13):
                x = v[(months == m) & ~np.isnan(v)]
                if len(x) < 30:
                    continue
                stats.setdefault((la, lo), {})[m] = (float(np.mean(x)), float(np.mean(x >= RED_WAVE_M)))
        if progress:
            progress(min(i + CLIMATE_BATCH, len(nodes)), len(nodes))
        time.sleep(0.3)
    if not used:
        raise WeatherError("The weather service returned no wave history for the climate zones.")

    cells = {}
    for m in range(1, 13):
        month = {k: v[m] for k, v in stats.items() if m in v}
        if not month:
            continue
        cutoff = float(np.percentile([v[0] for v in month.values()], 100 - CLIMATE_RELATIVE_RED_PCT))
        for (la, lo), (mean, share) in month.items():
            red = (share >= CLIMATE_RED_SHARE or mean >= CLIMATE_ROUGH_MEAN_M
                   or (mean >= cutoff and mean >= CLIMATE_RELATIVE_MIN_M))
            cells.setdefault((m, "red" if red else "green"), []).append([la, lo])

    names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    why = {"red": f"rough: waves of {RED_WAVE_M:g} m or more on {CLIMATE_RED_SHARE:.0%}+ of days, or average daily-maximum wave of "
                  f"{CLIMATE_ROUGH_MEAN_M:g} m+, or among the roughest {CLIMATE_RELATIVE_RED_PCT}% of sea cells that month "
                  f"(and at least {CLIMATE_RELATIVE_MIN_M:g} m)",
           "green": "calmer: every sea cell that is not red"}
    zones = [{"name": f"{names[m - 1]} {color} ({why[color]})", "color": color, "months": [m], "cell_deg": deg, "cells": c}
             for (m, color), c in sorted(cells.items())]
    path = climate_zones_path()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"_note": f"Built by route_planner_app.py from Open-Meteo Marine API (ERA5-Ocean) daily wave_height_max, "
                            f"{first}-{last}, {deg:g} degree cells. Red = {why['red']}. Green = {why['green']}. "
                            "cells are lower-left corners [lat, lon].",
                   "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "zones": zones}, f, separators=(",", ":"))
    os.replace(tmp, path)
    return used, path


# =====================================================================================
#  FUEL MODEL: loads YOUR trained model; falls back to a placeholder formula
# =====================================================================================
BASE_NAMES = ["speed", "draft", "cargo", "wind", "trim"]  # column order of the arrays we build
KEYWORDS = {
    "speed": ("speed", "sog", "stw", "knots"),
    "draft": ("draft", "draught"),
    "cargo": ("cargo", "payload", "dwt", "load"),
    "wind": ("wind",),
    "trim": ("trim",),
}
PLACEHOLDER = "PLACEHOLDER formula (not your model)"


def placeholder_formula(rows):
    """NOT your model: a rough fuel (MT/day) with a bowl-shaped trim curve. Only used when no model is loaded."""
    speed, draft, cargo, wind, trim = rows.T
    base = 25.18 * (speed / 11.0) ** 3 * (0.92 + 0.08 * draft / 12.5) * (0.95 + 0.05 * np.minimum(cargo, 100000) / 50000)
    return base * (1.0 + 0.004 * wind) * (1.0 + 0.012 * (trim - 0.6) ** 2)


_EXPR_OK = re.compile(r"^[a-z0-9_\s.+\-*/()]+$")


def match_features(names):
    """For every model column return a 'recipe': speed / draft / cargo / wind / trim, or an expression such as speed**2.
    FEATURE_ALIASES is checked first; otherwise the column name is matched by keyword."""
    aliases = {str(k).strip().lower(): str(v).strip().lower() for k, v in FEATURE_ALIASES.items()}
    recipes, auto, unknown = [], [], []
    for name in names:
        low = str(name).strip().lower()
        key = re.sub(r"[^a-z0-9]", "", low)
        if low in aliases:
            recipe = aliases[low]
        else:
            recipe = next((b for b, words in KEYWORDS.items() if any(w in key for w in words)), None)
            if recipe:
                auto.append(recipe)
        if recipe is None:
            unknown.append(name)
        else:
            recipes.append(recipe)
    if unknown:
        raise ValueError(
            f"Could not match these model columns: {unknown}.\nAdd them to FEATURE_ALIASES at the top of the file, "
            f"for example {{'{unknown[0]}': 'speed'}}  (allowed names: {BASE_NAMES})."
        )
    dupes = sorted({r for r in auto if auto.count(r) > 1})
    if dupes:
        raise ValueError(
            f"Two or more model columns were automatically matched to {dupes}. Name each one in FEATURE_ALIASES at the "
            "top of the file, for example {'Speed_Squared': 'speed**2'}  (the model columns are: " + ", ".join(map(str, names)) + ")."
        )
    for r in recipes:
        if not _EXPR_OK.match(r) or not set(re.findall(r"[a-z_]+", r)) <= set(BASE_NAMES):
            raise ValueError(f"FEATURE_ALIASES value '{r}' is not allowed. Use only {BASE_NAMES} with + - * / ** ( ).")
    return recipes


def _find_file(name):
    """Look for a file next to this script, then in the current folder."""
    try:
        folders = [Path(__file__).resolve().parent, Path.cwd()]
    except NameError:  # running inside a notebook cell
        folders = [Path.cwd()]
    for folder in folders:
        if (folder / name).exists():
            return folder / name
    return None


class FuelModel:
    def __init__(self, predict_rows=None, source=PLACEHOLDER, feasible_fn=None):
        """predict_rows(array) -> MT/day. feasible_fn(draft, cargo, trim) -> bool can reuse your hydrostatic guardrail."""
        self.predict_rows = predict_rows or placeholder_formula
        self.source = source
        self.feasible_fn = feasible_fn

    @property
    def is_placeholder(self):
        return self.source == PLACEHOLDER

    @classmethod
    def load(cls, model_path, features_path):
        try:
            import joblib
        except ImportError as exc:
            raise ImportError("joblib is needed to load your model (pip install joblib).") from exc
        model = joblib.load(model_path)
        names = list(joblib.load(features_path))
        recipes = match_features(names)
        try:
            import pandas as pd
        except ImportError:
            pd = None

        def predict(rows):
            env = {n: rows[:, i] for i, n in enumerate(BASE_NAMES)}  # speed, draft, cargo, wind, trim as arrays
            x = np.column_stack([env[r] if r in env else eval(r, {"__builtins__": {}}, env) for r in recipes])
            if pd is not None:
                x = pd.DataFrame(x, columns=names)  # your exact column names and order
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.asarray(model.predict(x), dtype=float).ravel()

        return cls(predict_rows=predict, source=Path(model_path).name)

    @classmethod
    def auto(cls):
        """Use the model files next to this script if they exist, otherwise the placeholder."""
        model_file, features_file = _find_file(MODEL_FILE), _find_file(FEATURES_FILE)
        return cls.load(model_file, features_file) if model_file and features_file else cls()

    def daily_fuel(self, speed, draft, cargo, wind):
        """Returns (fuel MT/day, trim used): the cheapest trim of TRIM_GRID when USE_OPTIMAL_TRIM is True."""
        trims = TRIM_GRID if USE_OPTIMAL_TRIM else np.array([FIXED_TRIM])
        if self.feasible_fn is not None:
            allowed = [t for t in trims if self.feasible_fn(draft, cargo, float(t))]
            trims = np.array(allowed) if allowed else trims
        n = len(trims)
        rows = np.column_stack([np.full(n, speed), np.full(n, draft), np.full(n, cargo), np.full(n, wind), trims])
        fuel = self.predict_rows(rows)
        i = int(np.argmin(fuel))
        return float(fuel[i]), float(trims[i])


# =====================================================================================
#  PLANNER: weather -> speed loss -> fuel -> ranking
#  For every leg (one sampling interval) of every route:
#    effective wind = wind component along the heading (headwind positive by default)
#    waves slow the ship:  loss = k * Hs^2 * heading_factor   (head seas worst)
#    fuel/day comes from your model at the PLANNED speed (engine setting unchanged, the ship just goes slower)
#    leg time = distance / reduced speed;   leg fuel = fuel/day / 24 * leg time
#  Simplification: weather is read at the planned-speed arrival times.
# =====================================================================================
def _utc(moment):
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _wrap180(angle):
    return (angle + 180) % 360 - 180


def _validate(req, now, enforce_window=True):
    if req.origin not in PORTS or req.destination not in PORTS:
        raise PlanningError("Unknown port selected.")
    if req.origin == req.destination:
        raise PlanningError("Origin and destination must be different ports.")
    departure = _utc(req.departure)
    if enforce_window:  # a live forecast only covers the coming days; a captured one is replayed for any date
        if departure < now - timedelta(minutes=5):
            raise PlanningError("Departure cannot be in the past.")
        if departure > now + timedelta(days=FORECAST_WINDOW_DAYS):
            raise PlanningError(f"Weather forecasts only cover the next {FORECAST_WINDOW_DAYS} days. Choose an earlier departure.")
    return departure


def _zone_exposure(points, departure, speed, zones):
    """Red and green nautical miles along a route using the zone file. Every ~25 nm piece of the route is tested at its
    midpoint and at the time the ship gets there. Returns (red_nm, green_nm, marks)."""
    red = green = cum = 0.0
    marks = []
    for a, b in zip(points, points[1:]):
        seg = haversine_nm(a[0], a[1], b[0], b[1])
        lat, lon = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        cls = zones.classify(lat, lon, departure + timedelta(hours=(cum + seg / 2) / speed))
        if cls == "red":
            red += seg
        elif cls == "green":
            green += seg
        if cls:
            marks.append([round(lat, 3), round(lon, 3), cls])
        cum += seg
    return red, green, marks


def _evaluate(candidate, samples, req, weather, fuel_model, zones):
    fuel_total = hours_total = red_nm = green_nm = 0.0
    waves, winds, heads, trims, marks = [], [], [], [], []
    for i, s in enumerate(samples):
        w = weather.at(s["lat"], s["lon"], s["time"])
        headwind = w.wind_kn * math.cos(math.radians(w.wind_from - s["heading"]))  # + = wind from ahead
        waves.append(w.wave_m)
        winds.append(w.wind_kn)
        heads.append(headwind)
        cls = None if zones.from_file else weather_zone(w)  # no zone file: red / green come from the weather
        if cls:
            marks.append([round(s["lat"], 3), round(s["lon"], 3), cls])
        if i == len(samples) - 1:
            continue  # the destination has no leg after it
        leg_nm = samples[i + 1]["distance_nm"] - s["distance_nm"]
        if cls == "red":
            red_nm += leg_nm
        elif cls == "green":
            green_nm += leg_nm
        rel = abs(_wrap180(w.wave_from - s["heading"]))  # 0 = head seas, 180 = following seas
        heading_factor = 0.6 + 0.4 * math.cos(math.radians(rel))
        loss = min(MAX_SPEED_LOSS, WAVE_SPEED_LOSS_COEFF * w.wave_m ** 2 * heading_factor)
        hours = leg_nm / (req.speed * (1 - loss))
        daily, trim = fuel_model.daily_fuel(req.speed, req.draft, req.cargo, headwind if HEADWIND_IS_POSITIVE else -headwind)
        fuel_total += daily / 24.0 * hours
        hours_total += hours
        trims.append(trim)

    pts = candidate["points"]
    if zones.from_file:
        red_nm, green_nm, marks = _zone_exposure(pts, samples[0]["time"], req.speed, zones)
    if len(marks) > 600:
        marks = marks[:: math.ceil(len(marks) / 600)]

    total_nm = samples[-1]["distance_nm"]
    price = getattr(req, "fuel_price", FUEL_PRICE_USD_PER_MT)
    progress = [s["progress_pct"] for s in samples]
    profile = [
        {
            "pct": g,
            "wave_m": round(float(np.interp(g, progress, waves)), 2),
            "wind_kn": round(float(np.interp(g, progress, winds)), 1),
            "headwind_kn": round(float(np.interp(g, progress, heads)), 1),
        }
        for g in range(0, 101, 10)
    ]
    keep = sorted({int(round(k)) for k in np.linspace(0, len(pts) - 1, min(80, len(pts)))})
    max_wave = max(waves)
    return {
        "name": candidate["name"],
        "distance_nm": int(round(total_nm)),
        "eta_hours": round(hours_total, 1),
        "sailing_text": fmt_sailing(hours_total),
        "fuel_mt": round(fuel_total, 2),
        "cost_usd": round(fuel_total * price),
        "max_wave_m": round(max_wave, 1),
        "avg_headwind_kn": round(float(np.mean(heads)), 1),
        "avg_trim": round(float(np.mean(trims)), 2) if trims else 0.0,
        "warning": max_wave >= CAUTION_WAVE_M,
        "red_nm": int(round(red_nm)),
        "green_nm": int(round(green_nm)),
        "red_pct": round(100.0 * red_nm / total_nm, 1) if total_nm else 0.0,
        "green_pct": round(100.0 * green_nm / total_nm, 1) if total_nm else 0.0,
        "zone_marks": marks,
        "profile": profile,
        "path": [[round(pts[k][0], 3), round(pts[k][1], 3)] for k in keep],
    }


class _StormOverlay:
    """Wraps a weather provider; inside a test zone that carries wave_m / wind_kn it returns those head-sea conditions."""

    def __init__(self, base, zones, dest):
        self._base, self._zones, self._dest = base, zones, (PORTS[dest]["lat"], PORTS[dest]["lon"])

    def __getattr__(self, name):  # credit, prefetch, pop_notes, start_voyage, needs_forecast_window ...
        return getattr(self._base, name)

    def at(self, lat, lon, when):
        storm = self._zones.storm_at(lat, lon, when)
        if storm:
            ahead = bearing_deg(lat, lon, *self._dest)  # waves and wind from the direction of travel = worst for fuel
            return WeatherPoint(storm[0], ahead, storm[1], ahead)
        return self._base.at(lat, lon, when)


def plan_routes(req, weather, fuel_model, now=None, zones=None):
    """req needs: origin, destination, departure (datetime), speed (kn), draft (m), cargo (MT); fuel_price (USD/MT) is optional.
    Every candidate route is evaluated, but only ONE is returned: the one with the least fuel (zones are reported only)."""
    now = now or datetime.now(timezone.utc)
    zones = zones or ClimateZones()
    if zones.has_storms:
        weather = _StormOverlay(weather, zones, req.destination)
    departure = _validate(req, now, getattr(weather, "needs_forecast_window", True))
    if hasattr(weather, "start_voyage"):
        weather.start_voyage(departure)
    candidates = get_candidates(req.origin, req.destination)
    all_samples = [sample_route(c["points"], req.speed, departure) for c in candidates]
    weather.prefetch([(s["lat"], s["lon"]) for samples in all_samples for s in samples])  # one batched download

    routes = [_evaluate(c, s, req, weather, fuel_model, zones) for c, s in zip(candidates, all_samples)]
    baseline = routes[0]["fuel_mt"]  # savings are measured against Direct
    price = getattr(req, "fuel_price", FUEL_PRICE_USD_PER_MT)
    for r in routes:
        r["savings_mt"] = round(baseline - r["fuel_mt"], 2)  # + saves fuel, - uses extra fuel
        r["savings_pct"] = round((baseline - r["fuel_mt"]) / baseline * 100, 1) if baseline else 0.0
        r["savings_usd"] = round(r["savings_mt"] * price)

    notes = [n for c in candidates for n in c["notes"]]

    # Least fuel wins, whatever the zones are. Red / green distance is only reported. (A tie goes to the route with less
    # red-zone distance, then to the calmer one.)
    best = min(routes, key=lambda r: (r["fuel_mt"], r["red_nm"], r["max_wave_m"]))

    others = [f'{r["name"]}: {r["fuel_mt"]:.1f} MT, {r["sailing_text"]} sailing' + (f' (red zone {r["red_nm"]} nm)' if r["red_nm"] > RED_TOLERANCE_NM else "")
              for r in routes if r is not best]
    if others:
        notes.append("Also compared: " + "; ".join(others) + ".")
    if zones.has_storms:
        notes.append(f"TEST MODE: {zones.source} forces rough weather inside its storm zone(s); real weather is used elsewhere.")
    notes += weather.pop_notes()
    return {
        "routes": [best],  # one route only
        "rejected": [r for r in routes if r is not best],  # the other routes, only for drawing them on the map
        "recommended": best["name"],
        "notes": notes,
        "weather_source": weather.credit,
        "zones": zones.drawable(departure) if zones.from_file else [],
        "zone_source": zones.source or "weather-derived (no climate zone file loaded)",
        "fuel_price": price,
        "direct_red_nm": routes[0]["red_nm"],
    }


# =====================================================================================
#  CHARTS: route map (with land) and wave height along the voyage
# =====================================================================================
_LAND = None


def _land_grid():
    global _LAND
    if _LAND is None:
        bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(_LAND_BLOB)), dtype=np.uint8))
        _LAND = bits[: _LAND_ROWS * _LAND_COLS].reshape(_LAND_ROWS, _LAND_COLS).astype(bool)
    return _LAND


def draw_results(fig, req, result):
    fig.clear()
    r = result["routes"][0]
    grid = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])
    ax_map, ax_wave = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])

    # ---- map ----
    rejected = result.get("rejected", [])
    lats = [p[0] for x in [r] + rejected for p in x["path"]]
    lons = [p[1] for x in [r] + rejected for p in x["path"]]
    pad = 3.5
    lat0, lat1, lon0, lon1 = min(lats) - pad, max(lats) + pad, min(lons) - pad, max(lons) + pad
    ax_map.imshow(
        _land_grid(), extent=(_LAND_LON0, _LAND_LON1, _LAND_LAT0, _LAND_LAT1), origin="lower", aspect="auto", zorder=0,
        cmap=ListedColormap(["#dcebf6", "#cdc6b4"]), interpolation="nearest",
    )
    for z in result["zones"]:  # zones from the climate file
        c = ZONE_COLORS[z["color"]]
        ax_map.add_patch(MplPolygon([(lon, lat) for lat, lon in z["poly"]], closed=True, facecolor=c, edgecolor=c,
                                    alpha=0.25, lw=0 if z.get("cell") else 1.2, zorder=2))
    for k, x in enumerate(rejected):  # routes that were not chosen: dashed line from source to destination
        ax_map.plot([p[1] for p in x["path"]], [p[0] for p in x["path"]], color=REJECTED_COLORS[k % len(REJECTED_COLORS)],
                    lw=2.2, ls=(0, (5, 3)), zorder=2.5,
                    label=f'Rejected: {x["name"]} ({x["fuel_mt"]:.1f} MT, {x["eta_hours"]:.0f} h)')
    ax_map.plot([p[1] for p in r["path"]], [p[0] for p in r["path"]], color=ROUTE_COLOR, lw=3.2, zorder=3,
                label=f'Chosen: {r["name"]} ({r["fuel_mt"]:.1f} MT, {r["eta_hours"]:.0f} h)')
    for color in ("red", "green"):  # the parts of the route inside red / green zones
        pts = [m for m in r["zone_marks"] if m[2] == color]
        if pts:
            ax_map.scatter([m[1] for m in pts], [m[0] for m in pts], s=16, color=ZONE_COLORS[color], zorder=4,
                           edgecolors="white", linewidths=0.4)
    o, d = PORTS[req.origin], PORTS[req.destination]
    ax_map.plot(o["lon"], o["lat"], "o", color="#1b8a3a", ms=9, mec="black", zorder=5)
    ax_map.plot(d["lon"], d["lat"], "*", color="#c0392b", ms=14, mec="black", zorder=5)
    ax_map.annotate(req.origin, (o["lon"], o["lat"]), xytext=(6, 6), textcoords="offset points", fontsize=8, weight="bold", zorder=6)
    ax_map.annotate(req.destination, (d["lon"], d["lat"]), xytext=(6, -12), textcoords="offset points", fontsize=8, weight="bold", zorder=6)
    ax_map.set_xlim(lon0, lon1)
    ax_map.set_ylim(lat0, lat1)
    ax_map.set_aspect(1.0 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax_map.set_title("Optimal Route (least fuel)", fontsize=10, weight="bold")
    ax_map.set_xlabel("Longitude (deg E)")
    ax_map.set_ylabel("Latitude (deg N)")
    ax_map.grid(True, alpha=0.25, zorder=1)
    handles, _ = ax_map.get_legend_handles_labels()
    handles += [Patch(facecolor=ZONE_COLORS["red"], alpha=0.5, label="Red zone (avoid)"),
                Patch(facecolor=ZONE_COLORS["green"], alpha=0.5, label="Green zone (calmer)")]
    ax_map.legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.9)

    # ---- wave profile ----
    top = max(r["max_wave_m"] * 1.15, CAUTION_WAVE_M + 0.6)
    ax_wave.axhspan(0, GREEN_WAVE_M, color=ZONE_COLORS["green"], alpha=0.10, zorder=0)
    ax_wave.axhspan(RED_WAVE_M, top, color=ZONE_COLORS["red"], alpha=0.10, zorder=0)
    ax_wave.plot([p["pct"] for p in r["profile"]], [p["wave_m"] for p in r["profile"]], color=ROUTE_COLOR, lw=3.2, label=r["name"])
    ax_wave.axhline(CAUTION_WAVE_M, color="#c0392b", ls="--", lw=1.2, label=f"Caution ({CAUTION_WAVE_M} m)")
    ax_wave.set_ylim(0, top)
    ax_wave.set_title("Wave Height Along the Voyage", fontsize=10, weight="bold")
    ax_wave.set_xlabel("Voyage progress (%)")
    ax_wave.set_ylabel("Significant wave height (m)")
    ax_wave.grid(True, alpha=0.3)
    ax_wave.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        f"Optimal Route ({req.origin} to {req.destination} | Draft: {req.draft:.1f}m | Cargo: {req.cargo:,.0f} MT)",
        fontsize=11, weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
def generate_route_figure(
    origin,
    destination,
    speed,
    draft,
    cargo,
    departure,
    zone_mode,
    use_cached_weather,
    fuel_price=600
):
    req = SimpleNamespace(
            origin=origin,
            destination=destination,
            departure=departure,
            speed=speed,
            draft=draft,
            cargo=cargo,
            fuel_price=fuel_price
        )
    fuel_model = FuelModel.auto()
    if zone_mode =="Test Storm Route":
            zones=ClimateZones.load(r"C:\Users\amrut\OneDrive\Desktop\ship-fuel-route-advisor\zones\test_storm_direct_route.json")
    
    else:
            zones=ClimateZones.load(r"C:\Users\amrut\OneDrive\Desktop\ship-fuel-route-advisor\zones\climate_zones_openmeteo.json")
    if use_cached_weather:
        weather=SnapshotWeatherProvider()
        result=plan_routes(
            req,
            weather,
            fuel_model,
            zones=zones
)
    else:
        try:
            weather=OpenMeteoProvider()
            result=plan_routes(
                req,
                weather,
                fuel_model,
                zones=zones
            )
        except WeatherError:
            weather=SnapshotWeatherProvider()
            result=plan_routes(
                req,
                weather,
                fuel_model,
                zones=zones
            )

    result = plan_routes(
        req,
        weather,
        fuel_model,
        zones=zones
    )

    fig = Figure(figsize=(9, 5), dpi=100)

    draw_results(
        fig,
        req,
        result
    )

    return fig, result


# =====================================================================================
#  WINDOW
# =====================================================================================
class RouteApp:
    def __init__(self, root):
        self.root = root
        root.title("AI Maritime Weather-Based Route Planner  [build: climate zones + test storms]")
        root.geometry("1280x840")
        root.minsize(1100, 760)
        root.configure(bg=BG)
        self.results = queue.Queue()  # the worker thread drops its answer here
        self.live_weather = None  # created on first use so its cache is reused

        try:
            self.fuel_model = FuelModel()
        except Exception as exc:  # e.g. a column name in model_features.pkl was not recognised
            messagebox.showwarning("Fuel model", f"Could not load your model:\n\n{exc}\n\nUsing the placeholder formula for now.")
            self.fuel_model = FuelModel.load(r"C:\Users\amrut\OneDrive\Desktop\ship-fuel-route-advisor\best_fuel_model.pkl",r"C:\Users\amrut\OneDrive\Desktop\ship-fuel-route-advisor\model_features.pkl")
        try:
            self.zones = ClimateZones.auto()
        except ZoneError as exc:
            messagebox.showwarning("Climate zones", f"Could not load the climate zone file:\n\n{exc}\n\nUsing weather-derived zones for now.")
            self.zones = ClimateZones()
        print("About to create main frame")
        print("Root exists:",root.winfo_exists())
        bar = tk.Frame(root, bg=NAVY, height=52)
        bar.pack(fill="x")
        tk.Label(bar, text="\u2693  WEATHER-BASED ROUTE PLANNING & FUEL ADVISORY SYSTEM", bg=NAVY, fg="white",
                 font=("Segoe UI", 13, "bold")).pack(pady=12)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=14)
        self._build_inputs(body)
        self._build_results(body)
        self._refresh_model_label()
        self._refresh_capture_label()
        self._refresh_zone_label()

    # ---------------------------------------------------------------- layout
    def _build_inputs(self, parent):
        left = tk.Frame(parent, bg="white", bd=1, relief="solid", width=330)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)

        # Footer is packed FIRST so it always stays visible at the bottom of the panel.
        foot = tk.Frame(left, bg="white")
        foot.pack(side="bottom", fill="x", padx=14, pady=(0, 8))
        small = ("Segoe UI", 8)
        self.credit = tk.Label(foot, text="", bg="white", fg="#555555", font=("Segoe UI", 8, "underline"), cursor="hand2", anchor="w")
        self.credit.pack(side="bottom", fill="x")
        self.credit.bind("<Button-1>", lambda _e: webbrowser.open("https://open-meteo.com/"))
        buttons = tk.Frame(foot, bg="white")
        buttons.pack(side="bottom", fill="x", pady=(2, 4))
        buttons.columnconfigure((0, 1), weight=1, uniform="b")
        self.capture_button = tk.Button(buttons, text="Capture weather", command=self.on_capture, bg="#f1f3f5", relief="groove",
                                        font=small, cursor="hand2")
        self.zone_build_button = tk.Button(buttons, text="Build climate zones", command=self.on_build_zones, bg="#f1f3f5",
                                           relief="groove", font=small, cursor="hand2")
        zone_file_button = tk.Button(buttons, text="Load zone file...", command=self.on_load_zones, bg="#f1f3f5", relief="groove",
                                     font=small, cursor="hand2")
        model_button = tk.Button(buttons, text="Load fuel model...", command=self.on_load_model, bg="#f1f3f5", relief="groove",
                                 font=small, cursor="hand2")
        self.capture_button.grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=1)
        self.zone_build_button.grid(row=0, column=1, sticky="ew", padx=(2, 0), pady=1)
        zone_file_button.grid(row=1, column=0, sticky="ew", padx=(0, 2), pady=1)
        model_button.grid(row=1, column=1, sticky="ew", padx=(2, 0), pady=1)
        self.zone_label = tk.Label(foot, text="", bg="white", font=small, wraplength=300, justify="left", anchor="w")
        self.zone_label.pack(side="bottom", fill="x")
        self.model_label = tk.Label(foot, text="", bg="white", font=small, wraplength=300, justify="left", anchor="w")
        self.model_label.pack(side="bottom", fill="x")

        tk.Label(left, text="Voyage Operational Inputs", bg="white", fg=NAVY, font=("Segoe UI", 12, "bold")).pack(pady=(10, 4))

        tomorrow = (datetime.now() + timedelta(days=1)).replace(hour=6, minute=0, second=0, microsecond=0)
        self.origin, self.dest = tk.StringVar(value="Chennai"), tk.StringVar(value="Singapore")
        self.depart = tk.StringVar(value=tomorrow.strftime(DATE_FORMAT))
        self.speed, self.draft, self.cargo = tk.StringVar(value="11.0"), tk.StringVar(value="14.0"), tk.StringVar(value="65000")
        self.fuel_price = tk.StringVar(value=f"{FUEL_PRICE_USD_PER_MT:g}")
        self.offline = tk.BooleanVar(value=False)

        ports = list(PORTS)
        self._field(left, "Origin Port:", self.origin, ports)
        self._field(left, "Destination Port:", self.dest, ports)
        self._field(left, "Departure (local, YYYY-MM-DD HH:MM):", self.depart)
        self._field(left, f"Cruising Speed (knots) [{SPEED_RANGE_KN[0]:g} - {SPEED_RANGE_KN[1]:g}]:", self.speed)
        self._field(left, f"Mean Draft (m) [{DRAFT_RANGE_M[0]:g} - {DRAFT_RANGE_M[1]:g}]:", self.draft)
        self._field(left, "Amount of Cargo (metric tons):", self.cargo)
        self._field(left, "Fuel Price (USD per metric ton):", self.fuel_price)

        tk.Checkbutton(left, text="Use offline weather", variable=self.offline, bg="white", font=FONT,
                       anchor="w", activebackground="white").pack(fill="x", padx=18, pady=(4, 0))
        self.capture_label = tk.Label(left, text="", bg="white", font=small, wraplength=290, justify="left", anchor="w")
        self.capture_label.pack(fill="x", padx=36, pady=(0, 2))
        self.button = tk.Button(left, text="\u26A1  ANALYSE ROUTES", command=self.on_analyse, bg=ACCENT, fg="white",
                                activebackground="#095a99", activeforeground="white", font=("Segoe UI", 10, "bold"),
                                relief="flat", cursor="hand2", pady=8)
        self.button.pack(fill="x", padx=18, pady=(4, 6))
        self.status = tk.Label(left, text="", bg="white", fg="#444444", font=small, wraplength=290, justify="left", anchor="w")
        self.status.pack(fill="x", padx=18)

    def _field(self, parent, label, variable, choices=None):
        tk.Label(parent, text=label, bg="white", font=("Segoe UI", 9, "bold"), anchor="w", wraplength=290,
                 justify="left").pack(fill="x", padx=18, pady=(3, 1))
        if choices:
            widget = ttk.Combobox(parent, textvariable=variable, values=choices, state="readonly", font=FONT)
        else:
            widget = tk.Entry(parent, textvariable=variable, relief="solid", bd=1, font=FONT)
        widget.pack(fill="x", padx=18, ipady=2)

    def _build_results(self, parent):
        right = tk.Frame(parent, bg="white", bd=1, relief="solid")
        right.pack(side="left", fill="both", expand=True)
        tk.Label(right, text="OPTIMAL ROUTE (LEAST FUEL) FOR BRIDGE TEAM", bg="white", fg=NAVY,
                 font=("Segoe UI", 12, "bold")).pack(pady=(14, 8))

        columns = ("route", "dist", "eta", "fuel", "cost", "saving", "wave", "zones")
        heads = ("Route", "Distance (nm)", "Sailing Time", "Fuel (MT)", "Fuel Charge (USD)", "Saving vs Direct",
                 "Max Wave (m)", "Red / Green (nm)")
        widths = (105, 95, 130, 80, 120, 125, 90, 115)
        style = ttk.Style()
        style.configure("Treeview", rowheight=26, font=FONT)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        self.table = ttk.Treeview(right, columns=columns, show="headings", height=1)
        for c, h, w in zip(columns, heads, widths):
            self.table.heading(c, text=h)
            self.table.column(c, width=w, anchor="center")
        self.table.tag_configure("best", background="#d8f0e0")
        self.table.tag_configure("warn", background="#fdf0c8")
        self.table.pack(fill="x", padx=14)

        self.summary = tk.Label(right, text="Enter the voyage details and press ANALYSE ROUTES.", bg="white", fg=NAVY,
                                font=("Segoe UI", 10, "bold"), wraplength=820, justify="left", anchor="w")
        self.summary.pack(fill="x", padx=16, pady=(8, 0))
        self.notes = tk.Label(right, text="", bg="white", fg="#555555", font=("Segoe UI", 8), wraplength=820, justify="left", anchor="w")
        self.notes.pack(fill="x", padx=16, pady=(2, 0))
        self.fig = Figure(figsize=(9, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    # ---------------------------------------------------------------- actions
    def _set_status(self, text, error=False):
        self.status.config(text=text, fg="#b00020" if error else "#444444")

    def _refresh_model_label(self):
        if self.fuel_model.is_placeholder:
            self.model_label.config(text="Fuel model: PLACEHOLDER formula (not your model).", fg="#b00020")
        else:
            self.model_label.config(text=f"Fuel model: {self.fuel_model.source}", fg="#2e7d32")

    def on_load_model(self):
        kinds = [("Model files", "*.pkl *.joblib"), ("All files", "*.*")]
        model = filedialog.askopenfilename(title="Select the trained fuel model (best_fuel_model.pkl)", filetypes=kinds)
        if not model:
            return
        features = filedialog.askopenfilename(title="Select the model features file (model_features.pkl)", filetypes=kinds)
        if not features:
            return
        try:
            self.fuel_model = FuelModel.load(model, features)
        except Exception as exc:
            messagebox.showerror("Fuel model", f"Could not load the model:\n\n{exc}")
            return
        self._refresh_model_label()
        self._set_status("Fuel model loaded. Press ANALYSE ROUTES.")

    def _refresh_zone_label(self):
        if self.zones.from_file:
            self.zone_label.config(text=f"Zones: {self.zones.source} ({self.zones.count})", fg="#2e7d32")
        else:
            self.zone_label.config(text="Zones: none loaded (using forecast weather). Press Build climate zones once online.", fg="#8a5a00")

    def on_build_zones(self):
        for b in (self.zone_build_button, self.capture_button, self.button):
            b.config(state="disabled")
        self._set_status("Downloading past wave data to build the climate zones. This takes a few minutes...")
        threading.Thread(target=self._zones_worker, daemon=True).start()
        self.root.after(150, self._poll)

    def _zones_worker(self):
        try:
            count, path = build_climate_zones(lambda done, total: self.results.put(("zprogress", done, total)))
            self.results.put(("zones_built", count, str(path)))
        except Exception as exc:
            self.results.put(("error", exc, traceback.format_exc()))

    def on_load_zones(self):
        path = filedialog.askopenfilename(title="Select the ship climate zone file (JSON)",
                                          filetypes=[("Climate zone files", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.zones = ClimateZones.load(path)
        except ZoneError as exc:
            messagebox.showerror("Climate zones", str(exc))
            return
        self._refresh_zone_label()
        self._set_status("Climate zones loaded. Press ANALYSE ROUTES.")

    def _read_inputs(self):
        """Checks the form. Raises ValueError with a plain-words message."""
        if not self.origin.get() or not self.dest.get():
            raise ValueError("Select both the origin and the destination port.")
        if self.origin.get() == self.dest.get():
            raise ValueError("Origin and destination must be different ports.")
        try:
            departure = datetime.strptime(self.depart.get().strip(), DATE_FORMAT).astimezone()  # local time -> aware
        except ValueError:
            raise ValueError("Departure must look like 2026-11-23 06:00.")

        def number(var, name, low=None, high=None, unit=""):
            try:
                value = float(var.get().strip().replace(",", "."))
            except ValueError:
                raise ValueError(f"{name} must be a number.")
            if low is not None and not (low <= value <= high):
                raise ValueError(f"{name} must be between {low:g} and {high:g}{unit}.")
            if low is None and value <= 0:
                raise ValueError(f"{name} must be greater than 0.")
            return value

        return SimpleNamespace(
            origin=self.origin.get(), destination=self.dest.get(), departure=departure,
            speed=number(self.speed, "Cruising speed", *SPEED_RANGE_KN, unit=" knots"),
            draft=number(self.draft, "Mean draft", *DRAFT_RANGE_M, unit=" m"),
            cargo=number(self.cargo, "Cargo"),
            fuel_price=number(self.fuel_price, "Fuel price"),
        )

    def _make_weather(self):
        if self.offline.get():
            return SnapshotWeatherProvider()  # raises WeatherError if nothing has been captured yet
        if self.live_weather is None:
            self.live_weather = OpenMeteoProvider()
        return self.live_weather

    def _refresh_capture_label(self):
        info = snapshot_summary()
        if info:
            self.capture_label.config(text=f"Saved {info[0]} ({info[1]} pts)", fg="#2e7d32")
        else:
            self.capture_label.config(text="Nothing captured yet.", fg="#b00020")

    def on_capture(self):
        self.capture_button.config(state="disabled")
        self.button.config(state="disabled")
        self._set_status("Capturing the weather. This takes about a minute...")
        threading.Thread(target=self._capture_worker, daemon=True).start()
        self.root.after(150, self._poll)

    def _capture_worker(self):
        try:
            count = capture_snapshot(lambda done, total: self.results.put(("progress", done, total)))
            self.results.put(("captured", count, None))
        except Exception as exc:
            self.results.put(("error", exc, traceback.format_exc()))

    def on_analyse(self):
        try:
            req = self._read_inputs()
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return
        try:
            weather = self._make_weather()
        except WeatherError as exc:
            self._show_error(exc, "")
            return
        self.button.config(state="disabled", text="ANALYSING...")
        self._set_status("Evaluating routes with the captured weather..." if self.offline.get()
                         else "Fetching weather and evaluating routes...")
        # Runs in a thread so the window never freezes while the forecast downloads.
        threading.Thread(target=self._worker, args=(req, weather), daemon=True).start()
        self.root.after(150, self._poll)

    def _worker(self, req, weather):
        try:
            self.results.put(("ok", req, plan_routes(req, weather, self.fuel_model, zones=self.zones)))
        except Exception as exc:
            self.results.put(("error", exc, traceback.format_exc()))

    def _poll(self):
        message = None
        try:
            while True:
                message = self.results.get_nowait()
                if message[0] == "progress":
                    self._set_status(f"Capturing the weather... {message[1]}/{message[2]} points")
                elif message[0] == "zprogress":
                    self._set_status(f"Building climate zones from past wave data... {message[1]}/{message[2]} sea cells")
                else:
                    break
                message = None
        except queue.Empty:
            pass
        if message is None:
            self.root.after(150, self._poll)
            return
        kind, first, second = message
        self.button.config(state="normal", text="\u26A1  ANALYSE ROUTES")
        self.capture_button.config(state="normal")
        self.zone_build_button.config(state="normal")
        if kind == "zones_built":
            try:
                self.zones = ClimateZones.load(second)
            except ZoneError as exc:
                messagebox.showerror("Climate zones", str(exc))
                return
            self._refresh_zone_label()
            self._set_status(f"Climate zones built from {first} sea cells of real wave history. Press ANALYSE ROUTES.")
        elif kind == "ok":
            self._show(first, second)
        elif kind == "captured":
            self._refresh_capture_label()
            self._set_status(f"Captured {first} points. Tick 'Use offline weather' to use them without internet.")
        else:
            self._show_error(first, second)

    def _show(self, req, result):
        self.table.delete(*self.table.get_children())
        best = result["routes"][0]
        saving = ("0.0 MT (Base)" if best["name"] == "Direct"
                  else f'{best["savings_mt"]:+.2f} MT ({best["savings_pct"]:+.1f}%)')
        wave = f'{best["max_wave_m"]:.1f}' + (" \u26A0" if best["warning"] else "")
        self.table.insert("", "end", tags=("warn",) if (best["warning"] or best["red_nm"] > RED_TOLERANCE_NM) else ("best",), values=(
            best["name"], f'{best["distance_nm"]:,}', best["sailing_text"], f'{best["fuel_mt"]:.2f}',
            f'${best["cost_usd"]:,}', saving, wave, f'{best["red_nm"]} / {best["green_nm"]}'))

        text = f'Optimal route: {best["name"]} - least fuel, {best["fuel_mt"]:.1f} MT (fuel charge about ${best["cost_usd"]:,}).'
        text += f' Estimated sailing time: {best["sailing_text"]} for {best["distance_nm"]:,} nm.'
        if best["name"] != "Direct" and best["savings_mt"] > 0:
            text += f' Saves {best["savings_mt"]:.1f} MT (${best["savings_usd"]:,}) versus Direct.'
        if best["red_nm"] > RED_TOLERANCE_NM:
            text += f' Note: {best["red_nm"]} nm of this route is inside red zones; it is still the least-fuel option.'
        else:
            text += f' Stays out of red zones; {best["green_pct"]:.0f}% of the way is in green zones.'
        if best["warning"]:
            text += f' Sea-state warning: waves up to {best["max_wave_m"]:.1f} m (caution level {CAUTION_WAVE_M:g} m).'
        self.summary.config(text=text)

        draw_results(self.fig, req, result)
        self.canvas.draw_idle()
        self.notes.config(text="  ".join(result["notes"] + [f'Zones: {result["zone_source"]}.']))
        self._set_status("Done.")
        self.credit.config(text="Weather data by Open-Meteo.com")

    def _show_error(self, exc, trace):
        self._set_status("")
        if isinstance(exc, PlanningError):
            messagebox.showwarning("Route Planning Alert", f"{exc}\n\nPlease enter new inputs.")
        elif isinstance(exc, WeatherError):
            hint = ("Press 'Capture weather for offline use' while you have internet." if self.offline.get()
                    else "Check your internet connection, or use the offline weather you captured earlier.")
            messagebox.showerror("Weather Service", f"{exc}\n\n{hint}")
        else:
            print(trace)
            messagebox.showerror("Unexpected error", f"{type(exc).__name__}: {exc}")


# =====================================================================================
#  ENTRY POINTS
# =====================================================================================
def selftest():
    """Plans Chennai -> Singapore and prints the table. No window. Uses live weather, or the captured weather if offline."""
    req = SimpleNamespace(origin="Chennai", destination="Singapore", departure=datetime.now(timezone.utc) + timedelta(days=1),
                          speed=11.0, draft=14.0, cargo=65000.0)
    model = FuelModel.auto()
    try:
        zones = ClimateZones.auto()
        result = plan_routes(req, OpenMeteoProvider(), model, zones=zones)
    except WeatherError as live_error:
        print("Live weather not available:", live_error)
        try:
            result = plan_routes(req, SnapshotWeatherProvider(), model, zones=zones)
        except WeatherError as offline_error:
            print("Captured weather not available either:", offline_error)
            return
    print(f"Fuel model: {model.source}")
    print(f"Zones: {result['zone_source']}")
    print(f"{'Route':<17}{'nm':>7}{'hrs':>8}{'fuel MT':>10}{'USD':>10}{'vs Direct':>11}{'max wave':>10}{'red nm':>8}{'green nm':>10}")
    for r in result["routes"]:
        print(f"{r['name']:<17}{r['distance_nm']:>7}{r['eta_hours']:>8}{r['fuel_mt']:>10}{r['cost_usd']:>10}{r['savings_mt']:>11}"
              f"{r['max_wave_m']:>10}{r['red_nm']:>8}{r['green_nm']:>10}")
    print("Optimal route:", result["recommended"])
    for n in result["notes"]:
        print("Note:", n)


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    try:
        root = tk.Tk()

        print("Tk root created")
        print("Root exists:", root.winfo_exists())

        app = RouteApp(root)

        print("RouteApp created successfully")

        root.mainloop()

    except Exception as e:
        import traceback

        print("\n=== STARTUP ERROR ===")
        traceback.print_exc()
        print("Error:", e)
        print("=====================\n")


# =====================================================================================
#  BUILT-IN DATA (generated once; you never need to edit this)
#  _ROUTE_BLOB : sea routes for every pair of the 10 default ports (direct + weather-avoidance routes)
#  _LAND_BLOB  : coarse land map (0.125 degree cells) used only to shade the chart
# =====================================================================================
_ROUTE_BLOB = """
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
j/8PAKyWEQ==
"""

_LAND_LAT0, _LAND_LAT1, _LAND_LON0, _LAND_LON1 = -4.0, 32.0, 48.0, 112.0
_LAND_ROWS, _LAND_COLS = 288, 512
_LAND_BLOB = """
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
"""

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
