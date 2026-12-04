"""
Flask backend for Smart Grid Digital Twin.

Exposes POST /api/decision that:
- Accepts time_of_day and weather from the UI
- Builds a state vector compatible with the R-MO-SAC env
- Runs the trained agent (deterministic) and returns JSON for the UI.

No rule-based energy logic: the decision (action + derived labels) comes from the DRL agent.
"""

import os
import sys
from typing import Tuple

import numpy as np
import torch

# Project root
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from flask import Flask, request, jsonify, send_from_directory, Response

app = Flask(__name__)

# Global agent and config (lazy-loaded)
_agent = None
_source_classifier = None
_source_labels = ["Solar", "Wind", "Battery", "Grid"]
_state_dim = 6
_action_dim = 1
_K = 3
_max_power = 5.0
_max_capacity = 13.5
_default_checkpoint = os.path.join(ROOT, "checkpoints", "final_model.pth")
_default_classifier_checkpoint = os.path.join(ROOT, "checkpoints", "source_classifier.pth")


def _build_state(time_of_day: int, weather: str, soc: float) -> np.ndarray:
    """
    Build env-compatible state [SOC, load_norm, renewable_norm, price_norm, carbon_norm, hour_norm]
    from UI inputs. Used only to query the agent; no dataset required.
    """
    hour_norm = np.clip(time_of_day / 24.0, 0.0, 1.0)
    # Time-of-day effects: load and price higher during typical peak (e.g. 7-9, 18-21)
    hour = time_of_day % 24
    peak = 1.0 if (7 <= hour <= 9 or 18 <= hour <= 21) else 0.3
    load_norm = np.clip(0.3 + 0.5 * peak + 0.1 * (hour / 24.0), 0.0, 1.0)
    price_norm = np.clip(0.25 + 0.4 * peak, 0.0, 1.0)
    # Weather -> renewable availability
    if weather == "sunny":
        renewable_norm = 0.75
        carbon_norm = 0.25
    elif weather == "windy":
        renewable_norm = 0.55
        carbon_norm = 0.45
    else:  # cloudy
        renewable_norm = 0.2
        carbon_norm = 0.8
    return np.array(
        [
            np.clip(soc, 0.0, 1.0),
            float(load_norm),
            float(renewable_norm),
            float(price_norm),
            float(carbon_norm),
            float(hour_norm),
        ],
        dtype=np.float32,
    )


def _compute_power_metrics(state: np.ndarray, action: np.ndarray) -> dict:
    """
    Compute battery/grid proxies from state and action for UI metrics.
    """
    soc = float(state[0])
    load_norm = float(state[1])
    renewable_norm = float(state[2])
    act = float(action[0]) if action.size else 0.0
    act = np.clip(act, -1.0, 1.0)
    battery_power_kw = act * _max_power
    soc_change = -battery_power_kw / _max_capacity
    next_soc = np.clip(soc + soc_change, 0.0, 1.0)
    battery_level_pct = round(next_soc * 100)

    # Net demand proxy (normalized space ~ 0–1, scale to kW for sign of grid)
    net_demand_proxy_kw = (load_norm - renewable_norm) * 40.0
    grid_power_proxy = net_demand_proxy_kw - battery_power_kw
    grid_usage = grid_power_proxy > 0.5

    return {
        "battery_level_pct": int(round(next_soc * 100)),
        "grid_usage": bool(grid_usage),
        "battery_power_kw": float(battery_power_kw),
        "grid_power_proxy_kw": float(grid_power_proxy),
    }


def _build_reason(
    energy_source: str,
    confidence: float,
    time_of_day: int,
    weather: str,
    battery_level_pct: int,
    grid_usage: bool,
    battery_power_kw: float,
) -> str:
    """Generate a contextual reason for the energy source decision."""
    hour = time_of_day % 24
    hour_str = f"{hour:02d}:00"
    conf_pct = int(round(confidence * 100))

    if energy_source == "Solar":
        if weather == "sunny":
            return (
                f"Solar selected ({conf_pct}% confidence): Sunny weather and daylight at {hour_str}. "
                "High solar irradiance favors direct renewable use."
            )
        return (
            f"Solar selected ({conf_pct}% confidence): Daylight at {hour_str}. "
            f"Some solar available despite {weather} conditions."
        )

    if energy_source == "Wind":
        if weather == "windy":
            return (
                f"Wind selected ({conf_pct}% confidence): Windy conditions at {hour_str}. "
                "Wind generation sufficient to meet demand."
            )
        return (
            f"Wind selected ({conf_pct}% confidence): Hour {hour_str}. "
            f"Wind generation preferred given {weather} weather."
        )

    if energy_source == "Battery":
        if battery_level_pct < 5:
            return (
                f"Battery reported at low level ({battery_level_pct}%). "
                "Consider verifying SOC or switching to grid/renewable."
            )
        if battery_power_kw > 0:
            return (
                f"Battery discharging ({conf_pct}% confidence): SOC at {battery_level_pct}%. "
                f"Using stored energy to meet demand at {hour_str}."
            )
        return (
            f"Battery charging ({conf_pct}% confidence): SOC at {battery_level_pct}%. "
            f"Absorbing surplus power at {hour_str}."
        )

    # Grid
    if grid_usage:
        if weather == "cloudy":
            return (
                f"Grid import ({conf_pct}% confidence): Cloudy, low solar at {hour_str}. "
                f"Battery at {battery_level_pct}%."
            )
        if battery_level_pct < 25:
            return (
                f"Grid import ({conf_pct}% confidence): Low battery ({battery_level_pct}%) at {hour_str}. "
                "Grid supplements demand."
            )
        return (
            f"Grid import ({conf_pct}% confidence): Demand met from grid at {hour_str}. "
            f"Battery {battery_level_pct}%, {weather} conditions."
        )
    return (
        f"Grid export ({conf_pct}% confidence): Surplus sent to grid at {hour_str}. "
        f"Battery {battery_level_pct}%, {weather}."
    )


def _predict_energy_source(state: np.ndarray, action: np.ndarray) -> Tuple[str, float]:
    classifier, labels, include_action = get_source_classifier()
    if include_action:
        features = np.concatenate([state, action], axis=0).astype(np.float32)
    else:
        features = state.astype(np.float32)

    x = torch.from_numpy(features).unsqueeze(0)
    with torch.no_grad():
        logits = classifier(x)
        probs = torch.softmax(logits, dim=1)
        idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, idx].item())
    return labels[idx], confidence


def _critic_confidence(agent, state: np.ndarray, action: np.ndarray) -> float:
    """
    Derive a confidence score from critic disagreement.
    Lower variance across critics => higher confidence.
    """
    state_t = torch.from_numpy(state.astype(np.float32)).unsqueeze(0)
    action_t = torch.from_numpy(action.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        q_vals = [float(critic(state_t, action_t).item()) for critic in agent.critics]
    var = float(np.var(q_vals)) if q_vals else 0.0
    confidence = 1.0 / (1.0 + var)
    return float(np.clip(confidence, 0.1, 0.98))


def _fallback_energy_source(state: np.ndarray, action: np.ndarray, weather: str, grid_usage: bool) -> str:
    """
    Fallback mapping if classifier checkpoint is unavailable.
    Uses action sign, grid usage, and renewable availability.
    """
    act = float(action[0]) if action.size else 0.0
    renewable_norm = float(state[2]) if state.size >= 3 else 0.0

    if act > 0.2:
        return "Battery"
    if grid_usage:
        return "Grid"
    if renewable_norm >= 0.5:
        return "Wind" if weather == "windy" else "Solar"
    return "Grid"


def get_agent():
    global _agent
    if _agent is not None:
        return _agent
    checkpoint = os.environ.get("DRL_CHECKPOINT", _default_checkpoint)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            "DRL checkpoint not found at {}. Train first: python train.py ...".format(checkpoint)
        )
    from sac_agent import RMOSAC

    _agent = RMOSAC(
        state_dim=_state_dim,
        action_dim=_action_dim,
        K=_K,
        device="cpu",
    )
    _agent.load(checkpoint)
    _agent.actor.eval()
    for c in _agent.critics:
        c.eval()
    return _agent


def get_source_classifier():
    global _source_classifier, _source_labels
    if _source_classifier is not None:
        include_action = getattr(_source_classifier, "include_action", True)
        return _source_classifier, _source_labels, include_action

    ckpt_path = os.environ.get("SOURCE_CLASSIFIER_CHECKPOINT", _default_classifier_checkpoint)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            "Source classifier checkpoint not found at {}. "
            "Train it first: python train_source_classifier.py ...".format(ckpt_path)
        )

    from sac_agent import EnergySourceClassifier

    payload = torch.load(ckpt_path, map_location="cpu")
    labels = payload.get("labels", _source_labels)
    include_action = bool(payload.get("include_action", True))
    hidden_dim = int(payload.get("hidden_dim", 128))
    state_dim = int(payload.get("state_dim", _state_dim))
    action_dim = int(payload.get("action_dim", _action_dim))

    classifier = EnergySourceClassifier(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        include_action=include_action,
    )
    classifier.load_state_dict(payload["classifier_state_dict"])
    classifier.eval()

    _source_classifier = classifier
    _source_labels = labels
    return _source_classifier, _source_labels, include_action


@app.route("/api/decision", methods=["POST"])
def api_decision():
    """
    Request body (JSON): { "time_of_day": 0–23, "weather": "sunny"|"cloudy"|"windy", optional "soc": 0–1 }
    Response (JSON): { "energy_source", "confidence", "battery_level", "grid_usage", "reason" }
    """
    try:
        data = request.get_json() or {}
        time_of_day = int(data.get("time_of_day", 12))
        weather = (data.get("weather") or "sunny").lower()
        if weather not in ("sunny", "cloudy", "windy"):
            weather = "sunny"
        soc = float(data.get("soc", 0.5))
        soc = np.clip(soc, 0.0, 1.0)
    except (TypeError, ValueError) as e:
        return jsonify({"error": "Invalid input: {}".format(e)}), 400

    try:
        agent = get_agent()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    state = _build_state(time_of_day, weather, soc)
    action = agent.select_action(state, deterministic=True)
    metrics = _compute_power_metrics(state, action)

    confidence = _critic_confidence(agent, state, action)
    try:
        energy_source, _ = _predict_energy_source(state, action)
    except FileNotFoundError:
        energy_source = _fallback_energy_source(state, action, weather, bool(metrics["grid_usage"]))

    reason = _build_reason(
        energy_source=str(energy_source),
        confidence=float(confidence),
        time_of_day=time_of_day,
        weather=weather,
        battery_level_pct=int(metrics["battery_level_pct"]),
        grid_usage=bool(metrics["grid_usage"]),
        battery_power_kw=float(metrics["battery_power_kw"]),
    )

    return jsonify(
        {
            "energy_source": str(energy_source),
            "confidence": float(confidence),
            "battery_level": int(metrics["battery_level_pct"]),
            "grid_usage": bool(metrics["grid_usage"]),
            "reason": reason,
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/smart_grid_ui_enhancements.js")
def serve_js():
    """Serve the frontend JavaScript so power switch and all buttons work."""
    return send_from_directory(
        ROOT, "smart_grid_ui_enhancements.js", mimetype="application/javascript"
    )


@app.route("/")
def index():
    """Serve the digital twin UI with inlined JS so power switch and all buttons work."""
    html_path = os.path.join(ROOT, "smart_grid_digital_twin.html")
    js_path = os.path.join(ROOT, "smart_grid_ui_enhancements.js")
    if not os.path.isfile(html_path):
        return "smart_grid_digital_twin.html not found.", 404
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    # Inline the JS so it always loads (avoids 404/cache/path issues)
    if os.path.isfile(js_path):
        with open(js_path, "r", encoding="utf-8") as jf:
            js_content = jf.read()
        html = html.replace(
            '<script src="smart_grid_ui_enhancements.js"></script>',
            '<script>' + js_content + '</script>'
        )
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    # Skip Flask's automatic .env load to avoid UnicodeDecodeError if .env is non-UTF-8
    os.environ["FLASK_SKIP_DOTENV"] = "1"
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=5000, help="Bind port")
    parser.add_argument("--debug", action="store_true", help="Flask debug")
    args = parser.parse_args()
    print("Smart Grid Digital Twin backend: http://{}:{}/".format(args.host, args.port))
    print("Open in browser for UI; POST /api/decision for DRL decisions.")
    app.run(host=args.host, port=args.port, debug=args.debug)
