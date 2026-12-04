# Smart Grid Digital Twin – Run with Real DRL Agent

The digital twin room simulation can use decisions from the trained R-MO-SAC agent via a small Flask backend.

## 1. Train a model (if you haven’t already)

```bash
pip install -r requirements.txt
python train.py --episodes 100 --max-steps 500
```

This produces `./checkpoints/final_model.pth` (or use another checkpoint).

## 2. Start the backend

```bash
python server.py
```

- Backend runs at **http://127.0.0.1:5000/**
- Serves the UI at **http://127.0.0.1:5000/** (open in browser)
- DRL endpoint: **POST http://127.0.0.1:5000/api/decision**

Optional:

- `python server.py --port 5001` to use another port
- Set env var `DRL_CHECKPOINT` to a different `.pth` path if needed

## 3. Open the digital twin

In your browser go to:

**http://127.0.0.1:5000/**

(Or http://localhost:5000/ if you use that host.)

When the UI is served from this origin, it will call `/api/decision` for every decision (switch ON and “Request DRL decision”); those requests are handled by the Flask app using the loaded R-MO-SAC policy.

## 4. Without the backend (mock only)

If you open `smart_grid_digital_twin.html` directly (e.g. double‑click or `file:///...`), the page will use the built‑in **mock** because no API origin is set. No Python server is required for that.

## API

**POST /api/decision**

- **Body (JSON):** `{ "time_of_day": 0–23, "weather": "sunny"|"cloudy"|"windy", optional "soc": 0–1 }`
- **Response (JSON):** `{ "energy_source", "confidence", "battery_level", "grid_usage", "reason" }`

The backend builds a state from `time_of_day` and `weather`, runs the loaded agent (deterministic), and maps the action to the response fields for the UI.
