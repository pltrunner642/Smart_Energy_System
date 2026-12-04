# Project Analysis & How to Run

This document gives a **complete analysis** of the Smart Grid Energy Management DRL project and **step-by-step instructions** to run it.

---

## 1. Project Overview

| Aspect | Description |
|--------|--------------|
| **Goal** | Optimize energy management in a smart grid using **Deep Reinforcement Learning** |
| **Algorithm** | **R-MO-SAC** (Robust Multi-Objective Soft Actor-Critic) — *not* standard SAC |
| **Environment** | Dataset-driven: time-series Excel/CSV provides load, renewable, price, carbon; agent controls battery and grid |
| **Outputs** | Trained policy (checkpoints), evaluation plots (SOC, grid power, costs, rewards) |

### What Makes This Different from Standard SAC

- **K ≥ 2 critics** (ensemble) for robust Q-estimation  
- **Risk-aware target**: `min(q_i) - λ * q_std` with λ adapting to uncertainty U  
- **Uncertainty signal U** from the environment (renewable/load/price volatility)  
- **Battery degradation D** in the actor loss (long-term battery health)  
- **Multi-objective**: cost (Module 2), carbon (Module 3), battery health (Module 4)  

---

## 2. Repository Structure

```
CIP_Project/
├── env.py                 # SmartEnergyEnv: dataset-driven Gym env, state/action/reward/U
├── sac_agent.py           # R-MO-SAC agent (actor, K critics, risk-aware updates)
├── replay_buffer.py       # Replay buffer: (s, a, r, D, U, s_next, done)
├── train.py               # Training loop: env + agent + modules + buffer
├── evaluate.py            # Evaluation: load policy, run episodes, plot results
├── example_usage.py       # Quick sanity check (env, agent, modules)
├── modules/
│   ├── cost_module.py     # Module 2: grid cost, export penalty, dependence penalty
│   ├── carbon_module.py   # Module 3: carbon penalty, renewable reward
│   └── battery_module.py # Module 4: degradation D (DOD, C-rate, cycling)
├── requirements.txt       # Python dependencies
├── README.md              # High-level description and usage
├── QUICKSTART.md          # Short run guide
└── .gitignore             # Ignores venv, checkpoints, *.pth, Excel datasets
```

**Note:** `CIP_mini_dataset.xlsx` and `time_series.xlsx` are in `.gitignore`. You must place a dataset file in the project root (or pass its path to the environment).

---

## 3. Data and Environment

### 3.1 Dataset

- **Default path:** `time_series.xlsx` in the project root (configurable via `SmartEnergyEnv(data_path=...)`).
- **Format:** Excel (`.xlsx`) or CSV (`.csv`). If the file is missing, the env falls back to **synthetic** 24-step data.
- **Expected columns** (names are matched flexibly, case-insensitive):
  - **Time:** `timestamp`, `time`, `datetime`, `date` (optional; used for sorting and hour-of-day)
  - **Load:** `load`, `demand`, `load_demand`
  - **Price:** `price`, `electricity_price`, `tariff`
  - **Renewable:** any column whose name contains `solar`, `pv`, `wind`, `irradiance`, `renewable` (summed)
  - **Carbon:** `carbon_intensity`, `co2_intensity`, `co2`, `carbon` (optional; derived from renewable if missing)
- **In env:** Prices are scaled (e.g. `/1000`) and clipped to a realistic $/kWh range; grid power is clipped to ±20 kW; reward is normalized for stability.

### 3.2 State Space (6-D)

| Index | Quantity           | Range / Notes                          |
|-------|--------------------|----------------------------------------|
| 0     | SOC                | [0, 1] (internal; not from dataset)    |
| 1     | Load (normalized)  | [0, 1]                                 |
| 2     | Renewable (norm.)  | [0, 1]                                 |
| 3     | Price (normalized) | [0, 1]                                 |
| 4     | Carbon intensity   | [0, 1]                                 |
| 5     | Hour of day        | [0, 1] (from timestamp or step index)  |

### 3.3 Action Space

- **Single continuous action:** battery power, normalized in **[-1, 1]**.
- **Mapping:** `[-1, 1]` → `[-max_power, max_power]` (e.g. ±50 kW).
- **Sign:** Positive = discharge (supply), Negative = charge (consume).

### 3.4 Reward and Info

- **Reward:** Base economic reward = `-grid_cost`, then scaled by `REWARD_SCALE` (e.g. 50). In `train.py`, cost and carbon modules add further components to form an *enhanced* reward.
- **Info:** Includes `uncertainty` (U), `grid_power`, `battery_power`, `soc`, `price`, `carbon_intensity`, `load`, `renewable`.

---

## 4. Training Pipeline (train.py)

1. **Env:** `SmartEnergyEnv(episode_length=max_steps, ...)` loads the dataset; episode length is clipped to `min(max_steps, len(dataset))`.
2. **Agent:** R-MO-SAC with K critics, risk parameters (k1, k2, lam_min, lam_max), entropy α, degradation weight η.
3. **Replay buffer:** Stores `(s, a, r, D, U, s_next, done)`.
4. **Per step:**  
   - Get U and transition from env.  
   - Compute D (battery module), cost (cost module), carbon penalty (carbon module).  
   - Build enhanced reward; store transition; sample batch and update agent when buffer has enough samples.
5. **Outputs:** Checkpoints every 100 episodes in `--save-dir`, final model, and a training-curves plot.

---

## 5. Evaluation (evaluate.py)

- Loads a saved policy from `--model-path`.
- Runs the env for `--episodes` episodes with the trained agent (deterministic policy).
- Aggregates SOC, grid power, costs, rewards, etc., and saves plots under `--plot-dir` (e.g. `evaluation_results.png`).

---

## 6. How to Run

### 6.1 Prerequisites

- **Python:** 3.8+ (3.10+ recommended).
- **Dataset:** Place `time_series.xlsx` (or `CIP_mini_dataset.xlsx`) in the project root, or use another path and pass it when creating the env (requires a small code change in `train.py`/`evaluate.py` if you want it as default). If the file is missing, the env uses synthetic data.

### 6.2 Install Dependencies

From the project root:

```bash
pip install -r requirements.txt
```

This installs: `torch`, `numpy`, `matplotlib`, `gymnasium`, `pandas`, `openpyxl`.

### 6.3 Quick Test (No Training)

Verify env, agent, and modules:

```bash
python example_usage.py
```

Expected: short printout showing initial state, one step, reward, U, and that cost/carbon/battery modules run without error.

### 6.4 Training

**Default (CPU, 1000 episodes, 24 steps/episode):**

```bash
python train.py
```

**With options:**

```bash
python train.py --episodes 1000 --max-steps 1000 --K 3 --alpha 0.2 --eta 0.1 --device cuda --save-dir ./checkpoints
```

**Useful arguments:**

| Argument        | Default   | Description                          |
|----------------|----------|--------------------------------------|
| `--episodes`   | 1000     | Number of training episodes          |
| `--max-steps`  | 24       | Max steps per episode (cap by dataset length for full pass) |
| `--batch-size` | 64       | Batch size for agent updates         |
| `--buffer-size`| 100000   | Replay buffer capacity               |
| `--K`          | 3        | Number of critic networks (≥ 2)      |
| `--alpha`      | 0.2      | Entropy temperature                  |
| `--eta`        | 0.1      | Battery degradation penalty weight   |
| `--k1`         | 0.5      | Uncertainty weight for λ            |
| `--k2`         | 0.5      | Critic variance weight for λ        |
| `--lam-min`    | 0.0      | Min risk sensitivity                |
| `--lam-max`    | 2.0      | Max risk sensitivity                |
| `--gamma`      | 0.99     | Discount factor                     |
| `--seed`       | 42       | Random seed                          |
| `--save-dir`   | ./checkpoints | Checkpoint directory             |
| `--device`     | cpu      | `cpu` or `cuda`                      |

After training you get:

- `./checkpoints/final_model.pth`
- `./checkpoints/checkpoint_ep100.pth`, `checkpoint_ep200.pth`, ...
- `./checkpoints/training_curves.png`

### 6.5 Evaluation

After training, run the saved policy:

```bash
python evaluate.py --model-path ./checkpoints/final_model.pth --episodes 5 --max-steps 100
```

**Arguments:**

| Argument        | Default           | Description                |
|----------------|-------------------|----------------------------|
| `--model-path` | (required)        | Path to `.pth` checkpoint  |
| `--episodes`   | 5                 | Number of evaluation runs  |
| `--max-steps`  | 24                | Steps per episode          |
| `--seed`       | 42                | Random seed                |
| `--device`     | cpu               | `cpu` or `cuda`            |
| `--plot-dir`   | ./evaluation_plots| Where to save plots       |
| `--no-save`    | false             | Do not save plots          |

Plots are saved under `--plot-dir` (e.g. `evaluation_results.png`).

---

## 7. End-to-End Run Summary

```bash
# 1. Install
pip install -r requirements.txt

# 2. (Optional) Put your time-series Excel in project root as time_series.xlsx

# 3. Quick test
python example_usage.py

# 4. Train (adjust episodes/max-steps/device as needed)
python train.py --episodes 100 --max-steps 500 --device cpu

# 5. Evaluate
python evaluate.py --model-path ./checkpoints/final_model.pth --episodes 5
```

---

## 8. Troubleshooting

| Issue | What to do |
|-------|------------|
| **Dataset not found** | Put `time_series.xlsx` (or your file) in the project root, or the env will use synthetic data. |
| **Excel read error** | Install `openpyxl`: `pip install openpyxl`. For CSV, use a file named like `time_series.csv` and ensure the env’s `data_path` points to it (or rename to `.csv` and set path). |
| **CUDA out of memory** | Use `--device cpu` or reduce `--batch-size` / `--buffer-size`. |
| **Training very slow** | Use `--max-steps` to limit steps per episode (e.g. 500); use `--device cuda` if available. |
| **No checkpoint after run** | Check `--save-dir`; checkpoints are written every 100 episodes and at the end. |

---

## 9. Summary

- **Project:** R-MO-SAC for smart grid energy management with dataset-driven env and cost/carbon/battery modules.
- **Run:** Install deps → (optional) add dataset → `example_usage.py` → `train.py` → `evaluate.py --model-path ./checkpoints/final_model.pth`.
- **Data:** Excel/CSV with load, renewable, price (and optionally time, carbon); default file `time_series.xlsx` in project root; fallback is synthetic data.
