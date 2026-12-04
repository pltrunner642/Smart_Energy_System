Smart Energy Management System using Deep Reinforcement Learning

A complete Deep Reinforcement Learning implementation of the Robust Multi-Objective Soft Actor-Critic (R-MO-SAC) algorithm for smart energy system optimization.

## Overview

This project implements a sophisticated DRL agent that optimizes energy management in a smart grid system with:
- **Battery storage** with health-aware management
- **Renewable energy** integration (solar/wind)
- **Time-varying electricity prices** (dynamic pricing)
- **Carbon intensity** awareness
- **Risk-aware learning** using uncertainty signals

## Key Features

### Module 1: Core DRL Agent (R-MO-SAC)
- **Multiple Critics (K ≥ 2)**: Robust Q-value estimation using ensemble of critic networks
- **Risk-Aware Learning**: Adaptive risk sensitivity based on uncertainty signal U and critic variance
- **Gaussian Policy**: Continuous action space with mean and log-std outputs
- **Battery Degradation Penalty**: Long-term battery health optimization

### Module 2: Cost-Aware Optimization
- Real-time electricity pricing
- Grid import/export cost management
- Encourages low-price charging and high-price discharging

### Module 3: Renewable & Carbon-Aware
- Maximizes renewable energy utilization
- Penalizes carbon-intensive grid usage
- Environmental objective integration

### Module 4: Battery Health & Lifespan
- Depth of discharge (DOD) penalties
- C-rate (charge/discharge rate) penalties
- Cycling frequency penalties
- Ensures long-term battery lifespan

## Algorithm Details

### R-MO-SAC Algorithm (NOT Standard SAC)

**Key Differences from Standard SAC:**
1. **Multiple Critics**: Uses K independent critic networks (K ≥ 2) instead of 2
2. **Risk-Aware Target**: `y = r + γ * (min(q_i) - λ * q_std)` where λ adapts to uncertainty
3. **Uncertainty Signal**: Explicitly uses environment uncertainty U in learning
4. **Degradation Penalty**: Battery degradation D appears directly in actor loss

**Risk Sensitivity:**
```
λ = clamp(lam_min, lam_max, k1 * U + k2 * q_std)
```

**Actor Loss:**
```
L_actor = α * log(P(a|s)) - average(Q[i](s,a)) + η * D
```

Where:
- `α`: Entropy temperature (exploration)
- `η`: Battery degradation penalty weight
- `D`: Battery degradation computed from DOD, C-rate, cycling

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <project-directory>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train the R-MO-SAC agent:

```bash
python train.py --episodes 1000 --K 3 --alpha 0.2 --eta 0.1
```

**Key Arguments:**
- `--episodes`: Number of training episodes (default: 1000)
- `--K`: Number of critic networks (default: 3, must be ≥ 2)
- `--alpha`: Entropy temperature parameter (default: 0.2)
- `--eta`: Battery degradation penalty weight (default: 0.1)
- `--k1`: Uncertainty weight for risk sensitivity (default: 0.5)
- `--k2`: Critic variance weight for risk sensitivity (default: 0.5)
- `--lam-min`: Minimum risk sensitivity (default: 0.0)
- `--lam-max`: Maximum risk sensitivity (default: 2.0)
- `--gamma`: Discount factor (default: 0.99)
- `--device`: Device to use ('cpu' or 'cuda', default: 'cpu')
- `--save-dir`: Directory to save checkpoints (default: './checkpoints')

**Example:**
```bash
python train.py --episodes 2000 --K 5 --alpha 0.15 --eta 0.2 --device cuda
```

### Evaluation

Evaluate a trained model:

```bash
python evaluate.py --model-path ./checkpoints/final_model.pth --episodes 5
```

**Arguments:**
- `--model-path`: Path to saved model checkpoint (required)
- `--episodes`: Number of evaluation episodes (default: 5)
- `--plot-dir`: Directory to save evaluation plots (default: './evaluation_plots')

**Example:**
```bash
python evaluate.py --model-path ./checkpoints/checkpoint_ep1000.pth --episodes 10
```

## Project Structure

```
.
├── env.py                    # Smart energy environment
├── sac_agent.py             # R-MO-SAC agent implementation
├── replay_buffer.py         # Replay buffer for transitions
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── modules/
│   ├── __init__.py
│   ├── cost_module.py       # Module 2: Cost optimization
│   ├── carbon_module.py     # Module 3: Carbon awareness
│   └── battery_module.py    # Module 4: Battery health
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Environment Details

**State Space:**
- SOC (State of Charge): [0, 1]
- Load demand: [0, 100] kW
- Renewable generation: [0, 100] kW
- Electricity price: [0.05, 0.5] $/kWh
- Carbon intensity: [0.1, 1.0] normalized
- Hour of day: [0, 1] normalized

**Action Space:**
- Battery power: [-1, 1] normalized → [-50, 50] kW
- Positive = discharge, Negative = charge

**Rewards:**
- Economic reward: Negative of grid cost
- Includes cost, carbon, and degradation penalties

**Uncertainty Signal U:**
- Computed from renewable variance, load variance, and price volatility
- Used for risk-aware learning

## Implementation Notes

### Why This is NOT Standard SAC

1. **Multiple Critics**: Standard SAC uses 2 critics (Q1, Q2). R-MO-SAC uses K ≥ 2 critics for robustness.

2. **Risk-Aware Target**: Standard SAC uses `min(Q1, Q2)`. R-MO-SAC uses `min(q_i) - λ * q_std` where λ adapts to uncertainty.

3. **Uncertainty Integration**: R-MO-SAC explicitly uses uncertainty signal U from environment, which standard SAC does not.

4. **Degradation Penalty**: Battery degradation D appears directly in actor loss, ensuring long-term battery health.

5. **Multi-Objective**: Optimizes cost, carbon, and battery health simultaneously.

### Key Design Choices

- **Gaussian Policy**: Actor outputs mean and log-std for continuous actions
- **Independent Critics**: Each critic is a separate neural network
- **Soft Updates**: Target critics updated with τ = 0.005
- **Replay Buffer**: Stores (s, a, r, D, U, s_next) transitions
- **Risk Adaptation**: λ dynamically adjusts based on uncertainty and critic variance

## Results

After training, the evaluation script generates comprehensive plots showing:
- Battery SOC trajectory
- Charge/discharge actions
- Grid import/export
- Electricity prices
- Load vs renewable generation
- Carbon intensity
- Rewards and costs
- Uncertainty and degradation signals

## Citation

If you use this implementation, please cite the R-MO-SAC algorithm paper (if available) and acknowledge this implementation.

## License

[Specify your license here]

## Contact

[Your contact information]
