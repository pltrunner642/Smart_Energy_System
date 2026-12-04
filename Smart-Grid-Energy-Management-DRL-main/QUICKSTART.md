# Quick Start Guide

## Installation

```bash
pip install -r requirements.txt
```

## Quick Test

Test that all components work:

```bash
python example_usage.py
```

## Training

Train the R-MO-SAC agent with default parameters:

```bash
python train.py
```

Train with custom parameters:

```bash
python train.py --episodes 2000 --K 5 --alpha 0.15 --eta 0.2 --device cuda
```

## Evaluation

After training, evaluate the model:

```bash
python evaluate.py --model-path ./checkpoints/final_model.pth
```

## Key Parameters

- `--K`: Number of critic networks (default: 3, must be ≥ 2)
- `--alpha`: Entropy temperature (default: 0.2)
- `--eta`: Battery degradation penalty weight (default: 0.1)
- `--k1`: Uncertainty weight for risk sensitivity (default: 0.5)
- `--k2`: Critic variance weight for risk sensitivity (default: 0.5)
- `--lam-min`: Minimum risk sensitivity (default: 0.0)
- `--lam-max`: Maximum risk sensitivity (default: 2.0)

## Expected Output

Training will:
1. Print progress every 10 episodes
2. Save checkpoints every 100 episodes to `./checkpoints/`
3. Generate training curves plot at the end

Evaluation will:
1. Run the trained policy for specified episodes
2. Generate comprehensive visualization plots
3. Print summary statistics

## Troubleshooting

**Import errors**: Make sure all files are in the correct directory structure.

**CUDA errors**: Use `--device cpu` if CUDA is not available.

**Memory issues**: Reduce `--batch-size` or `--buffer-size`.
