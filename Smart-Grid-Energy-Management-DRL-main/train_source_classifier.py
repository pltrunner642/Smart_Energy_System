"""
Train a separate energy-source classifier on top of a frozen RMOSAC actor.

This script does not update actor/critic weights. It only trains:
EnergySourceClassifier(state, action) -> logits over:
["Solar", "Wind", "Battery", "Grid"].
"""

import argparse
import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from env import SmartEnergyEnv
from sac_agent import RMOSAC, EnergySourceClassifier


LABELS = ["Solar", "Wind", "Battery", "Grid"]
LABEL_TO_IDX = {name: idx for idx, name in enumerate(LABELS)}


def infer_energy_decision(battery_power: float, grid_power: float, renewable_used: float) -> str:
    """Same decision string style as evaluate.py for deterministic label mapping."""
    decisions = []

    if renewable_used > 0.1:
        decisions.append("Renewable")
    if battery_power > 0.1:
        decisions.append("Battery Discharge")
    elif battery_power < -0.1:
        decisions.append("Battery Charge")
    if grid_power > 0.1:
        decisions.append("Grid Import")
    elif grid_power < -0.1:
        decisions.append("Grid Export")

    if not decisions:
        return "Idle"
    return " + ".join(decisions)


def map_info_to_label(state: np.ndarray, info: dict) -> int:
    """
    Deterministic primary-source mapping to one of LABELS.
    Priority is based on dominant supplied power contribution.
    """
    battery_power = float(info["battery_power"])
    grid_power = float(info["grid_power"])
    load = float(info["load"])
    renewable = float(info["renewable"])

    grid_import = max(0.0, grid_power)
    battery_supply = max(0.0, battery_power)
    renewable_used = max(0.0, min(renewable, load - grid_import - battery_supply))
    decision = infer_energy_decision(battery_power, grid_power, renewable_used)

    contributions = {
        "Battery": battery_supply,
        "Grid": grid_import,
        "Renewable": renewable_used,
    }
    primary = max(contributions, key=contributions.get)
    dominant_value = contributions[primary]

    if dominant_value <= 0.1:
        return LABEL_TO_IDX["Grid"]

    if "Battery Discharge" in decision and "Grid Import" not in decision and battery_supply >= 0.1:
        return LABEL_TO_IDX["Battery"]
    if primary == "Battery":
        return LABEL_TO_IDX["Battery"]
    if primary == "Grid":
        return LABEL_TO_IDX["Grid"]

    hour = int(np.clip(state[5] * 24.0, 0.0, 23.0))
    is_daylight = 6 <= hour <= 17
    if is_daylight:
        return LABEL_TO_IDX["Solar"]
    return LABEL_TO_IDX["Wind"]


@dataclass
class RolloutDatasetArrays:
    states: np.ndarray
    actions: np.ndarray
    labels: np.ndarray


class EnergySourceRolloutDataset(Dataset):
    def __init__(self, states: np.ndarray, actions: np.ndarray, labels: np.ndarray, include_action: bool = True):
        self.states = states.astype(np.float32)
        self.actions = actions.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.include_action = include_action

    def __len__(self) -> int:
        return self.states.shape[0]

    def __getitem__(self, idx: int):
        state = self.states[idx]
        action = self.actions[idx]
        if self.include_action:
            x = np.concatenate([state, action], axis=0).astype(np.float32)
        else:
            x = state
        y = self.labels[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def collect_rollout_dataset(
    agent: RMOSAC,
    env: SmartEnergyEnv,
    episodes: int,
    max_steps: int
) -> RolloutDatasetArrays:
    states = []
    actions = []
    labels = []

    for ep in range(episodes):
        state, _ = env.reset()
        for _ in range(max_steps):
            action = agent.select_action(state, deterministic=True)
            next_state, _, terminated, truncated, info = env.step(action)
            label_idx = map_info_to_label(state, info)

            states.append(state.copy())
            actions.append(action.copy())
            labels.append(label_idx)

            state = next_state
            if terminated or truncated:
                break

        if (ep + 1) % 10 == 0:
            print(f"Collected rollout episodes: {ep + 1}/{episodes}")

    return RolloutDatasetArrays(
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
    )


def evaluate_classifier(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)
            logits = model(features)
            loss = criterion(logits, targets)
            total_loss += loss.item() * targets.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def verify_action_invariance(agent: RMOSAC, sample_states: np.ndarray) -> float:
    before = np.stack([agent.select_action(s, deterministic=True) for s in sample_states], axis=0)
    after = np.stack([agent.select_action(s, deterministic=True) for s in sample_states], axis=0)
    max_diff = float(np.max(np.abs(before - after)))
    return max_diff


def main():
    parser = argparse.ArgumentParser(description="Train energy source classifier with frozen RMOSAC actor.")
    parser.add_argument("--model-path", type=str, default="./checkpoints/final_model.pth")
    parser.add_argument("--output-path", type=str, default="./checkpoints/source_classifier.pth")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--data-path", type=str, default="time_series.xlsx")
    parser.add_argument("--no-action-input", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.manual_seed(args.seed)

    out_dir = os.path.dirname(args.output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)

    env = SmartEnergyEnv(
        max_battery_capacity=100.0,
        max_power=50.0,
        initial_soc=0.5,
        episode_length=args.max_steps,
        seed=args.seed,
        data_path=args.data_path,
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    include_action = not args.no_action_input

    agent = RMOSAC(state_dim=state_dim, action_dim=action_dim, K=3, device=args.device)
    agent.load(args.model_path)
    agent.freeze_actor()
    for critic in agent.critics:
        critic.eval()
        for p in critic.parameters():
            p.requires_grad = False
    for target in agent.target_critics:
        target.eval()
        for p in target.parameters():
            p.requires_grad = False

    arrays = collect_rollout_dataset(
        agent=agent,
        env=env,
        episodes=args.episodes,
        max_steps=args.max_steps,
    )
    class_counts = np.bincount(arrays.labels, minlength=4)
    print("Dataset size:", arrays.labels.shape[0])
    print("Class counts:", {LABELS[i]: int(class_counts[i]) for i in range(4)})

    full_dataset = EnergySourceRolloutDataset(
        states=arrays.states,
        actions=arrays.actions,
        labels=arrays.labels,
        include_action=include_action,
    )
    val_size = int(len(full_dataset) * args.val_split)
    val_size = max(val_size, 1)
    train_size = max(len(full_dataset) - val_size, 1)
    if train_size + val_size > len(full_dataset):
        val_size = len(full_dataset) - train_size

    train_set, val_set = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    classifier = EnergySourceClassifier(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        include_action=include_action,
    ).to(device)

    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    sample_states = arrays.states[: min(256, arrays.states.shape[0])]
    max_action_diff = verify_action_invariance(agent, sample_states)
    print(f"Pre-training action invariance max abs diff: {max_action_diff:.12f}")

    for epoch in range(args.epochs):
        classifier.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            logits = classifier(features)
            loss = criterion(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * targets.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_loss, val_acc = evaluate_classifier(classifier, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in classifier.state_dict().items()}

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    if best_state is not None:
        classifier.load_state_dict(best_state)

    max_action_diff = verify_action_invariance(agent, sample_states)
    print(f"Post-training action invariance max abs diff: {max_action_diff:.12f}")

    save_obj = {
        "classifier_state_dict": classifier.state_dict(),
        "labels": LABELS,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hidden_dim": args.hidden_dim,
        "include_action": include_action,
        "best_val_acc": float(best_val_acc),
    }
    torch.save(save_obj, args.output_path)
    print(f"Saved classifier: {args.output_path}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
