"""
Training Script for R-MO-SAC Smart Energy System

Integrates all modules:
- Environment (returns r, U)
- R-MO-SAC Agent
- Cost Module (Module 2)
- Carbon Module (Module 3)
- Battery Module (Module 4)
- Replay Buffer
"""

import numpy as np
import torch
import argparse
import os
from collections import deque
import matplotlib.pyplot as plt

from env import SmartEnergyEnv
from sac_agent import RMOSAC
from replay_buffer import ReplayBuffer
from modules.cost_module import CostModule
from modules.carbon_module import CarbonModule
from modules.battery_module import BatteryHealthModule


def train(
    episodes: int = 1000,
    max_steps: int = 24,
    batch_size: int = 64,
    buffer_size: int = 100000,
    update_frequency: int = 1,
    K: int = 3,
    alpha: float = 0.2,
    eta: float = 0.1,
    k1: float = 0.5,
    k2: float = 0.5,
    lam_min: float = 0.0,
    lam_max: float = 2.0,
    gamma: float = 0.99,
    seed: int = 42,
    save_dir: str = './checkpoints',
    device: str = 'cpu'
):
    """
    Train R-MO-SAC agent
    
    Args:
        episodes: Number of training episodes
        max_steps: Maximum steps per episode
        batch_size: Batch size for training
        buffer_size: Replay buffer size
        update_frequency: Update agent every N steps
        K: Number of critic networks
        alpha: Entropy temperature
        eta: Battery degradation penalty weight
        k1: Uncertainty weight for risk sensitivity
        k2: Critic variance weight for risk sensitivity
        lam_min: Minimum risk sensitivity
        lam_max: Maximum risk sensitivity
        gamma: Discount factor
        seed: Random seed
        save_dir: Directory to save checkpoints
        device: Device ('cpu' or 'cuda')
    """
    # Set random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device == 'cuda':
        torch.cuda.manual_seed(seed)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize environment
    env = SmartEnergyEnv(
        max_battery_capacity=13.5,
        max_power=5.0,
        initial_soc=0.5,
        episode_length=max_steps,
        seed=seed
    )
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Initialize agent
    agent = RMOSAC(
        state_dim=state_dim,
        action_dim=action_dim,
        K=K,
        alpha=alpha,
        eta=eta,
        k1=k1,
        k2=k2,
        lam_min=lam_min,
        lam_max=lam_max,
        gamma=gamma,
        device=device
    )
    
    # Initialize replay buffer
    buffer = ReplayBuffer(buffer_size, state_dim, action_dim)
    
    # Initialize modules
    cost_module = CostModule()
    carbon_module = CarbonModule()
    battery_module = BatteryHealthModule(
        max_capacity=env.max_battery_capacity,
        max_power=env.max_power
    )
    
    # Training statistics
    episode_rewards = []
    episode_lengths = []
    episode_costs = []
    episode_carbons = []
    episode_degradations = []
    
    # Moving averages for logging
    reward_window = deque(maxlen=100)
    cost_window = deque(maxlen=100)
    carbon_window = deque(maxlen=100)
    degradation_window = deque(maxlen=100)
    
    print("=" * 60)
    print("R-MO-SAC Training Started")
    print(f"K (critics): {K}")
    print(f"Alpha (entropy): {alpha}")
    print(f"Eta (degradation penalty): {eta}")
    print(f"Risk sensitivity: [{lam_min}, {lam_max}]")
    print("=" * 60)
    
    global_step = 0
    update_info = {}

    for episode in range(episodes):
        state, _ = env.reset()
        battery_module.reset(state[0])  # Reset with initial SOC
        
        episode_reward = 0.0
        episode_cost = 0.0
        episode_carbon = 0.0
        episode_degradation = 0.0
        prev_soc = state[0]
        
        for step in range(max_steps):
            # Select action
            if buffer.size < batch_size:
                # Random action during warm-up
                action = env.action_space.sample()
            else:
                action = agent.select_action(state, deterministic=False)
            
            # Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Extract information
            U = info['uncertainty']  # Uncertainty signal from environment
            grid_power = info['grid_power']
            battery_power = info['battery_power']
            price = info['price']
            carbon_intensity = info['carbon_intensity']
            load = info['load']
            renewable = info['renewable']
            current_soc = info['soc']
            
            # Compute battery degradation D
            degradation = battery_module.compute_degradation(
                soc=current_soc,
                action=action[0],
                prev_soc=prev_soc
            )
            
            # Compute cost and carbon components
            cost, cost_breakdown = cost_module.compute_cost(
                grid_power=grid_power, 
                price=price, 
                renewable_available=renewable, 
                load_demand=load
            )
            
            # Same renewable_used definition as evaluate.py / train_source_classifier (load balance)
            grid_import = max(0, grid_power)
            battery_discharge = max(0, battery_power)
            renewable_used = max(0, min(renewable, load - grid_import - battery_discharge))
            carbon_penalty, carbon_breakdown = carbon_module.compute_carbon_penalty(
                grid_power, carbon_intensity, renewable, renewable_used
            )
            
            # Integrate cost and carbon into reward signal
            # Base reward from environment is economic reward
            # Add cost-aware and carbon-aware components
            cost_reward = cost_module.compute_reward_component(
                grid_power=grid_power, 
                price=price, 
                renewable_available=renewable, 
                load_demand=load
            )
            carbon_reward = carbon_module.compute_reward_component(
                grid_power, carbon_intensity, renewable, renewable_used
            )
            
            # Enhanced reward: base economic reward + cost optimization + carbon awareness
            # Note: Base reward already includes grid cost, so we add additional components
            enhanced_reward = reward + 0.5 * cost_reward + 0.3 * carbon_reward
            
            # Store transition: (s, a, r, D, U, s_next)
            # r is the enhanced reward that includes cost and carbon considerations
            buffer.store(
                state=state,
                action=action,
                reward=enhanced_reward,  # Enhanced reward with cost and carbon
                degradation=degradation,
                uncertainty=U,
                next_state=next_state,
                done=done
            )
            
            # Update agent
            if buffer.size >= batch_size and global_step % update_frequency == 0:
                # Sample batch
                batch = buffer.sample(batch_size)
                states, actions, rewards, degradations, uncertainties, next_states, dones = batch
                
                # Update agent
                update_info = agent.update(
                    states, actions, rewards, degradations,
                    uncertainties, next_states, dones
                )
            
            # Accumulate statistics (episode reward matches replay-buffer objective)
            episode_reward += enhanced_reward
            episode_cost += cost
            episode_carbon += carbon_penalty
            episode_degradation += degradation
            
            state = next_state
            prev_soc = current_soc
            global_step += 1
            
            if done:
                break
        
        # Episode statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)
        episode_costs.append(episode_cost)
        episode_carbons.append(episode_carbon)
        episode_degradations.append(episode_degradation)
        
        reward_window.append(episode_reward)
        cost_window.append(episode_cost)
        carbon_window.append(episode_carbon)
        degradation_window.append(episode_degradation)
        
        # Logging
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(reward_window)
            avg_cost = np.mean(cost_window)
            avg_carbon = np.mean(carbon_window)
            avg_degradation = np.mean(degradation_window)
            
            print(f"Episode {episode + 1}/{episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Cost: {avg_cost:.2f}")
            print(f"  Avg Carbon Penalty: {avg_carbon:.2f}")
            print(f"  Avg Degradation: {avg_degradation:.4f}")
            if buffer.size >= batch_size:
                print(f"  Critic Loss: {update_info.get('critic_loss', 0):.4f}")
                print(f"  Actor Loss: {update_info.get('actor_loss', 0):.4f}")
                print(f"  Q Mean: {update_info.get('q_mean', 0):.2f}")
                print(f"  Q Std: {update_info.get('q_std', 0):.4f}")
                print(f"  Lambda Risk: {update_info.get('lambda_risk', 0):.4f}")
            print()
        
        # Save checkpoint
        if (episode + 1) % 100 == 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_ep{episode + 1}.pth')
            agent.save(checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")
    
    # Save final model
    final_path = os.path.join(save_dir, 'final_model.pth')
    agent.save(final_path)
    print(f"\nFinal model saved: {final_path}")
    
    # Plot training curves
    plot_training_curves(
        episode_rewards, episode_costs, episode_carbons, episode_degradations,
        save_path=os.path.join(save_dir, 'training_curves.png')
    )
    
    return agent, {
        'rewards': episode_rewards,
        'costs': episode_costs,
        'carbons': episode_carbons,
        'degradations': episode_degradations
    }


def plot_training_curves(rewards, costs, carbons, degradations, save_path=None):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    window = 10

    # Rewards
    axes[0, 0].plot(rewards, alpha=0.3, color='blue', label='Episode Reward')
    if len(rewards) > window:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window - 1, len(rewards)), smoothed, color='red', label='Smoothed')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Costs
    axes[0, 1].plot(costs, alpha=0.3, color='orange', label='Episode Cost')
    if len(costs) > window:
        smoothed = np.convolve(costs, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window - 1, len(costs)), smoothed, color='red', label='Smoothed')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Cost')
    axes[0, 1].set_title('Operational Costs')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Carbon penalties
    axes[1, 0].plot(carbons, alpha=0.3, color='green', label='Carbon Penalty')
    if len(carbons) > window:
        smoothed = np.convolve(carbons, np.ones(window)/window, mode='valid')
        axes[1, 0].plot(range(window - 1, len(carbons)), smoothed, color='red', label='Smoothed')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Carbon Penalty')
    axes[1, 0].set_title('Carbon Penalties')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Degradations
    axes[1, 1].plot(degradations, alpha=0.3, color='purple', label='Battery Degradation')
    if len(degradations) > window:
        smoothed = np.convolve(degradations, np.ones(window)/window, mode='valid')
        axes[1, 1].plot(range(window - 1, len(degradations)), smoothed, color='red', label='Smoothed')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Degradation')
    axes[1, 1].set_title('Battery Degradation')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Training curves saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train R-MO-SAC Agent')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--max-steps', type=int, default=24, help='Max steps per episode')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--buffer-size', type=int, default=100000, help='Replay buffer size')
    parser.add_argument('--K', type=int, default=3, help='Number of critic networks')
    parser.add_argument('--alpha', type=float, default=0.2, help='Entropy temperature')
    parser.add_argument('--eta', type=float, default=0.1, help='Degradation penalty weight')
    parser.add_argument('--k1', type=float, default=0.5, help='Uncertainty weight')
    parser.add_argument('--k2', type=float, default=0.5, help='Critic variance weight')
    parser.add_argument('--lam-min', type=float, default=0.0, help='Min risk sensitivity')
    parser.add_argument('--lam-max', type=float, default=2.0, help='Max risk sensitivity')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device')
    
    args = parser.parse_args()
    
    train(
        episodes=args.episodes,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        K=args.K,
        alpha=args.alpha,
        eta=args.eta,
        k1=args.k1,
        k2=args.k2,
        lam_min=args.lam_min,
        lam_max=args.lam_max,
        gamma=args.gamma,
        seed=args.seed,
        save_dir=args.save_dir,
        device=args.device
    )
