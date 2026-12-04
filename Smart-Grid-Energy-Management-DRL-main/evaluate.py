"""
Evaluation Script for R-MO-SAC Smart Energy System

Evaluates trained policy and visualizes:
- Battery SOC over time
- Grid usage (import/export)
- Operational costs
- Reward signals
- Carbon intensity and renewable utilization
"""

import numpy as np
import torch
import argparse
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from env import SmartEnergyEnv
from sac_agent import RMOSAC
from modules.cost_module import CostModule
from modules.carbon_module import CarbonModule
from modules.battery_module import BatteryHealthModule


def infer_energy_decision(battery_power, grid_power, renewable_used):
    """
    Infer energy source decisions from continuous DRL actions
    
    This function interprets the agent's continuous actions to determine
    which energy sources are being used at each time step.
    
    Args:
        battery_power: Battery power (positive = discharge, negative = charge) in kW
        grid_power: Grid power (positive = import, negative = export) in kW
        renewable_used: Amount of renewable energy used (kW)
    
    Returns:
        String describing the energy decision (e.g., "Renewable + Battery Charge")
    """
    decisions = []
    
    # Check renewable usage
    if renewable_used > 0.1:
        decisions.append("Renewable")
    
    # Check battery operation
    # Positive battery_power = discharge (supply power)
    # Negative battery_power = charge (consume power)
    if battery_power > 0.1:
        decisions.append("Battery Discharge")
    elif battery_power < -0.1:
        decisions.append("Battery Charge")
    
    # Check grid operation
    if grid_power > 0.1:
        decisions.append("Grid Import")
    elif grid_power < -0.1:
        decisions.append("Grid Export")
    
    # If no active decisions, system is idle
    if not decisions:
        return "Idle"
    
    return " + ".join(decisions)


def evaluate(
    model_path: str,
    episodes: int = 5,
    max_steps: int = 24,
    seed: int = 42,
    device: str = 'cpu',
    save_plots: bool = True,
    plot_dir: str = './evaluation_plots',
    randomize_episodes: bool = True,
):
    """
    Evaluate trained R-MO-SAC agent
    
    Args:
        model_path: Path to saved model checkpoint
        episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode
        seed: Random seed
        device: Device ('cpu' or 'cuda')
        save_plots: Whether to save plots
        plot_dir: Directory to save plots
        randomize_episodes: If True, each episode uses a random contiguous data window
            (when possible) and random initial SOC so metrics differ across episodes.
            If False, legacy behavior: always start at dataset row 0 with ``initial_soc``.
    """
    import os
    os.makedirs(plot_dir, exist_ok=True)
    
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
        device=device
    )
    
    # Load trained model
    print(f"Loading model from: {model_path}")
    agent.load(model_path)
    agent.actor.eval()  # Set to evaluation mode
    
    # Initialize modules
    cost_module = CostModule()
    carbon_module = CarbonModule()
    battery_module = BatteryHealthModule(
        max_capacity=env.max_battery_capacity,
        max_power=env.max_power
    )
    
    # Storage for visualization
    all_socs = []
    all_actions = []
    all_rewards = []
    all_costs = []
    all_grid_powers = []
    all_prices = []
    all_carbon_intensities = []
    all_renewables = []
    all_loads = []
    all_uncertainties = []
    all_degradations = []
    all_decisions = []  # Store decisions for analysis/export
    all_times = []  # Store time of day for each step
    
    print("=" * 60)
    print("Evaluating R-MO-SAC Agent")
    print("=" * 60)
    
    total_reward = 0.0
    total_cost = 0.0
    
    reset_options = None
    if randomize_episodes:
        reset_options = {
            "randomize_start": True,
            "randomize_initial_soc": True,
        }

    for episode in range(episodes):
        if episode == 0:
            state, reset_info = env.reset(
                seed=seed,
                options=reset_options,
            )
        else:
            state, reset_info = env.reset(options=reset_options)
        battery_module.reset(state[0])

        if randomize_episodes:
            print(
                f"Episode {episode + 1} reset: data rows [{reset_info['episode_data_start']}, "
                f"{reset_info['episode_data_start'] + reset_info['episode_horizon'] - 1}], "
                f"horizon={reset_info['episode_horizon']}, SOC0={state[0]:.3f}"
            )

        episode_socs = []
        episode_actions = []
        episode_rewards = []
        episode_costs = []
        episode_grid_powers = []
        episode_prices = []
        episode_carbon_intensities = []
        episode_renewables = []
        episode_loads = []
        episode_uncertainties = []
        episode_degradations = []
        episode_decisions = []  # Store decisions for analysis
        episode_times = []  # Store time of day
        
        prev_soc = state[0]
        episode_reward = 0.0
        episode_cost = 0.0
        
        # Print episode header
        print(f"\nEpisode {episode + 1} - Decision Log:")
        print("-" * 80)
        
        for step in range(max_steps):
            # Select action (deterministic for evaluation)
            action = agent.select_action(state, deterministic=True)
            
            # Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Extract information
            U = info['uncertainty']
            grid_power = info['grid_power']
            battery_power = info['battery_power']  # Extract battery power
            price = info['price']
            carbon_intensity = info['carbon_intensity']
            load = info['load']
            renewable = info['renewable']
            current_soc = info['soc']
            
            # Extract time of day from state (6th element, normalized [0, 1] = hour/24)
            time_of_day_normalized = state[5]
            time_of_day = int(time_of_day_normalized * 24) % 24  # Convert to hour (0-23)
            
            # Compute renewable_used: amount of renewable energy actually consumed
            # Renewable is used to satisfy load, minus what's covered by grid import and battery discharge
            grid_import = max(0, grid_power)
            battery_discharge = max(0, battery_power)
            renewable_used = max(0, min(renewable, load - grid_import - battery_discharge))
            
            # Infer energy decision
            decision = infer_energy_decision(
                battery_power=battery_power,
                grid_power=grid_power,
                renewable_used=renewable_used
            )
            
            # Print decision log
            print(
                f"Time {time_of_day:02d}:00 | "
                f"SOC={current_soc:.2f} | "
                f"Price=${price:.2f} | "
                f"Decision -> {decision}"
            )
            
            # Compute degradation
            degradation = battery_module.compute_degradation(
                soc=current_soc,
                action=action[0],
                prev_soc=prev_soc
            )
            
            # Compute cost and carbon
            cost, _ = cost_module.compute_cost(
                grid_power, price, renewable, load
            )
            
            # Store data
            episode_socs.append(current_soc)
            episode_actions.append(action[0] * env.max_power)  # Convert to kW
            episode_rewards.append(reward)
            episode_costs.append(cost)
            episode_grid_powers.append(grid_power)
            episode_prices.append(price)
            episode_carbon_intensities.append(carbon_intensity)
            episode_renewables.append(renewable)
            episode_loads.append(load)
            episode_uncertainties.append(U)
            episode_degradations.append(degradation)
            episode_decisions.append(decision)
            episode_times.append(time_of_day)
            
            episode_reward += reward
            episode_cost += cost
            
            state = next_state
            prev_soc = current_soc
            
            if done:
                break
        
        print("-" * 80)
        
        # Store episode data
        all_socs.append(episode_socs)
        all_actions.append(episode_actions)
        all_rewards.append(episode_rewards)
        all_costs.append(episode_costs)
        all_grid_powers.append(episode_grid_powers)
        all_prices.append(episode_prices)
        all_carbon_intensities.append(episode_carbon_intensities)
        all_renewables.append(episode_renewables)
        all_loads.append(episode_loads)
        all_uncertainties.append(episode_uncertainties)
        all_degradations.append(episode_degradations)
        all_decisions.append(episode_decisions)
        all_times.append(episode_times)
        
        total_reward += episode_reward
        total_cost += episode_cost
        
        print(f"Episode {episode + 1}:")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Total Cost: {episode_cost:.2f}")
        print(f"  Avg SOC: {np.mean(episode_socs):.3f}")
        print(f"  Avg Grid Power: {np.mean(episode_grid_powers):.2f} kW")
        print(f"  Avg Uncertainty: {np.mean(episode_uncertainties):.4f}")
        print(f"  Total Degradation: {np.sum(episode_degradations):.4f}")
        print()
    
    # Print summary
    print("=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"Average Episode Reward: {total_reward / episodes:.2f}")
    print(f"Average Episode Cost: {total_cost / episodes:.2f}")
    print(f"Average SOC: {np.mean([np.mean(soc) for soc in all_socs]):.3f}")
    print(f"Average Grid Power: {np.mean([np.mean(gp) for gp in all_grid_powers]):.2f} kW")
    print()
    
    # Plot results
    plot_evaluation_results(
        all_socs, all_actions, all_rewards, all_costs,
        all_grid_powers, all_prices, all_carbon_intensities,
        all_renewables, all_loads, all_uncertainties, all_degradations,
        save_path=plot_dir if save_plots else None
    )


def plot_evaluation_results(
    socs, actions, rewards, costs, grid_powers, prices,
    carbon_intensities, renewables, loads, uncertainties, degradations,
    save_path=None
):
    """Plot comprehensive evaluation results"""
    
    # Use first episode for detailed plot
    episode_idx = 0
    hours = np.arange(len(socs[episode_idx]))
    
    # Convert lists to numpy arrays for plotting
    actions_array = np.array(actions[episode_idx])
    grid_powers_array = np.array(grid_powers[episode_idx])
    prices_array = np.array(prices[episode_idx])
    carbon_intensities_array = np.array(carbon_intensities[episode_idx])
    renewables_array = np.array(renewables[episode_idx])
    loads_array = np.array(loads[episode_idx])
    rewards_array = np.array(rewards[episode_idx])
    costs_array = np.array(costs[episode_idx])
    uncertainties_array = np.array(uncertainties[episode_idx])
    degradations_array = np.array(degradations[episode_idx])
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Battery SOC
    ax1 = fig.add_subplot(gs[0, 0])
    for i, soc in enumerate(socs[:3]):  # Plot first 3 episodes
        ax1.plot(soc, alpha=0.6, label=f'Episode {i+1}')
    ax1.axhline(y=0.2, color='r', linestyle='--', alpha=0.5, label='Low SOC threshold')
    ax1.axhline(y=0.8, color='g', linestyle='--', alpha=0.5, label='High SOC threshold')
    ax1.set_xlabel('Hour')
    ax1.set_ylabel('State of Charge (SOC)')
    ax1.set_title('Battery State of Charge')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # 2. Battery Power (Actions)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(actions_array, color='purple', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.fill_between(hours, 0, actions_array, where=(actions_array > 0),
                     alpha=0.3, color='red', label='Discharge')
    ax2.fill_between(hours, 0, actions_array, where=(actions_array < 0),
                     alpha=0.3, color='green', label='Charge')
    ax2.set_xlabel('Hour')
    ax2.set_ylabel('Battery Power (kW)')
    ax2.set_title('Battery Charge/Discharge Actions')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Grid Power
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(grid_powers_array, color='blue', linewidth=2)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax3.fill_between(hours, 0, grid_powers_array, where=(grid_powers_array > 0),
                     alpha=0.3, color='orange', label='Import')
    ax3.fill_between(hours, 0, grid_powers_array, where=(grid_powers_array < 0),
                     alpha=0.3, color='cyan', label='Export')
    ax3.set_xlabel('Hour')
    ax3.set_ylabel('Grid Power (kW)')
    ax3.set_title('Grid Import/Export')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Electricity Price
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(prices_array, color='gold', linewidth=2, marker='o', markersize=4)
    ax4.set_xlabel('Hour')
    ax4.set_ylabel('Price ($/kWh)')
    ax4.set_title('Real-Time Electricity Price')
    ax4.grid(True, alpha=0.3)
    
    # 5. Load vs Renewable
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(loads_array, label='Load Demand', color='red', linewidth=2)
    ax5.plot(renewables_array, label='Renewable Generation', color='green', linewidth=2)
    ax5.fill_between(hours, 0, renewables_array, alpha=0.3, color='green')
    ax5.set_xlabel('Hour')
    ax5.set_ylabel('Power (kW)')
    ax5.set_title('Load Demand vs Renewable Generation')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Carbon Intensity
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(carbon_intensities_array, color='brown', linewidth=2, marker='s', markersize=4)
    ax6.set_xlabel('Hour')
    ax6.set_ylabel('Carbon Intensity (normalized)')
    ax6.set_title('Grid Carbon Intensity')
    ax6.grid(True, alpha=0.3)
    
    # 7. Rewards and Costs
    ax7 = fig.add_subplot(gs[3, 0])
    ax7_twin = ax7.twinx()
    line1 = ax7.plot(rewards_array, label='Reward', color='blue', linewidth=2)
    line2 = ax7_twin.plot(costs_array, label='Cost', color='red', linewidth=2)
    ax7.set_xlabel('Hour')
    ax7.set_ylabel('Reward', color='blue')
    ax7_twin.set_ylabel('Cost ($)', color='red')
    ax7.set_title('Reward and Operational Cost')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax7.legend(lines, labels, loc='upper left')
    ax7.grid(True, alpha=0.3)
    
    # 8. Uncertainty and Degradation
    ax8 = fig.add_subplot(gs[3, 1])
    ax8_twin = ax8.twinx()
    line1 = ax8.plot(uncertainties_array, label='Uncertainty U', color='purple', linewidth=2)
    line2 = ax8_twin.plot(degradations_array, label='Degradation D', color='orange', linewidth=2)
    ax8.set_xlabel('Hour')
    ax8.set_ylabel('Uncertainty U', color='purple')
    ax8_twin.set_ylabel('Degradation D', color='orange')
    ax8.set_title('Uncertainty Signal and Battery Degradation')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax8.legend(lines, labels, loc='upper left')
    ax8.grid(True, alpha=0.3)
    
    plt.suptitle('R-MO-SAC Smart Energy System Evaluation', fontsize=16, y=0.995)
    
    if save_path:
        plot_file = f"{save_path}/evaluation_results.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"Evaluation plots saved: {plot_file}")
    else:
        plt.show()
    
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate R-MO-SAC Agent')
    parser.add_argument('--model-path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--episodes', type=int, default=5, help='Number of evaluation episodes')
    parser.add_argument('--max-steps', type=int, default=24, help='Max steps per episode')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device')
    parser.add_argument('--plot-dir', type=str, default='./evaluation_plots', help='Plot directory')
    parser.add_argument('--no-save', action='store_true', help='Do not save plots')
    parser.add_argument(
        '--fixed-episodes',
        action='store_true',
        help='Disable random data window and random SOC; always replay from dataset row 0.',
    )

    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
        save_plots=not args.no_save,
        plot_dir=args.plot_dir,
        randomize_episodes=not args.fixed_episodes,
    )
