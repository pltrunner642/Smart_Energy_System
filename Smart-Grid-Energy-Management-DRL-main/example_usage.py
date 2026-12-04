"""
Example Usage Script

Quick demonstration of how to use the R-MO-SAC system.
"""

import os
import numpy as np
from env import SmartEnergyEnv
from sac_agent import RMOSAC
from modules.cost_module import CostModule
from modules.carbon_module import CarbonModule
from modules.battery_module import BatteryHealthModule

def quick_test():
    """Quick test to verify all components work"""
    print("Testing R-MO-SAC Components...")
    print("=" * 60)
    
    # Test Environment (uses CIP_mini_dataset.xlsx if present, else time_series.xlsx)
    print("\n1. Testing Environment...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cip_path = os.path.join(base_dir, "CIP_mini_dataset.xlsx")
    data_path = "CIP_mini_dataset.xlsx" if os.path.isfile(cip_path) else "time_series.xlsx"
    env = SmartEnergyEnv(seed=42, data_path=data_path)
    state, _ = env.reset()
    print(f"   Initial state shape: {state.shape}")
    print(f"   Initial state: {state}")
    
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    print(f"   Reward: {reward:.4f}")
    print(f"   Uncertainty U: {info['uncertainty']:.4f}")
    print(f"   Grid power: {info['grid_power']:.2f} kW")
    print("   [OK] Environment works!")
    
    # Test Agent
    print("\n2. Testing R-MO-SAC Agent...")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = RMOSAC(state_dim=state_dim, action_dim=action_dim, K=3)
    action = agent.select_action(state)
    print(f"   Selected action: {action}")
    print(f"   Action shape: {action.shape}")
    print("   [OK] Agent works!")
    
    # Test Modules
    print("\n3. Testing Modules...")
    
    # Cost Module
    cost_module = CostModule()
    cost, breakdown = cost_module.compute_cost(
        grid_power=10.0, price=0.15, renewable_available=20.0, load_demand=30.0
    )
    print(f"   Cost module - Total cost: ${cost:.4f}")
    print("   [OK] Cost module works!")
    
    # Carbon Module
    carbon_module = CarbonModule()
    carbon_penalty, breakdown = carbon_module.compute_carbon_penalty(
        grid_power=10.0, carbon_intensity=0.5, renewable_available=20.0, renewable_used=15.0
    )
    print(f"   Carbon module - Penalty: {carbon_penalty:.4f}")
    print("   [OK] Carbon module works!")
    
    # Battery Module
    battery_module = BatteryHealthModule()
    degradation = battery_module.compute_degradation(
        soc=0.5, action=0.5, prev_soc=0.6
    )
    print(f"   Battery module - Degradation: {degradation:.6f}")
    print("   [OK] Battery module works!")
    
    print("\n" + "=" * 60)
    print("All components tested successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run training: python train.py --episodes 1000")
    print("2. Evaluate model: python evaluate.py --model-path ./checkpoints/final_model.pth")

if __name__ == '__main__':
    quick_test()
