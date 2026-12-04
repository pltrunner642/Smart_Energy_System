"""
Module 3: Renewable & Carbon-Aware Module

Maximizes renewable energy utilization and reduces reliance on
carbon-intensive grid power.

Responsibilities:
- Maximize renewable energy utilization
- Reduce reliance on carbon-intensive grid power
- Introduce carbon intensity signal C into environment
- Penalize grid usage proportionally to carbon intensity
- Encourage:
    • Direct renewable consumption
    • Renewable-to-battery charging
"""

import numpy as np
from typing import Tuple


class CarbonModule:
    """
    Renewable and carbon-aware decision module
    
    Manages environmental objectives and carbon penalties
    """
    
    def __init__(
        self,
        carbon_penalty_weight: float = 0.5,
        renewable_reward_weight: float = 0.3,
        max_carbon_intensity: float = 1.0  # kg CO2 per kWh
    ):
        """
        Initialize carbon module
        
        Args:
            carbon_penalty_weight: Weight for carbon penalty
            renewable_reward_weight: Weight for renewable utilization reward
            max_carbon_intensity: Maximum carbon intensity for normalization
        """
        self.carbon_penalty_weight = carbon_penalty_weight
        self.renewable_reward_weight = renewable_reward_weight
        self.max_carbon_intensity = max_carbon_intensity
    
    def compute_carbon_penalty(
        self,
        grid_power: float,
        carbon_intensity: float,
        renewable_available: float,
        renewable_used: float
    ) -> Tuple[float, dict]:
        """
        Compute carbon penalty and renewable reward
        
        Args:
            grid_power: Grid power (positive = import, negative = export) in kW
            carbon_intensity: Carbon intensity of grid (normalized [0, 1])
            renewable_available: Available renewable generation (kW)
            renewable_used: Actual renewable generation used (kW)
        
        Returns:
            Tuple of (net_environmental_penalty, breakdown_dict)
        """
        # Carbon penalty: penalize grid import proportional to carbon intensity
        if grid_power > 0:
            # Importing from grid
            carbon_penalty = (
                self.carbon_penalty_weight *
                grid_power *
                carbon_intensity *
                self.max_carbon_intensity
            )
        else:
            # Exporting to grid (no carbon penalty)
            carbon_penalty = 0.0
        
        # Renewable utilization reward
        # Reward for using available renewable energy
        if renewable_available > 0.1:
            renewable_utilization = renewable_used / renewable_available
            renewable_reward = (
                self.renewable_reward_weight *
                renewable_utilization *
                renewable_available / 100.0  # Normalize
            )
        else:
            renewable_reward = 0.0
        
        # Net environmental impact (penalty - reward, so higher = worse)
        net_penalty = carbon_penalty - renewable_reward
        
        # Breakdown for analysis
        breakdown = {
            'carbon_penalty': carbon_penalty,
            'renewable_reward': renewable_reward,
            'net_environmental_penalty': net_penalty,
            'renewable_utilization': renewable_used / max(renewable_available, 0.1)
        }
        
        return net_penalty, breakdown
    
    def compute_reward_component(
        self,
        grid_power: float,
        carbon_intensity: float,
        renewable_available: float,
        renewable_used: float
    ) -> float:
        """
        Compute environmental reward component
        
        Returns:
            Reward component from environmental objectives
            (negative penalty = reward)
        """
        penalty, _ = self.compute_carbon_penalty(
            grid_power, carbon_intensity, renewable_available, renewable_used
        )
        return -penalty  # Negative penalty is reward
