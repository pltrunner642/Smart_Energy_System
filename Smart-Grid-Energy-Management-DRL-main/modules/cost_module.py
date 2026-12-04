"""
Module 2: Cost-Aware Optimization Module

Integrates operational electricity cost into the reward signal for R-MO-SAC.

This module supports Module 1 (R-MO-SAC) by:
- Computing economic costs that feed into the reward signal r
- Encouraging cost-effective energy management decisions
- Enabling the agent to learn price-responsive behavior

Responsibilities:
- Compute operational electricity cost based on:
    • Grid import/export
    • Real-time electricity price (dynamic pricing)
- Encourage:
    • Grid usage when prices are low
    • Battery charging during low-price periods
    • Battery discharge and renewable usage during high-price periods
- Penalize excessive grid dependence
"""

import numpy as np
from typing import Tuple


class CostModule:
    """
    Cost-aware optimization module
    
    Manages electricity pricing and cost computation for smart energy systems.
    This module integrates with R-MO-SAC (Module 1) by providing cost signals
    that influence the reward function, enabling the agent to learn economically
    optimal energy management strategies.
    """
    
    def __init__(
        self,
        import_price_multiplier: float = 1.0,
        export_price_multiplier: float = 0.7,  # Feed-in tariff (typically lower than import price)
        grid_dependence_penalty: float = 0.1,
        export_penalty_coeff: float = 0.05,
    ):
        """
        Initialize cost module
        
        Args:
            import_price_multiplier: Multiplier for grid import price
            export_price_multiplier: Multiplier for grid export (feed-in tariff)
            grid_dependence_penalty: Penalty weight for excessive grid usage
            export_penalty_coeff: Additional penalty coefficient for large
                grid exports. This prevents the agent from exploiting
                unrealistic infinite profit from exporting to the grid.
        """
        self.import_price_multiplier = import_price_multiplier
        self.export_price_multiplier = export_price_multiplier
        self.grid_dependence_penalty = grid_dependence_penalty
        self.export_penalty_coeff = export_penalty_coeff
    
    def compute_cost(
        self,
        grid_power: float,
        price: float,
        renewable_available: float,
        load_demand: float
    ) -> Tuple[float, dict]:
        """
        Compute operational electricity cost
        
        This method decomposes the total cost into:
        1. Grid energy cost component (import/export)
        2. Renewable utilization consideration
        3. Grid dependence penalty
        
        Economic reasoning:
        - When grid_power > 0: We import from grid (cost)
        - When grid_power < 0: We export to grid (revenue, but at lower feed-in tariff)
        - Dynamic pricing: Price varies with time, encouraging price-responsive behavior
        - Grid dependence penalty: Discourages unnecessary grid usage when renewable is available
        
        Args:
            grid_power: Grid power (positive = import, negative = export) in kW
            price: Real-time electricity price ($/kWh) - dynamic pricing signal
            renewable_available: Available renewable generation (kW)
            load_demand: Load demand (kW)
        
        Returns:
            Tuple of (total_cost, cost_breakdown_dict)
            - total_cost: Total operational cost (positive = cost, negative = net revenue)
            - cost_breakdown: Dictionary with cost components for analysis
        """
        # ========== GRID ENERGY COST COMPONENT ==========
        # Component 1: Direct grid import/export cost
        # This is the primary economic signal for R-MO-SAC learning
        
        if grid_power > 0:
            # Importing from grid (cost)
            # Economic reasoning: We pay the real-time price for imported energy
            # Dynamic pricing: Higher prices during peak hours encourage battery discharge
            import_cost = grid_power * price * self.import_price_multiplier
            export_revenue = 0.0
        else:
            # Exporting to grid (revenue)
            # Economic reasoning: Feed-in tariff is typically lower than import price
            # This encourages self-consumption over export
            import_cost = 0.0
            export_revenue = abs(grid_power) * price * self.export_price_multiplier
        
        # Net grid cost: positive = cost, negative = net revenue
        net_grid_cost = import_cost - export_revenue
        
        # ========== RENEWABLE UTILIZATION CONSIDERATION ==========
        # Component 2: Penalty for not utilizing available renewable energy
        # This encourages renewable energy utilization over grid dependence
        
        # Calculate renewable utilization ratio
        # If renewable_available >= load_demand, we can fully satisfy demand with renewable
        renewable_utilization_ratio = min(1.0, renewable_available / max(load_demand, 0.1))
        
        # ========== GRID DEPENDENCE PENALTY ==========
        # Component 3: Penalty for excessive grid dependence when renewable is available
        # This supports the multi-objective optimization by discouraging grid usage
        # when clean renewable energy is available
        
        if grid_power > 0 and renewable_available > 0.1:
            # We're importing from grid when renewable energy is available
            # Penalty increases with:
            # 1. Amount of grid power used (grid_dependence ratio)
            # 2. Unused renewable capacity (1 - renewable_utilization_ratio)
            
            grid_dependence_ratio = abs(grid_power) / max(load_demand, 0.1)
            unused_renewable_factor = 1.0 - renewable_utilization_ratio
            
            # Penalty: higher when we use more grid power and have more unused renewable
            dependence_penalty = (
                self.grid_dependence_penalty * 
                grid_dependence_ratio * 
                unused_renewable_factor
            )
        else:
            # No penalty if:
            # - We're exporting (grid_power < 0) - this is good
            # - No renewable available (renewable_available <= 0.1) - grid is necessary
            dependence_penalty = 0.0
        
        # ========== EXPORT PENALTY (STEP 3) ==========
        # Penalize excessive grid export to avoid reward hacking where the
        # agent tries to generate unbounded revenue by exporting large
        # amounts of power to the grid.
        #
        # export_power is positive when grid_power < 0 (export).
        export_power = max(0.0, -grid_power)
        export_penalty = self.export_penalty_coeff * export_power
        
        # ========== TOTAL OPERATIONAL COST ==========
        # Final cost: sum of grid cost, dependence penalty, and export penalty.
        # This total cost feeds into the R-MO-SAC reward signal.
        total_cost = net_grid_cost + dependence_penalty + export_penalty
        
        # ========== COST BREAKDOWN FOR ANALYSIS ==========
        # Decomposed cost components for debugging and analysis
        # This helps understand the agent's decision-making process
        cost_breakdown = {
            'import_cost': import_cost,              # Direct cost of importing from grid
            'export_revenue': export_revenue,        # Revenue from exporting to grid
            'net_grid_cost': net_grid_cost,          # Net cost from grid transactions
            'dependence_penalty': dependence_penalty,  # Penalty for grid dependence
            'export_penalty': export_penalty,          # Additional penalty for large export
            'total_cost': total_cost,                # Total operational cost
            'renewable_utilization': renewable_utilization_ratio  # How much renewable is used
        }
        
        return total_cost, cost_breakdown
    
    def compute_reward_component(
        self,
        grid_power: float,
        price: float,
        renewable_available: float,
        load_demand: float
    ) -> float:
        """
        Compute cost-based reward component for R-MO-SAC
        
        This method converts cost to reward for integration with Module 1 (R-MO-SAC).
        The reward signal r in R-MO-SAC includes this cost component.
        
        Reward formulation: reward = -cost
        - Lower cost → higher reward
        - This encourages the agent to minimize operational costs
        
        Args:
            grid_power: Grid power (positive = import, negative = export) in kW
            price: Real-time electricity price ($/kWh)
            renewable_available: Available renewable generation (kW)
            load_demand: Load demand (kW)
        
        Returns:
            Reward component from cost optimization
            (negative cost, so higher reward = lower cost)
        """
        cost, _ = self.compute_cost(grid_power, price, renewable_available, load_demand)
        return -cost  # Negative cost is reward (we maximize reward = minimize cost)
