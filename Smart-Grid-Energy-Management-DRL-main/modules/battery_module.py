"""
Module 4: Battery Health & Lifespan Module

Computes battery degradation D based on:
- Depth of discharge (DOD)
- Charge/discharge rate (C-rate)
- Frequent cycling

This degradation penalty ensures long-term battery lifespan
dominates short-term profit optimization.
"""

import numpy as np
from typing import Tuple


class BatteryHealthModule:
    """
    Battery health management module
    
    Computes degradation D that penalizes:
    - Deep discharges
    - High charge/discharge rates
    - Frequent cycling
    """
    
    def __init__(
        self,
        max_capacity: float = 100.0,  # kWh
        max_power: float = 50.0,  # kW
        max_cycles: float = 5000.0,  # Expected lifetime cycles
        dod_weight: float = 1.0,
        c_rate_weight: float = 0.5,
        cycle_weight: float = 0.3
    ):
        """
        Initialize battery health module
        
        Args:
            max_capacity: Maximum battery capacity (kWh)
            max_power: Maximum power rating (kW)
            max_cycles: Expected lifetime cycles
            dod_weight: Weight for depth of discharge penalty
            c_rate_weight: Weight for C-rate penalty
            cycle_weight: Weight for cycling penalty
        """
        self.max_capacity = max_capacity
        self.max_power = max_power
        self.max_cycles = max_cycles
        self.dod_weight = dod_weight
        self.c_rate_weight = c_rate_weight
        self.cycle_weight = cycle_weight
        
        # Track previous SOC for cycling detection
        self.prev_soc = None
        self.cycle_count = 0.0
    
    def compute_degradation(
        self,
        soc: float,
        action: float,
        prev_soc: float = None
    ) -> float:
        """
        Compute battery degradation D
        
        Degradation is computed based on:
        1. Depth of Discharge (DOD): Penalize deep discharges
        2. C-rate: Penalize high charge/discharge rates
        3. Cycling: Penalize frequent charge/discharge cycles
        
        Args:
            soc: Current state of charge (normalized [0, 1])
            action: Normalized action [-1, 1] representing battery power
            prev_soc: Previous SOC for cycle detection (optional)
        
        Returns:
            Degradation value D (non-negative, higher = worse)
        """
        # Convert action to power (kW)
        power = action * self.max_power
        
        # 1. Depth of Discharge (DOD) penalty
        # Lower SOC = higher DOD = more degradation
        # DOD = 1 - SOC
        dod = 1.0 - soc
        dod_penalty = self.dod_weight * (dod ** 2)  # Quadratic penalty
        
        # 2. C-rate penalty
        # C-rate = power / capacity (per hour)
        # Higher C-rates cause more degradation
        c_rate = abs(power) / self.max_capacity if self.max_capacity > 0 else 0.0
        c_rate_penalty = self.c_rate_weight * (c_rate ** 2)
        
        # 3. Cycling penalty
        # Detect charge/discharge direction changes
        cycle_penalty = 0.0
        if prev_soc is not None and self.prev_soc is not None:
            # Detect direction change
            prev_direction = 1.0 if self.prev_soc < prev_soc else -1.0
            current_direction = 1.0 if prev_soc < soc else -1.0
            
            if prev_direction != current_direction and abs(soc - prev_soc) > 0.05:
                # Direction changed significantly = cycle
                self.cycle_count += 0.5  # Half cycle
                cycle_penalty = self.cycle_weight * (self.cycle_count / self.max_cycles)
        
        # Total degradation
        D = dod_penalty + c_rate_penalty + cycle_penalty
        
        # Store current SOC for next step
        self.prev_soc = soc
        
        return D
    
    def reset(self, initial_soc: float = 0.5):
        """Reset module state"""
        self.prev_soc = initial_soc
        self.cycle_count = 0.0
    
    def get_health_metrics(self) -> dict:
        """Get current battery health metrics"""
        return {
            'cycle_count': self.cycle_count,
            'health_remaining': max(0.0, 1.0 - self.cycle_count / self.max_cycles)
        }
