"""
Smart Energy System Environment for R-MO-SAC

This environment simulates a smart energy system with:
- Grid connection (import/export)
- Battery storage
- Renewable generation (solar/wind)
- Time-varying electricity prices
- Carbon intensity signals
- Load demand

State space: [SOC, load, renewable, price, carbon_intensity, hour_of_day]
Action space: Continuous battery power (charge/discharge rate)
Reward: Economic reward r
Uncertainty: U signal for risk-aware learning

This version is **dataset-driven**: instead of generating random
profiles, it steps sequentially through a time-series Excel file
(e.g. `CIP_mini_dataset.xlsx`) and uses each row as the exogenous
inputs at timestep t. The agent still learns purely from rewards.
"""

import os
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class SmartEnergyEnv(gym.Env):
    """
    Smart Energy System Environment
    
    Returns (s_next, r, U) as required by R-MO-SAC algorithm.
    
    Dataset-driven RL:
    - The Excel time-series provides *only* state inputs (load, renewables,
      price, carbon, timestamp).
    - Actions are still chosen by the R-MO-SAC agent.
    - Rewards are computed exactly as before from grid/battery dynamics.
    """
    
    def __init__(
        self,
        max_battery_capacity: float = 13.5,  # kWh
        max_power: float = 5.0,  # kW
        initial_soc: float = 0.5,
        episode_length: int = 24,  # Max steps per episode (will be clipped to dataset length)
        seed: int = None,
        data_path: str = "time_series.xlsx",
    ):
        super().__init__()
        
        self.max_battery_capacity = max_battery_capacity
        self.max_power = max_power
        self.initial_soc = initial_soc
        self.episode_length = episode_length

        # Physical / numerical limits for stability
        # ------------------------------------------------------------------
        # Maximum grid import/export power (kW) to avoid unbounded profits
        # and unrealistic flows in a microgrid-scale system.
        self.P_GRID_MAX = 20.0

        # Reward normalization factor. Base economic reward from the
        # environment is divided by this value to keep reward magnitudes
        # in a numerically stable range for RL.
        self.REWARD_SCALE = 50.0
        
        # --- Load and prepare dataset (STEP 1) ---
        # Expected logical fields (column names are auto-detected in a flexible way):
        # - timestamp (for time-of-day)
        # - load demand
        # - renewable generation (one or more columns, e.g. solar, wind)
        # - electricity price
        # - carbon intensity (optional, derived if missing)
        self._load_dataset(data_path)
        
        # Clip episode length to dataset length to avoid index errors.
        # NOTE: For "full pass" episodes, set train.py's --max-steps to len(self.data).
        self.episode_length = min(self.episode_length, len(self.data))
        
        # State: [SOC (normalized), load (normalized), renewable (normalized),
        #         price (normalized), carbon_intensity (0-1), hour_of_day (0-1)]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            dtype=np.float32,
        )
        
        # Action: Battery power (normalized to [-1, 1] representing [-max_power, max_power])
        # Positive = discharge, Negative = charge
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )
        
        self.rng = np.random.default_rng(seed)
        # First row of the dataset used for the current episode (varies when options randomize).
        self.episode_data_start: int = 0
        self._episode_horizon: int = self.episode_length
        self.reset()
    
    # ------------------------------------------------------------------
    # Dataset loading and feature extraction
    # ------------------------------------------------------------------
    def _load_dataset(self, data_path: str) -> None:
        """
        Load Excel time-series dataset and derive useful series.
        
        - Ensures data is sorted by time when a timestamp-like column exists.
        - Resets index so timestep t corresponds to row t.
        - Stores normalized scaling factors for load / renewable / price.
        """
        # Resolve path relative to this file for robustness
        base_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_dir, data_path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(
                f"Dataset file not found at '{full_path}'. "
                "Please ensure the Excel file is in the project folder "
                "or update SmartEnergyEnv(data_path=...)."
            )
        
        print(f"Loading dataset from {full_path}...")
        try:
            if full_path.endswith('.csv'):
                data = pd.read_csv(full_path)
            else:
                # Try loading with openpyxl explicitly
                data = pd.read_excel(full_path, engine='openpyxl')
            print(f"Dataset loaded. Shape: {data.shape}")
        except Exception as e:
            print(f"Error loading '{full_path}': {e}")
            # Try CSV fallback if Excel failed
            csv_path = full_path.replace('.xlsx', '.csv')
            if os.path.exists(csv_path):
                print(f"Trying fallback CSV: {csv_path}")
                try:
                    data = pd.read_csv(csv_path)
                    print(f"CSV Loaded. Shape: {data.shape}")
                except Exception as e2:
                    print(f"CSV Fallback failed: {e2}")
                    print("WARNING: Falling back to SYNTHETIC data.")
                    dates = pd.date_range(start="2024-01-01", periods=24, freq="h")
                    data = pd.DataFrame({
                        "timestamp": dates,
                        "load": np.random.uniform(20, 40, size=24), 
                        "renewable": np.random.uniform(0, 30, size=24),
                        "price": np.random.uniform(0.1, 0.3, size=24),
                        "carbon_intensity": np.random.uniform(0.2, 0.8, size=24)
                    })
            else:
                print("WARNING: Falling back to SYNTHETIC data.")
                dates = pd.date_range(start="2024-01-01", periods=24, freq="h")
                data = pd.DataFrame({
                    "timestamp": dates,
                    "load": np.random.uniform(20, 60, size=24), 
                    "renewable": np.random.uniform(0, 40, size=24),
                    "price": np.random.uniform(0.1, 0.3, size=24),
                    "carbon_intensity": np.random.uniform(0.2, 0.8, size=24)
                })
        
        # Standardize column access via lower-cased lookup
        cols_lower = {str(c).lower(): c for c in data.columns}
        
        def pick_column(*candidates):
            for name in candidates:
                if name in cols_lower:
                    return cols_lower[name]
            return None
        
        # Try to find a timestamp column for sorting and hour-of-day
        self.col_time = pick_column("timestamp", "time", "datetime", "date", "datetime_utc")
        
        if self.col_time is not None:
            # Parse and sort by time
            data[self.col_time] = pd.to_datetime(data[self.col_time], errors="coerce")
            data = data.sort_values(self.col_time)
            print("Sorted by time.")
        
        # Reset index after sorting so row index == timestep
        data.reset_index(drop=True, inplace=True)
        
        # Create a numeric view of the data (object -> numeric where possible)
        # Fixed robust conversion for recent pandas versions
        numeric_data = data.copy()
        for col in numeric_data.columns:
            numeric_data[col] = pd.to_numeric(numeric_data[col], errors='coerce')
        
        # Map dataset columns (STEP 2)
        self.col_load = pick_column("load", "demand", "load_demand")
        self.col_price = pick_column("price", "electricity_price", "tariff")
        self.col_carbon = pick_column("carbon_intensity", "co2_intensity", "co2", "carbon")
        
        # Renewable can be a combination of several sources (solar, wind, irradiance, etc.)
        renewable_candidates = ["solar", "pv", "wind", "irradiance", "renewable"]
        renewable_cols = []
        for lc, original in cols_lower.items():
            if any(rc in lc for rc in renewable_candidates):
                renewable_cols.append(original)
        self.renewable_cols = renewable_cols
        
        # ------------------------------------------------------------------
        # Fallback mapping for generic time-series datasets
        # ------------------------------------------------------------------
        # If we could not infer semantic columns by name (as with CIP_mini_dataset),
        # fall back to using the first numeric columns as:
        #   - load:      first numeric feature column
        #   - price:     second numeric feature column (if available)
        #   - renewable: sum of the remaining numeric feature columns
        # This still ensures the environment is purely dataset-driven.
        if self.col_load is None or self.col_price is None or not self.renewable_cols:
            # Consider columns numeric if they have at least one non-NaN numeric entry
            numeric_cols = [
                c for c in numeric_data.columns
                if not numeric_data[c].dropna().empty
            ]
            # Drop obvious index-like columns
            numeric_cols = [
                c for c in numeric_cols if not c.lower().startswith("unnamed")
            ]
            
            if len(numeric_cols) == 0:
                raise ValueError(
                    "Dataset does not contain any numeric columns to use "
                    "for load/renewable/price."
                )
            
            if self.col_load is None:
                self.col_load = numeric_cols[0]
            if self.col_price is None:
                # Use a different column for price if possible
                self.col_price = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]
            if not self.renewable_cols:
                # All remaining numeric columns are treated as renewable-related signals
                self.renewable_cols = [
                    c for c in numeric_cols if c not in {self.col_load, self.col_price}
                ] or [self.col_load]
        
        # Cache dataframe and series
        self.data = data
        self.load_series = np.nan_to_num(numeric_data[self.col_load].to_numpy(dtype=float))
        self.renewable_series = np.nan_to_num(
            numeric_data[self.renewable_cols].sum(axis=1).to_numpy(dtype=float)
        )

        # ---------------- PRICE SCALING & CLIPPING (STEP 1) ----------------
        # Dataset prices may be in large units (e.g., ₹/MWh) or raw sensor
        # values. We convert to a realistic retail $/kWh scale and clip.
        # Example: raw_value ≈ 500–5000  →  0.5–5.0 $/kWh after /1000,
        # then clipped into [0.05, 0.50].
        raw_price_series = np.nan_to_num(numeric_data[self.col_price].to_numpy(dtype=float))
        scaled_price = raw_price_series / 1000.0  # Unit conversion to ~$ / kWh
        scaled_price = np.clip(scaled_price, 0.05, 0.50)
        self.price_series = scaled_price
        
        if self.col_carbon is not None:
            self.carbon_series = np.nan_to_num(
                numeric_data[self.col_carbon].to_numpy(dtype=float)
            )
        else:
            # Derive a proxy carbon intensity inversely proportional to renewables
            # Higher renewable share -> lower carbon intensity.
            max_renewable = max(self.renewable_series.max(), 1.0)
            renewable_frac = self.renewable_series / max_renewable
            self.carbon_series = np.clip(1.0 - 0.7 * renewable_frac, 0.1, 1.0)
        
        # Scaling factors for normalization (avoid division by zero)
        self.load_scale = max(self.load_series.max(), 1.0)
        self.renewable_scale = max(self.renewable_series.max(), 1.0)
        self.price_scale = max(self.price_series.max(), 1e-3)
    
    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment to initial state (STEP 3).

        Default: episode begins at dataset row 0 with ``initial_soc``.

        ``options`` (Gymnasium-style) for evaluation diversity:

        - ``randomize_start`` (bool): sample ``episode_data_start`` so each episode
          uses a different contiguous window of length ``episode_length`` (when data
          has enough rows).
        - ``episode_data_start`` (int): force first dataset index for this episode
          (clamped to ``[0, len(data) - episode_length]``).
        - ``randomize_initial_soc`` (bool): sample SOC in
          ``[initial_soc_low, initial_soc_high]`` (defaults 0.2–0.9).
        - ``initial_soc_low``, ``initial_soc_high`` (float): bounds when randomizing SOC.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        options = options or {}
        n = len(self.data)
        ep_len = self.episode_length  # already <= n

        if options.get("episode_data_start", None) is not None:
            max_start = max(0, n - ep_len)
            self.episode_data_start = int(
                np.clip(int(options["episode_data_start"]), 0, max_start)
            )
        elif options.get("randomize_start", False):
            # Uniform random valid window so a full ep_len segment fits (or remainder at tail).
            hi = max(1, n - ep_len + 1)
            self.episode_data_start = int(self.rng.integers(0, hi))
        else:
            self.episode_data_start = 0

        self._episode_horizon = int(min(ep_len, n - self.episode_data_start))
        if self._episode_horizon < 1:
            self._episode_horizon = 1

        if options.get("randomize_initial_soc", False):
            lo = float(options.get("initial_soc_low", 0.2))
            hi_soc = float(options.get("initial_soc_high", 0.9))
            if hi_soc < lo:
                lo, hi_soc = hi_soc, lo
            lo = float(np.clip(lo, 0.0, 1.0))
            hi_soc = float(np.clip(hi_soc, 0.0, 1.0))
            if hi_soc <= lo:
                self.soc = float(lo)
            else:
                self.soc = float(self.rng.uniform(lo, hi_soc))
        else:
            self.soc = float(self.initial_soc)

        self.current_step = 0  # In-episode step index (0 .. horizon-1)
        obs = self._get_observation()
        info = {
            "episode_data_start": self.episode_data_start,
            "episode_horizon": self._episode_horizon,
        }
        return obs, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation from dataset row (STEP 2)."""
        t = int(self.episode_data_start) + int(self.current_step)
        t = max(0, min(t, len(self.data) - 1))
        
        # Load dataset-driven values (apply defensive NaN/inf handling)
        load = float(self.load_series[t])  # kW (interpreted at microgrid scale)
        renewable = float(self.renewable_series[t])  # kW
        price = float(self.price_series[t])  # $/kWh (already scaled & clipped)
        carbon_intensity = float(self.carbon_series[t])  # already ~[0,1]

        # Defensive checks against NaN/inf from dataset
        if not np.isfinite(load):
            load = 0.0
        if not np.isfinite(renewable):
            renewable = 0.0
        if not np.isfinite(price):
            price = 0.1
        if not np.isfinite(carbon_intensity):
            carbon_intensity = 0.5
        
        # Time-of-day from timestamp if available; otherwise from index
        if self.col_time is not None and not self.data.empty:
            ts = self.data.at[t, self.col_time]
            # Handle any non-parsed entries robustly
            if not isinstance(ts, pd.Timestamp):
                try:
                    ts = pd.to_datetime(ts)
                except Exception:
                    ts = None
            if ts is not None and not pd.isna(ts):
                hour = int(ts.hour)
            else:
                hour = int(t % 24)
        else:
            hour = int(t % 24)
        hour_normalized = hour / 24.0
        
        # Normalize numeric inputs to [0, 1] ranges
        load_norm = np.clip(load / self.load_scale, 0.0, 1.0)
        renewable_norm = np.clip(renewable / self.renewable_scale, 0.0, 1.0)
        price_norm = np.clip(price / self.price_scale, 0.0, 1.0)
        carbon_norm = np.clip(carbon_intensity, 0.0, 1.0)
        
        return np.array(
            [
                float(self.soc),
                load_norm,
                renewable_norm,
                price_norm,
                carbon_norm,
                hour_normalized,
            ],
            dtype=np.float32,
        )
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment (STEP 4).
        
        Dataset-driven dynamics:
        - Uses current dataset row t to read load, renewables, price, carbon.
        - Applies agent action to battery and grid.
        - Computes economic reward and uncertainty exactly as before,
          but using time-series data instead of random profiles.
        """
        t_abs = int(self.episode_data_start) + int(self.current_step)
        if self.current_step >= self._episode_horizon or t_abs >= len(self.data):
            # Safety: if called beyond the dataset/episode, keep returning terminal states.
            obs = self._get_observation()
            return obs, 0.0, False, True, {
                "uncertainty": 0.0,
                "grid_power": 0.0,
                "battery_power": 0.0,
                "soc": float(self.soc),
                "price": 0.0,
                "carbon_intensity": 0.0,
                "load": 0.0,
                "renewable": 0.0,
            }
        
        # Convert action to battery power (kW)
        # Action is normalized [-1, 1], map to [-max_power, max_power]
        battery_power = float(action[0])
        if not np.isfinite(battery_power):
            battery_power = 0.0
        battery_power = np.clip(battery_power, -1.0, 1.0) * self.max_power
        
        # --- Dataset-driven exogenous inputs ---
        # Note: price_series is already scaled to realistic $/kWh.
        load = float(self.load_series[t_abs])  # kW (interpreted at microgrid scale)
        renewable = float(self.renewable_series[t_abs])  # kW
        price = float(self.price_series[t_abs])  # $/kWh
        carbon_intensity = float(self.carbon_series[t_abs])  # ~[0,1]

        # Defensive checks against NaN/inf from dataset
        if not np.isfinite(load):
            load = 0.0
        if not np.isfinite(renewable):
            renewable = 0.0
        if not np.isfinite(price):
            price = 0.1
        if not np.isfinite(carbon_intensity):
            carbon_intensity = 0.5
        
        # Calculate net demand
        net_demand = load - renewable
        
        # Battery dynamics
        # Positive battery_power = discharge (supply power)
        # Negative battery_power = charge (consume power)
        
        # Update SOC
        # Energy change = -battery_power * dt (dt = 1 hour)
        # SOC change = -battery_power / max_capacity
        soc_change = -battery_power / self.max_battery_capacity
        new_soc = self.soc + soc_change
        
        # Enforce SOC bounds
        new_soc = float(np.clip(new_soc, 0.0, 1.0))
        
        # Calculate actual battery power (may be limited by SOC bounds)
        actual_soc_change = new_soc - self.soc
        actual_battery_power = -actual_soc_change * self.max_battery_capacity
        
        # Grid power needed
        grid_power = net_demand - actual_battery_power

        # HARD CONSTRAINT ON GRID POWER (STEP 2)
        # Prevent unbounded grid import/export by clipping to a realistic
        # microgrid power limit. This avoids infinite-profit/export
        # exploitation and keeps rewards numerically stable.
        grid_power = float(np.clip(grid_power, -self.P_GRID_MAX, self.P_GRID_MAX))
        
        # Calculate economic reward
        # Positive grid_power = import (cost), Negative = export (revenue)
        if grid_power > 0:
            # Importing from grid (cost)
            grid_cost = grid_power * price
        else:
            # Exporting to grid (revenue at lower rate)
            export_price = price * 0.7  # Feed-in tariff is lower
            grid_cost = grid_power * export_price  # Negative (revenue)
        
        # Base reward is negative cost (we want to minimize cost)
        reward = -grid_cost
        
        # Compute uncertainty signal U
        # U represents prediction uncertainty/risk
        # Higher when renewable/load are volatile, price is uncertain
        window_start = max(0, t_abs - 2)
        window_end = t_abs + 1
        ren_window = self.renewable_series[window_start:window_end]
        load_window = self.load_series[window_start:window_end]
        
        renewable_variance = float(np.var(ren_window)) if ren_window.size > 0 else 0.1
        load_variance = float(np.var(load_window)) if load_window.size > 0 else 0.1
        price_mean = float(self.price_series.mean()) if self.price_series.size > 0 else 1e-3
        price_volatility = float(abs(price - price_mean) / max(price_mean, 1e-6))
        
        U = 0.5 * (renewable_variance / max(self.renewable_scale, 1.0)) \
            + 0.3 * (load_variance / max(self.load_scale, 1.0)) \
            + 0.2 * price_volatility
        U = float(np.clip(U, 0.0, 1.0))

        # ---------------- REWARD NORMALIZATION (STEP 4) ----------------
        # Normalize the base economic reward to keep magnitudes in a
        # range that is numerically friendly for RL (e.g., -2 to +1
        # instead of -200 to +100). Additional cost/carbon components
        # are added in train.py on top of this normalized base reward.
        reward = float(reward) / self.REWARD_SCALE
        
        # Update state
        self.soc = new_soc
        self.current_step += 1
        
        # Check termination
        terminated = False  # No special terminal condition other than time
        truncated = self.current_step >= self._episode_horizon
        
        # Info dictionary with uncertainty and metrics
        info = {
            "uncertainty": U,  # Used by R-MO-SAC (Module 1)
            "grid_power": float(grid_power),
            "battery_power": float(actual_battery_power),
            "soc": float(self.soc),  # Internal SOC (not from dataset)
            "price": float(price),
            "carbon_intensity": float(carbon_intensity),
            "load": float(load),
            "renewable": float(renewable),
        }
        
        next_obs = self._get_observation()
        return next_obs, float(reward), terminated, truncated, info
    
    def render(self):
        """Optional rendering"""
        pass
