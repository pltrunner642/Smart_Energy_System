"""
Replay Buffer for R-MO-SAC

Stores transitions: (s, a, r, D, U, s_next)
where:
- s: state
- a: action
- r: immediate economic reward
- D: battery degradation
- U: uncertainty signal
- s_next: next state
"""

import numpy as np
from typing import Tuple, Optional
from collections import namedtuple

Transition = namedtuple('Transition', ['state', 'action', 'reward', 'degradation', 'uncertainty', 'next_state', 'done'])


class ReplayBuffer:
    """
    Replay buffer storing transitions with degradation and uncertainty signals
    """
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
            state_dim: Dimension of state space
            action_dim: Dimension of action space
        """
        self.capacity = capacity
        self.size = 0
        self.ptr = 0
        
        # Pre-allocate arrays for efficiency
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.degradations = np.zeros(capacity, dtype=np.float32)
        self.uncertainties = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
    
    def store(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        degradation: float,
        uncertainty: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Store a transition in the buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Economic reward r
            degradation: Battery degradation D
            uncertainty: Uncertainty signal U
            next_state: Next state
            done: Terminal flag
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.degradations[self.ptr] = degradation
        self.uncertainties[self.ptr] = uncertainty
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a batch of transitions
        
        Returns:
            Tuple of (states, actions, rewards, degradations, uncertainties, next_states, dones)
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.degradations[indices],
            self.uncertainties[indices],
            self.next_states[indices],
            self.dones[indices]
        )
    
    def __len__(self) -> int:
        """Return current size of buffer"""
        return self.size
