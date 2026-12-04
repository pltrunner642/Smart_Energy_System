"""
Module 1: Core DRL Agent (R-MO-SAC)

Robust Multi-Objective Soft Actor-Critic (R-MO-SAC) Implementation

This is NOT standard SAC. Key differences:
1. Multiple critics (K ≥ 2) for robustness
2. Risk-aware learning using uncertainty signal U
3. Battery degradation penalty in actor loss
4. Multi-objective optimization (cost, carbon, battery health)

Algorithm follows the exact specification:
- Actor outputs Gaussian policy (mean, log-std)
- K independent critic networks
- Risk-aware target: min(q_i) - λ * q_std
- λ computed from uncertainty U and critic variance
- Actor loss includes degradation penalty D
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Tuple, List


class EnergySourceClassifier(nn.Module):
    """
    Supervised classifier for primary energy source labels.

    Input is either state only or concatenated [state, action].
    Output logits correspond to class indices:
    0=Solar, 1=Wind, 2=Battery, 3=Grid.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        include_action: bool = True
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.include_action = include_action

        input_dim = state_dim + action_dim if include_action else state_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianPolicy(nn.Module):
    """
    Gaussian Actor Policy Network (standard SAC-style squashing).

    The Gaussian is defined in pre-tanh space: mean and std parameterize
    Normal(mean, std); actions are tanh(sample). The mean head is linear
    (not tanh) so we do not double-squash the policy.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        
        # Mean and log-std heads
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
        
        # Initialize log_std to reasonable value
        self.log_std_head.weight.data.fill_(0.0)
        self.log_std_head.bias.data.fill_(-1.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Returns:
            mean: Mean of the pre-tanh Gaussian (unbounded; tanh applied in sample/evaluate)
            log_std: Log standard deviation
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        mean = self.mean_head(x)
        log_std = torch.clamp(self.log_std_head(x), min=-20, max=2)

        return mean, log_std
    
    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample action from policy
        
        Returns:
            action: Sampled action
            log_prob: Log probability of action
        """
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        
        # Sample from Gaussian
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Reparameterization trick
        
        # Apply tanh squashing
        action = torch.tanh(x_t)
        
        # Compute log probability with tanh correction
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob
    
    def evaluate(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Evaluate log probability of action given state
        
        Returns:
            log_prob: Log probability
        """
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        
        normal = torch.distributions.Normal(mean, std)
        
        # Inverse tanh
        x_t = 0.5 * torch.log((1 + action) / (1 - action + 1e-6))
        
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return log_prob


class QNetwork(nn.Module):
    """
    Critic Network (Q-function)
    
    One of K independent critic networks
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, 1)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        q_value = self.fc4(x)
        return q_value


class RMOSAC:
    """
    Robust Multi-Objective Soft Actor-Critic (R-MO-SAC) Agent
    
    Implements the exact algorithm specification:
    - K critic networks (K ≥ 2)
    - Risk-aware learning with uncertainty signal U
    - Battery degradation penalty in actor loss
    - Multi-objective optimization
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        K: int = 3,  # Number of critic networks (K ≥ 2)
        alpha: float = 0.2,  # Entropy temperature
        eta: float = 0.1,  # Battery degradation penalty weight
        k1: float = 0.5,  # Uncertainty weight
        k2: float = 0.5,  # Critic variance weight
        lam_min: float = 0.0,  # Minimum risk sensitivity
        lam_max: float = 2.0,  # Maximum risk sensitivity
        gamma: float = 0.99,  # Discount factor
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        tau: float = 0.005,  # Soft update coefficient
        device: str = 'cpu'
    ):
        """
        Initialize R-MO-SAC agent
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            K: Number of critic networks (must be ≥ 2)
            alpha: Entropy temperature parameter
            eta: Battery degradation penalty weight
            k1: Uncertainty weight for risk sensitivity
            k2: Critic variance weight for risk sensitivity
            lam_min: Minimum risk sensitivity bound
            lam_max: Maximum risk sensitivity bound
            gamma: Discount factor
            lr_actor: Actor learning rate
            lr_critic: Critic learning rate
            tau: Soft update coefficient for target networks
            device: Device ('cpu' or 'cuda')
        """
        assert K >= 2, "K must be at least 2"
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.K = K
        self.alpha = alpha
        self.eta = eta
        self.k1 = k1
        self.k2 = k2
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        
        # Actor network
        self.actor = GaussianPolicy(state_dim, action_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # K critic networks
        self.critics = nn.ModuleList([
            QNetwork(state_dim, action_dim).to(self.device)
            for _ in range(K)
        ])
        self.critic_optimizers = [
            optim.Adam(critic.parameters(), lr=lr_critic)
            for critic in self.critics
        ]
        
        # K target critic networks
        self.target_critics = nn.ModuleList([
            QNetwork(state_dim, action_dim).to(self.device)
            for _ in range(K)
        ])
        
        # Initialize target networks with same weights as critics
        for i in range(K):
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())
        
        # Set target networks to eval mode
        for target in self.target_critics:
            target.eval()

    def freeze_actor(self):
        """Freeze actor parameters for auxiliary tasks."""
        self.actor.eval()
        for param in self.actor.parameters():
            param.requires_grad = False

    def unfreeze_actor(self):
        """Unfreeze actor parameters (used only if explicitly needed later)."""
        self.actor.train()
        for param in self.actor.parameters():
            param.requires_grad = True
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Select action from policy
        
        Args:
            state: Current state
            deterministic: If True, return mean action; else sample
        
        Returns:
            Action array
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(state_tensor)
                action = torch.tanh(mean)
            else:
                action, _ = self.actor.sample(state_tensor)
        
        return action.cpu().numpy().flatten()
    
    def update(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        degradations: np.ndarray,
        uncertainties: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray
    ):
        """
        Update actor and critics using R-MO-SAC algorithm
        
        This implements the exact algorithm:
        1. Sample next actions from actor
        2. Compute Q-values from all K target critics
        3. Compute q_mean and q_std
        4. Compute risk sensitivity λ from U and q_std
        5. Compute risk-aware target: min(q_i) - λ * q_std
        6. Update each critic
        7. Update actor with degradation penalty
        8. Soft update target critics
        """
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        degradations = torch.FloatTensor(degradations).to(self.device)
        uncertainties = torch.FloatTensor(uncertainties).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        batch_size = states.shape[0]
        
        # ========== CRITIC UPDATE ==========
        # Sample next actions from actor policy
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            
            # Compute Q-values from all K target critics
            q_next_list = []
            for i in range(self.K):
                q_next_i = self.target_critics[i](next_states, next_actions)
                q_next_list.append(q_next_i)
            
            # Stack Q-values: [batch_size, K]
            q_next_stack = torch.cat(q_next_list, dim=1)
            
            # Compute statistics across critics
            q_mean = q_next_stack.mean(dim=1, keepdim=True)
            q_std = q_next_stack.std(dim=1, keepdim=True)
            q_min = q_next_stack.min(dim=1, keepdim=True)[0]
            
            # Compute risk sensitivity λ
            # λ = clamp(lam_min, lam_max, k1 * U + k2 * q_std)
            lambda_risk = torch.clamp(
                self.k1 * uncertainties.unsqueeze(1) + self.k2 * q_std,
                self.lam_min,
                self.lam_max
            )
            
            # Risk-aware target: y = r + gamma * (min(q_i) - λ * q_std)
            # Note: This is pessimistic (min) with risk penalty
            q_target = q_min - lambda_risk * q_std
            q_target = rewards.unsqueeze(1) + self.gamma * (1 - dones.float().unsqueeze(1)) * q_target
        
        # Update each critic network
        critic_losses = []
        for i in range(self.K):
            q_pred = self.critics[i](states, actions)
            critic_loss = F.mse_loss(q_pred, q_target.detach())
            
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()
            
            critic_losses.append(critic_loss.item())
        
        # ========== ACTOR UPDATE ==========
        # Sample actions from current policy
        new_actions, log_probs = self.actor.sample(states)
        
        # Compute Q-values from all critics
        q_values_list = []
        for i in range(self.K):
            q_i = self.critics[i](states, new_actions)
            q_values_list.append(q_i)
        
        # Average Q-value across critics
        q_mean_actor = torch.stack(q_values_list).mean(dim=0)
        
        # Actor loss: L_actor = alpha * log(P(a|s)) - average(Q[i](s,a)) + eta * D
        # Note: We minimize loss, so:
        # - Higher entropy (log_prob) = better exploration (subtracted, so negative)
        # - Higher Q-value = better (subtracted, so negative)
        # - Higher degradation = worse (added, so positive penalty)
        actor_loss = (
            self.alpha * log_probs  # Entropy term (we want high entropy)
            - q_mean_actor  # Q-value term (we want high Q)
            + self.eta * degradations.unsqueeze(1)  # Degradation penalty
        ).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # ========== SOFT UPDATE TARGET CRITICS ==========
        # QT ← τ Q + (1 − τ) QT
        for i in range(self.K):
            for target_param, param in zip(
                self.target_critics[i].parameters(),
                self.critics[i].parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
        
        return {
            'critic_loss': np.mean(critic_losses),
            'actor_loss': actor_loss.item(),
            'q_mean': q_mean.mean().item(),
            'q_std': q_std.mean().item(),
            'lambda_risk': lambda_risk.mean().item()
        }
    
    def save(self, filepath: str):
        """Save agent state"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critics': [critic.state_dict() for critic in self.critics],
            'target_critics': [target.state_dict() for target in self.target_critics],
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizers': [opt.state_dict() for opt in self.critic_optimizers]
        }, filepath)
    
    def load(self, filepath: str):
        """Load agent state"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        for i, state_dict in enumerate(checkpoint['critics']):
            self.critics[i].load_state_dict(state_dict)
        for i, state_dict in enumerate(checkpoint['target_critics']):
            self.target_critics[i].load_state_dict(state_dict)
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        for i, opt_state in enumerate(checkpoint['critic_optimizers']):
            self.critic_optimizers[i].load_state_dict(opt_state)
