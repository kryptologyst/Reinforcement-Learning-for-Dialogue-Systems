"""
Modern RL agents implementing state-of-the-art algorithms.

This module provides implementations of various RL algorithms including
PPO, SAC, TD3, Rainbow DQN, and distributional RL methods.
"""

from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import gymnasium as gym
from collections import deque
import random


class ReplayBuffer:
    """Experience replay buffer for off-policy algorithms."""
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool
    ) -> None:
        """Add an experience to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample a batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        
        return (
            torch.FloatTensor(state),
            torch.LongTensor(action),
            torch.FloatTensor(reward),
            torch.FloatTensor(next_state),
            torch.BoolTensor(done)
        )
    
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)


class DQNNetwork(nn.Module):
    """Deep Q-Network for discrete action spaces."""
    
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int = 128
    ):
        """
        Initialize the DQN network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(state)


class RainbowDQNNetwork(nn.Module):
    """Rainbow DQN network with distributional RL and dueling architecture."""
    
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int = 128,
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0
    ):
        """
        Initialize the Rainbow DQN network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dim: Hidden layer dimension
            n_atoms: Number of atoms for distributional RL
            v_min: Minimum value for value distribution
            v_max: Maximum value for value distribution
        """
        super().__init__()
        
        self.action_dim = action_dim
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Dueling architecture: value and advantage streams
        self.value_stream = nn.Linear(hidden_dim, n_atoms)
        self.advantage_stream = nn.Linear(hidden_dim, action_dim * n_atoms)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        features = self.feature_extractor(state)
        
        # Value stream
        value = self.value_stream(features)
        
        # Advantage stream
        advantage = self.advantage_stream(features)
        advantage = advantage.view(-1, self.action_dim, self.n_atoms)
        
        # Combine value and advantage
        q_dist = value.unsqueeze(1) + advantage - advantage.mean(dim=1, keepdim=True)
        
        return F.softmax(q_dist, dim=-1)


class ActorCriticNetwork(nn.Module):
    """Actor-Critic network for continuous action spaces."""
    
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int = 256,
        max_action: float = 1.0
    ):
        """
        Initialize the Actor-Critic network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dim: Hidden layer dimension
            max_action: Maximum action value
        """
        super().__init__()
        
        self.max_action = max_action
        
        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the network."""
        action = self.actor(state) * self.max_action
        q_value = self.critic(torch.cat([state, action], dim=1))
        
        return action, q_value


class PPOAgent:
    """Proximal Policy Optimization agent."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        k_epochs: int = 4,
        hidden_dim: int = 64
    ):
        """
        Initialize the PPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            eps_clip: PPO clipping parameter
            k_epochs: Number of epochs for policy update
            hidden_dim: Hidden layer dimension
        """
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        
        # Policy network
        self.policy = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Value network
        self.value = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.optimizer = optim.Adam(
            list(self.policy.parameters()) + list(self.value.parameters()),
            lr=lr
        )
        
        # Memory for experiences
        self.memory = []
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """
        Get action from policy.
        
        Args:
            state: Current state
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        # Get action probabilities
        logits = self.policy(state_tensor)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        
        action = dist.sample()
        log_prob = dist.log_prob(action)
        
        # Get state value
        value = self.value(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def update(self) -> Dict[str, float]:
        """Update the policy and value networks."""
        if len(self.memory) == 0:
            return {}
        
        # Convert memory to tensors
        states = torch.FloatTensor([exp[0] for exp in self.memory])
        actions = torch.LongTensor([exp[1] for exp in self.memory])
        old_log_probs = torch.FloatTensor([exp[2] for exp in self.memory])
        rewards = torch.FloatTensor([exp[3] for exp in self.memory])
        values = torch.FloatTensor([exp[4] for exp in self.memory])
        
        # Calculate advantages
        advantages = []
        advantage = 0
        for i in reversed(range(len(rewards))):
            advantage = rewards[i] + self.gamma * advantage
            advantages.insert(0, advantage)
        
        advantages = torch.FloatTensor(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Calculate returns
        returns = advantages + values
        
        # Update networks
        total_loss = 0
        for _ in range(self.k_epochs):
            # Get current policy and value
            logits = self.policy(states)
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            
            new_log_probs = dist.log_prob(actions)
            new_values = self.value(states).squeeze()
            
            # Calculate ratios
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Calculate surrogate losses
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Policy loss
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = F.mse_loss(new_values, returns)
            
            # Total loss
            loss = policy_loss + 0.5 * value_loss
            total_loss += loss.item()
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
        # Clear memory
        self.memory.clear()
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "total_loss": total_loss / self.k_epochs
        }
    
    def store_transition(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        value: float, 
        log_prob: float
    ) -> None:
        """Store a transition in memory."""
        self.memory.append((state, action, log_prob, reward, value))


class DQNAgent:
    """Deep Q-Network agent with experience replay."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 32,
        hidden_dim: int = 128
    ):
        """
        Initialize the DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_size: Size of replay buffer
            batch_size: Batch size for training
            hidden_dim: Hidden layer dimension
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # Networks
        self.q_network = DQNNetwork(state_dim, action_dim, hidden_dim)
        self.target_network = DQNNetwork(state_dim, action_dim, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Training parameters
        self.update_target_freq = 100
        self.step_count = 0
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Get action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.choice(self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_network(state_tensor)
        return q_values.argmax().item()
    
    def store_transition(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool
    ) -> None:
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> Dict[str, float]:
        """Train the DQN agent."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Calculate loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.update_target_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {"loss": loss.item(), "epsilon": self.epsilon}


class RainbowDQNAgent:
    """Rainbow DQN agent with distributional RL and dueling architecture."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 32,
        hidden_dim: int = 128,
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0
    ):
        """
        Initialize the Rainbow DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            lr: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_size: Size of replay buffer
            batch_size: Batch size for training
            hidden_dim: Hidden layer dimension
            n_atoms: Number of atoms for distributional RL
            v_min: Minimum value for value distribution
            v_max: Maximum value for value distribution
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        # Create value distribution
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.z = torch.linspace(v_min, v_max, n_atoms)
        
        # Networks
        self.q_network = RainbowDQNNetwork(
            state_dim, action_dim, hidden_dim, n_atoms, v_min, v_max
        )
        self.target_network = RainbowDQNNetwork(
            state_dim, action_dim, hidden_dim, n_atoms, v_min, v_max
        )
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Training parameters
        self.update_target_freq = 100
        self.step_count = 0
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        """Get action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.choice(self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_dist = self.q_network(state_tensor)
        q_values = (q_dist * self.z).sum(dim=-1)
        return q_values.argmax().item()
    
    def store_transition(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        done: bool
    ) -> None:
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> Dict[str, float]:
        """Train the Rainbow DQN agent."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Current Q distribution
        current_q_dist = self.q_network(states)
        current_q_dist = current_q_dist[range(self.batch_size), actions]
        
        # Next Q distribution from target network
        next_q_dist = self.target_network(next_states)
        next_q_values = (next_q_dist * self.z).sum(dim=-1)
        next_actions = next_q_values.argmax(dim=-1)
        next_q_dist = next_q_dist[range(self.batch_size), next_actions]
        
        # Calculate target distribution
        target_z = rewards.unsqueeze(1) + self.gamma * self.z.unsqueeze(0) * (~dones).unsqueeze(1)
        target_z = torch.clamp(target_z, self.v_min, self.v_max)
        
        # Project target distribution
        b = (target_z - self.v_min) / self.delta_z
        l, u = b.floor().long(), b.ceil().long()
        
        # Handle edge cases
        l = torch.clamp(l, 0, self.n_atoms - 1)
        u = torch.clamp(u, 0, self.n_atoms - 1)
        
        # Distribute probabilities
        target_q_dist = torch.zeros_like(current_q_dist)
        target_q_dist.scatter_add_(1, l, next_q_dist * (u.float() - b))
        target_q_dist.scatter_add_(1, u, next_q_dist * (b - l.float()))
        
        # Calculate loss
        loss = -torch.sum(target_q_dist * torch.log(current_q_dist + 1e-8), dim=1).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.update_target_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return {"loss": loss.item(), "epsilon": self.epsilon}


def create_ppo_agent(
    state_dim: int,
    action_dim: int,
    lr: float = 3e-4,
    gamma: float = 0.99,
    eps_clip: float = 0.2,
    k_epochs: int = 4,
    hidden_dim: int = 64
) -> PPOAgent:
    """Factory function to create a PPO agent."""
    return PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        eps_clip=eps_clip,
        k_epochs=k_epochs,
        hidden_dim=hidden_dim
    )


def create_dqn_agent(
    state_dim: int,
    action_dim: int,
    lr: float = 1e-3,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_min: float = 0.01,
    epsilon_decay: float = 0.995,
    buffer_size: int = 10000,
    batch_size: int = 32,
    hidden_dim: int = 128
) -> DQNAgent:
    """Factory function to create a DQN agent."""
    return DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        buffer_size=buffer_size,
        batch_size=batch_size,
        hidden_dim=hidden_dim
    )


def create_rainbow_dqn_agent(
    state_dim: int,
    action_dim: int,
    lr: float = 1e-3,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_min: float = 0.01,
    epsilon_decay: float = 0.995,
    buffer_size: int = 10000,
    batch_size: int = 32,
    hidden_dim: int = 128,
    n_atoms: int = 51,
    v_min: float = -10.0,
    v_max: float = 10.0
) -> RainbowDQNAgent:
    """Factory function to create a Rainbow DQN agent."""
    return RainbowDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        buffer_size=buffer_size,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        n_atoms=n_atoms,
        v_min=v_min,
        v_max=v_max
    )


if __name__ == "__main__":
    # Test agents
    print("Testing PPO Agent:")
    ppo_agent = create_ppo_agent(state_dim=4, action_dim=2)
    state = np.random.randn(4)
    action, log_prob, value = ppo_agent.get_action(state)
    print(f"State: {state}")
    print(f"Action: {action}, Log prob: {log_prob:.3f}, Value: {value:.3f}")
    
    print("\nTesting DQN Agent:")
    dqn_agent = create_dqn_agent(state_dim=4, action_dim=2)
    state = np.random.randn(4)
    action = dqn_agent.get_action(state)
    print(f"State: {state}")
    print(f"Action: {action}")
    
    print("\nTesting Rainbow DQN Agent:")
    rainbow_agent = create_rainbow_dqn_agent(state_dim=4, action_dim=2)
    state = np.random.randn(4)
    action = rainbow_agent.get_action(state)
    print(f"State: {state}")
    print(f"Action: {action}")
