"""
Additional mock environments for testing and demonstration.

This module provides various gymnasium-compatible environments for testing
different RL algorithms and approaches.
"""

from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn


class GridWorldEnv(gym.Env):
    """
    A simple grid world environment for testing RL algorithms.
    
    The agent must navigate from start to goal while avoiding obstacles.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        size: int = 5,
        start_pos: Tuple[int, int] = (0, 0),
        goal_pos: Tuple[int, int] = (4, 4),
        obstacles: Optional[List[Tuple[int, int]]] = None,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the grid world environment.
        
        Args:
            size: Size of the grid (size x size)
            start_pos: Starting position (row, col)
            goal_pos: Goal position (row, col)
            obstacles: List of obstacle positions
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.size = size
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.obstacles = obstacles or []
        self.render_mode = render_mode
        
        # Action space: 4 directions (up, down, left, right)
        self.action_space = spaces.Discrete(4)
        
        # Observation space: flattened grid
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(size * size,), dtype=np.float32
        )
        
        # Episode state
        self.agent_pos = None
        self.grid = None
        self.step_count = 0
        self.max_steps = size * size * 2
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        # Initialize grid
        self.grid = np.zeros((self.size, self.size), dtype=np.float32)
        
        # Place obstacles
        for obs_pos in self.obstacles:
            self.grid[obs_pos] = -1
        
        # Place goal
        self.grid[self.goal_pos] = 1
        
        # Place agent
        self.agent_pos = self.start_pos
        self.step_count = 0
        
        info = {
            "agent_pos": self.agent_pos,
            "goal_pos": self.goal_pos,
            "step_count": self.step_count
        }
        
        return self.grid.flatten(), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.agent_pos is None:
            raise RuntimeError("Environment not reset")
        
        # Action mapping: 0=up, 1=down, 2=left, 3=right
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dr, dc = directions[action]
        
        # Calculate new position
        new_pos = (self.agent_pos[0] + dr, self.agent_pos[1] + dc)
        
        # Check bounds
        if (0 <= new_pos[0] < self.size and 
            0 <= new_pos[1] < self.size and 
            new_pos not in self.obstacles):
            self.agent_pos = new_pos
        
        # Calculate reward
        reward = 0.0
        terminated = False
        truncated = False
        
        if self.agent_pos == self.goal_pos:
            reward = 1.0
            terminated = True
        else:
            # Small penalty for each step
            reward = -0.01
        
        self.step_count += 1
        if self.step_count >= self.max_steps:
            truncated = True
        
        # Update grid for observation
        obs_grid = self.grid.copy()
        obs_grid[self.agent_pos] = 0.5  # Agent position
        
        info = {
            "agent_pos": self.agent_pos,
            "goal_pos": self.goal_pos,
            "step_count": self.step_count,
            "reward": reward
        }
        
        return obs_grid.flatten(), reward, terminated, truncated, info
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Grid World (Step {self.step_count}):")
            print(f"Agent: {self.agent_pos}, Goal: {self.goal_pos}")
            
            for i in range(self.size):
                row = ""
                for j in range(self.size):
                    if (i, j) == self.agent_pos:
                        row += "A "
                    elif (i, j) == self.goal_pos:
                        row += "G "
                    elif (i, j) in self.obstacles:
                        row += "X "
                    else:
                        row += ". "
                print(row)
            print()
        
        return None
    
    def close(self) -> None:
        """Close the environment."""
        pass


class ContinuousCartPoleEnv(gym.Env):
    """
    A continuous action version of CartPole for testing continuous RL algorithms.
    
    Instead of discrete left/right actions, the agent can apply continuous forces.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    
    def __init__(self, render_mode: Optional[str] = None):
        """Initialize the continuous CartPole environment."""
        super().__init__()
        
        self.render_mode = render_mode
        
        # Continuous action space: force applied to cart
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        
        # State space: [cart position, cart velocity, pole angle, pole angular velocity]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        
        # Physics parameters
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5  # actually half the pole's length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02  # seconds between state updates
        
        # Episode state
        self.state = None
        self.step_count = 0
        self.max_steps = 500
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        # Initialize state with small random values
        self.state = self.np_random.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.step_count = 0
        
        info = {"step_count": self.step_count}
        return self.state.copy(), info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.state is None:
            raise RuntimeError("Environment not reset")
        
        # Extract state variables
        x, x_dot, theta, theta_dot = self.state
        
        # Apply force
        force = action[0] * self.force_mag
        
        # Physics simulation
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0/3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        
        # Update state
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        
        # Calculate reward
        reward = 1.0  # Base reward for staying alive
        
        # Check termination conditions
        terminated = bool(
            x < -2.4 or x > 2.4 or theta < -0.2095 or theta > 0.2095
        )
        
        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        
        info = {
            "step_count": self.step_count,
            "x": x,
            "theta": theta,
            "terminated": terminated
        }
        
        return self.state.copy(), reward, terminated, truncated, info
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Continuous CartPole (Step {self.step_count}):")
            print(f"Position: {self.state[0]:.3f}, Angle: {self.state[2]:.3f}")
        
        return None
    
    def close(self) -> None:
        """Close the environment."""
        pass


class MultiArmedBanditEnv(gym.Env):
    """
    A multi-armed bandit environment for testing bandit algorithms.
    
    Each arm has a different reward distribution that the agent must learn.
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 4}
    
    def __init__(
        self,
        n_arms: int = 10,
        reward_distributions: Optional[List[Tuple[float, float]]] = None,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the multi-armed bandit environment.
        
        Args:
            n_arms: Number of arms/actions
            reward_distributions: List of (mean, std) for each arm
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.n_arms = n_arms
        self.render_mode = render_mode
        
        # Default reward distributions
        if reward_distributions is None:
            self.reward_distributions = [
                (np.random.normal(0, 1), 1.0) for _ in range(n_arms)
            ]
        else:
            self.reward_distributions = reward_distributions
        
        # Action space: discrete actions for each arm
        self.action_space = spaces.Discrete(n_arms)
        
        # Observation space: single scalar (current reward)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
        )
        
        # Episode state
        self.current_reward = 0.0
        self.total_reward = 0.0
        self.step_count = 0
        self.max_steps = 1000
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        self.current_reward = 0.0
        self.total_reward = 0.0
        self.step_count = 0
        
        info = {
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "n_arms": self.n_arms
        }
        
        return np.array([self.current_reward], dtype=np.float32), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        # Sample reward from selected arm
        mean, std = self.reward_distributions[action]
        reward = np.random.normal(mean, std)
        
        self.current_reward = reward
        self.total_reward += reward
        self.step_count += 1
        
        # Episode ends after max steps
        terminated = False
        truncated = self.step_count >= self.max_steps
        
        info = {
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "action": action,
            "reward": reward,
            "arm_mean": mean,
            "arm_std": std
        }
        
        return np.array([self.current_reward], dtype=np.float32), reward, terminated, truncated, info
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Multi-Armed Bandit (Step {self.step_count}):")
            print(f"Current reward: {self.current_reward:.3f}")
            print(f"Total reward: {self.total_reward:.3f}")
            print(f"Arm distributions: {[(f'{mean:.2f}', f'{std:.2f}') for mean, std in self.reward_distributions]}")
        
        return None
    
    def close(self) -> None:
        """Close the environment."""
        pass


def create_grid_world_env(
    size: int = 5,
    start_pos: Tuple[int, int] = (0, 0),
    goal_pos: Tuple[int, int] = (4, 4),
    obstacles: Optional[List[Tuple[int, int]]] = None,
    render_mode: Optional[str] = None
) -> GridWorldEnv:
    """Factory function to create a grid world environment."""
    return GridWorldEnv(
        size=size,
        start_pos=start_pos,
        goal_pos=goal_pos,
        obstacles=obstacles,
        render_mode=render_mode
    )


def create_continuous_cartpole_env(render_mode: Optional[str] = None) -> ContinuousCartPoleEnv:
    """Factory function to create a continuous CartPole environment."""
    return ContinuousCartPoleEnv(render_mode=render_mode)


def create_multi_armed_bandit_env(
    n_arms: int = 10,
    reward_distributions: Optional[List[Tuple[float, float]]] = None,
    render_mode: Optional[str] = None
) -> MultiArmedBanditEnv:
    """Factory function to create a multi-armed bandit environment."""
    return MultiArmedBanditEnv(
        n_arms=n_arms,
        reward_distributions=reward_distributions,
        render_mode=render_mode
    )


if __name__ == "__main__":
    # Test environments
    print("Testing Grid World Environment:")
    grid_env = create_grid_world_env(render_mode="human")
    obs, info = grid_env.reset()
    print(f"Initial observation shape: {obs.shape}")
    
    for _ in range(5):
        action = grid_env.action_space.sample()
        obs, reward, terminated, truncated, info = grid_env.step(action)
        print(f"Action: {action}, Reward: {reward:.3f}")
        if terminated or truncated:
            break
    
    print("\nTesting Continuous CartPole Environment:")
    cartpole_env = create_continuous_cartpole_env(render_mode="human")
    obs, info = cartpole_env.reset()
    print(f"Initial observation shape: {obs.shape}")
    
    for _ in range(5):
        action = cartpole_env.action_space.sample()
        obs, reward, terminated, truncated, info = cartpole_env.step(action)
        print(f"Action: {action[0]:.3f}, Reward: {reward:.3f}")
        if terminated or truncated:
            break
    
    print("\nTesting Multi-Armed Bandit Environment:")
    bandit_env = create_multi_armed_bandit_env(render_mode="human")
    obs, info = bandit_env.reset()
    print(f"Initial observation shape: {obs.shape}")
    
    for _ in range(5):
        action = bandit_env.action_space.sample()
        obs, reward, terminated, truncated, info = bandit_env.step(action)
        print(f"Action: {action}, Reward: {reward:.3f}")
        if terminated or truncated:
            break
