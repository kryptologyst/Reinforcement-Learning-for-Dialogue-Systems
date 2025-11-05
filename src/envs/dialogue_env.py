"""
Modernized Dialogue Environment for Reinforcement Learning.

This module provides a gymnasium-compatible environment for task-oriented dialogue systems,
where agents learn to ask questions that lead to task completion.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn


class DialogueEnvironment(gym.Env):
    """
    A gymnasium-compatible environment for task-oriented dialogue systems.
    
    The agent must learn to ask questions that lead to task completion.
    The environment simulates a conversation where the agent needs to fill
    specific slots (e.g., food preference, service type) to complete a task.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        user_goal: Optional[Dict[str, str]] = None,
        utterances: Optional[List[str]] = None,
        max_turns: int = 10,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the dialogue environment.
        
        Args:
            user_goal: Dictionary mapping slot names to target values
            utterances: List of possible agent utterances/actions
            max_turns: Maximum number of dialogue turns per episode
            render_mode: Rendering mode for visualization
        """
        super().__init__()
        
        # Default user goal: wants pizza and delivery
        self.user_goal = user_goal or {"food": "pizza", "service": "delivery"}
        self.slots = list(self.user_goal.keys())
        self.values = list(self.user_goal.values())
        
        # Default agent utterances
        self.utterances = utterances or [
            "What food do you want?",
            "Dine in or delivery?",
            "Thanks for your order.",
            "Do you want sushi?",
            "Pickup or delivery?",
            "Goodbye."
        ]
        
        self.max_turns = max_turns
        self.render_mode = render_mode
        
        # Action space: discrete actions for each utterance
        self.action_space = spaces.Discrete(len(self.utterances))
        
        # State space: binary vector indicating which slots are filled
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(len(self.slots),), dtype=np.float32
        )
        
        # Episode state
        self.state = None
        self.turn_count = 0
        self.done = False
        self.total_reward = 0.0
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options for reset
            
        Returns:
            Initial observation and info dictionary
        """
        super().reset(seed=seed)
        
        # Initialize state: all slots unfilled
        self.state = np.zeros(len(self.slots), dtype=np.float32)
        self.turn_count = 0
        self.done = False
        self.total_reward = 0.0
        
        info = {
            "slots": self.slots,
            "user_goal": self.user_goal,
            "turn_count": self.turn_count
        }
        
        return self.state.copy(), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action index corresponding to an utterance
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.done:
            raise RuntimeError("Episode has ended. Please reset the environment.")
        
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        utterance = self.utterances[action]
        reward = 0.0
        
        # Update state based on utterance content
        if "food" in utterance.lower() and self.state[0] == 0:
            self.state[0] = 1.0
            reward += 0.5  # Partial reward for asking about food
        
        if ("delivery" in utterance.lower() or "pickup" in utterance.lower()) and self.state[1] == 0:
            self.state[1] = 1.0
            reward += 0.5  # Partial reward for asking about service
        
        # Check if task is completed
        if np.all(self.state == 1.0) and not self.done:
            reward += 1.0  # Completion bonus
            self.done = True
        
        # Penalty for unnecessary turns
        if self.turn_count > 3:
            reward -= 0.1
        
        self.turn_count += 1
        self.total_reward += reward
        
        # Check if episode should be truncated
        truncated = self.turn_count >= self.max_turns
        
        info = {
            "utterance": utterance,
            "turn_count": self.turn_count,
            "total_reward": self.total_reward,
            "slots_filled": np.sum(self.state),
            "task_completed": self.done
        }
        
        return self.state.copy(), reward, self.done, truncated, info
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.
        
        Returns:
            RGB array if render_mode is 'rgb_array', None otherwise
        """
        if self.render_mode == "human":
            print(f"Turn {self.turn_count}: State = {self.state}")
            print(f"Slots: {dict(zip(self.slots, self.state))}")
            print(f"Task completed: {self.done}")
        
        elif self.render_mode == "rgb_array":
            # Create a simple visualization
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            
            fig, ax = plt.subplots(figsize=(8, 4))
            
            # Draw slots as rectangles
            for i, (slot, filled) in enumerate(zip(self.slots, self.state)):
                color = 'green' if filled else 'red'
                rect = patches.Rectangle((i * 2, 0), 1.5, 1, 
                                       linewidth=2, edgecolor='black', 
                                       facecolor=color, alpha=0.7)
                ax.add_patch(rect)
                ax.text(i * 2 + 0.75, 0.5, slot, ha='center', va='center', 
                       fontsize=12, fontweight='bold')
            
            ax.set_xlim(-0.5, len(self.slots) * 2 - 0.5)
            ax.set_ylim(-0.5, 1.5)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.set_title(f'Dialogue State (Turn {self.turn_count})')
            
            # Convert to RGB array
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            
            return buf
        
        return None
    
    def close(self) -> None:
        """Close the environment and clean up resources."""
        pass


class DialoguePolicy(nn.Module):
    """
    Neural network policy for dialogue generation.
    
    Maps dialogue state to action probabilities using a simple feedforward network.
    """
    
    def __init__(
        self, 
        input_size: int = 2, 
        hidden_size: int = 64, 
        output_size: int = 6,
        dropout_rate: float = 0.1
    ):
        """
        Initialize the policy network.
        
        Args:
            input_size: Size of input state vector
            hidden_size: Size of hidden layers
            output_size: Number of possible actions
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: Input state tensor
            
        Returns:
            Action logits
        """
        return self.network(state)
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[int, torch.Tensor]:
        """
        Sample an action from the policy.
        
        Args:
            state: Input state tensor
            deterministic: If True, return the most likely action
            
        Returns:
            Tuple of (action, log_probability)
        """
        logits = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        
        log_prob = torch.log(probs.gather(1, action.unsqueeze(1)) + 1e-8).squeeze(1)
        
        return action.item(), log_prob


def create_dialogue_env(
    user_goal: Optional[Dict[str, str]] = None,
    utterances: Optional[List[str]] = None,
    max_turns: int = 10,
    render_mode: Optional[str] = None
) -> DialogueEnvironment:
    """
    Factory function to create a dialogue environment.
    
    Args:
        user_goal: Dictionary mapping slot names to target values
        utterances: List of possible agent utterances/actions
        max_turns: Maximum number of dialogue turns per episode
        render_mode: Rendering mode for visualization
        
    Returns:
        Configured DialogueEnvironment instance
    """
    return DialogueEnvironment(
        user_goal=user_goal,
        utterances=utterances,
        max_turns=max_turns,
        render_mode=render_mode
    )


if __name__ == "__main__":
    # Test the environment
    env = create_dialogue_env(render_mode="human")
    
    print("Testing Dialogue Environment:")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    print(f"User goal: {env.user_goal}")
    print(f"Available utterances: {env.utterances}")
    
    # Run a test episode
    obs, info = env.reset()
    print(f"\nInitial state: {obs}")
    
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {step + 1}: Action {action} ({env.utterances[action]})")
        print(f"  Reward: {reward:.2f}, State: {obs}")
        print(f"  Info: {info}")
        
        if terminated or truncated:
            break
    
    env.close()
