"""
Main training script for RL dialogue systems.

This script provides a comprehensive training pipeline that integrates
all components: environments, agents, configuration, and logging.
"""

import argparse
import os
import sys
import time
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch
import gymnasium as gym

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.envs.dialogue_env import create_dialogue_env
from src.envs.mock_envs import (
    create_grid_world_env, 
    create_continuous_cartpole_env, 
    create_multi_armed_bandit_env
)
from src.agents.modern_agents import (
    create_ppo_agent, 
    create_dqn_agent, 
    create_rainbow_dqn_agent
)
from src.utils.config import ConfigManager
from src.utils.logger import create_logger


class RLTrainer:
    """Main trainer class for RL experiments."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the RL trainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.config
        
        # Validate configuration
        if not self.config_manager.validate():
            raise ValueError("Invalid configuration")
        
        # Setup device
        self.device = self.config_manager.get_device()
        print(f"Using device: {self.device}")
        
        # Initialize environment
        self.env = self._create_environment()
        
        # Initialize agent
        self.agent = self._create_agent()
        
        # Initialize logger
        self.logger = self._create_logger()
        
        # Training state
        self.episode_count = 0
        self.step_count = 0
        self.best_reward = float('-inf')
        self.early_stopping_counter = 0
        
        # Evaluation state
        self.eval_rewards = []
        self.eval_lengths = []
        
        print(f"Initialized trainer with {self.config.env.type} environment and {self.config.agent.type} agent")
    
    def _create_environment(self) -> gym.Env:
        """Create the training environment."""
        env_type = self.config.env.type
        env_config = self.config_manager.get_env_config()
        
        if env_type == "dialogue":
            return create_dialogue_env(
                user_goal=env_config.get("user_goal"),
                utterances=env_config.get("utterances"),
                max_turns=env_config.get("max_turns", 10),
                render_mode=self.config.env.render_mode
            )
        elif env_type == "gridworld":
            return create_grid_world_env(
                size=env_config.get("size", 5),
                start_pos=tuple(env_config.get("start_pos", [0, 0])),
                goal_pos=tuple(env_config.get("goal_pos", [4, 4])),
                obstacles=env_config.get("obstacles", []),
                render_mode=self.config.env.render_mode
            )
        elif env_type == "cartpole":
            return create_continuous_cartpole_env(
                render_mode=self.config.env.render_mode
            )
        elif env_type == "bandit":
            return create_multi_armed_bandit_env(
                n_arms=env_config.get("n_arms", 10),
                reward_distributions=env_config.get("reward_distributions"),
                render_mode=self.config.env.render_mode
            )
        else:
            raise ValueError(f"Unknown environment type: {env_type}")
    
    def _create_agent(self):
        """Create the RL agent."""
        agent_type = self.config.agent.type
        agent_config = self.config_manager.get_agent_config()
        
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n if hasattr(self.env.action_space, 'n') else self.env.action_space.shape[0]
        
        if agent_type == "ppo":
            return create_ppo_agent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=agent_config.get("lr", 3e-4),
                gamma=agent_config.get("gamma", 0.99),
                eps_clip=agent_config.get("eps_clip", 0.2),
                k_epochs=agent_config.get("k_epochs", 4),
                hidden_dim=agent_config.get("hidden_dim", 64)
            )
        elif agent_type == "dqn":
            return create_dqn_agent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=agent_config.get("lr", 1e-3),
                gamma=agent_config.get("gamma", 0.99),
                epsilon=agent_config.get("epsilon", 1.0),
                epsilon_min=agent_config.get("epsilon_min", 0.01),
                epsilon_decay=agent_config.get("epsilon_decay", 0.995),
                buffer_size=agent_config.get("buffer_size", 10000),
                batch_size=agent_config.get("batch_size", 32),
                hidden_dim=agent_config.get("hidden_dim", 128)
            )
        elif agent_type == "rainbow_dqn":
            return create_rainbow_dqn_agent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=agent_config.get("lr", 1e-3),
                gamma=agent_config.get("gamma", 0.99),
                epsilon=agent_config.get("epsilon", 1.0),
                epsilon_min=agent_config.get("epsilon_min", 0.01),
                epsilon_decay=agent_config.get("epsilon_decay", 0.995),
                buffer_size=agent_config.get("buffer_size", 10000),
                batch_size=agent_config.get("batch_size", 32),
                hidden_dim=agent_config.get("hidden_dim", 128),
                n_atoms=agent_config.get("n_atoms", 51),
                v_min=agent_config.get("v_min", -10.0),
                v_max=agent_config.get("v_max", 10.0)
            )
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
    
    def _create_logger(self):
        """Create the logger."""
        logging_config = self.config_manager.get_logging_config()
        
        return create_logger(
            log_dir=logging_config.get("log_dir", "logs"),
            experiment_name=f"{self.config.env.type}_{self.config.agent.type}_{int(time.time())}",
            config=self.config if hasattr(self.config, '__dict__') else dict(self.config),
            enable_tensorboard=logging_config.get("tensorboard", {}).get("enabled", True),
            enable_wandb=logging_config.get("wandb", {}).get("enabled", False),
            enable_console=logging_config.get("console", {}).get("enabled", True),
            log_level=logging_config.get("console", {}).get("level", "INFO")
        )
    
    def train_episode(self) -> Tuple[float, int, Dict[str, Any]]:
        """Train for one episode."""
        state, info = self.env.reset()
        episode_reward = 0
        episode_length = 0
        episode_info = {}
        
        # Agent-specific episode handling
        if self.config.agent.type == "ppo":
            return self._train_ppo_episode(state, info)
        else:
            return self._train_off_policy_episode(state, info)
    
    def _train_ppo_episode(self, state: np.ndarray, info: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
        """Train PPO agent for one episode."""
        episode_reward = 0
        episode_length = 0
        episode_info = {}
        
        for step in range(self.config.env.max_steps_per_episode):
            # Get action from agent
            action, log_prob, value = self.agent.get_action(state)
            
            # Take step in environment
            next_state, reward, terminated, truncated, step_info = self.env.step(action)
            
            # Store transition for PPO
            self.agent.store_transition(state, action, reward, value, log_prob)
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # Log step info
            if step_info:
                episode_info.update(step_info)
            
            # Check if episode is done
            if terminated or truncated:
                break
        
        # Update PPO agent
        update_info = self.agent.update()
        if update_info:
            episode_info.update(update_info)
        
        return episode_reward, episode_length, episode_info
    
    def _train_off_policy_episode(self, state: np.ndarray, info: Dict[str, Any]) -> Tuple[float, int, Dict[str, Any]]:
        """Train off-policy agent (DQN, Rainbow DQN) for one episode."""
        episode_reward = 0
        episode_length = 0
        episode_info = {}
        
        for step in range(self.config.env.max_steps_per_episode):
            # Get action from agent
            action = self.agent.get_action(state, training=True)
            
            # Take step in environment
            next_state, reward, terminated, truncated, step_info = self.env.step(action)
            
            # Store transition for off-policy learning
            self.agent.store_transition(state, action, reward, next_state, terminated or truncated)
            
            # Train agent
            train_info = self.agent.train()
            if train_info:
                episode_info.update(train_info)
            
            # Update state
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # Log step info
            if step_info:
                episode_info.update(step_info)
            
            # Check if episode is done
            if terminated or truncated:
                break
        
        return episode_reward, episode_length, episode_info
    
    def evaluate(self, num_episodes: int = 100) -> Tuple[List[float], List[int], Dict[str, Any]]:
        """Evaluate the agent."""
        eval_rewards = []
        eval_lengths = []
        eval_info = {}
        
        for _ in range(num_episodes):
            state, info = self.env.reset()
            episode_reward = 0
            episode_length = 0
            
            for step in range(self.config.env.max_steps_per_episode):
                # Get action from agent (deterministic for evaluation)
                if self.config.agent.type == "ppo":
                    action, _, _ = self.agent.get_action(state)
                else:
                    action = self.agent.get_action(state, training=False)
                
                # Take step in environment
                next_state, reward, terminated, truncated, step_info = self.env.step(action)
                
                # Update state
                state = next_state
                episode_reward += reward
                episode_length += 1
                
                # Check if episode is done
                if terminated or truncated:
                    break
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
        
        # Calculate evaluation metrics
        eval_info = {
            "mean_reward": np.mean(eval_rewards),
            "std_reward": np.std(eval_rewards),
            "mean_length": np.mean(eval_lengths),
            "std_length": np.std(eval_lengths),
            "success_rate": np.mean([r > 0 for r in eval_rewards])
        }
        
        return eval_rewards, eval_lengths, eval_info
    
    def train(self) -> None:
        """Main training loop."""
        print(f"Starting training for {self.config.training.num_episodes} episodes...")
        
        start_time = time.time()
        
        for episode in range(1, self.config.training.num_episodes + 1):
            # Train one episode
            episode_reward, episode_length, episode_info = self.train_episode()
            
            # Log episode
            self.logger.log_episode(episode, episode_reward, episode_length, episode_info)
            
            # Update best reward
            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                self.early_stopping_counter = 0
            else:
                self.early_stopping_counter += 1
            
            # Console logging
            if episode % self.config.training.log_freq == 0:
                avg_reward = np.mean(self.logger.episode_rewards[-self.config.training.log_freq:])
                print(f"Episode {episode:4d} | Reward: {episode_reward:8.3f} | "
                      f"Avg Reward: {avg_reward:8.3f} | Length: {episode_length:3d}")
            
            # Evaluation
            if episode % self.config.training.eval_freq == 0:
                eval_rewards, eval_lengths, eval_info = self.evaluate(
                    self.config.evaluation.num_episodes
                )
                self.logger.log_evaluation(episode, eval_rewards, eval_lengths, eval_info)
                
                print(f"Evaluation | Mean Reward: {eval_info['mean_reward']:.3f} | "
                      f"Success Rate: {eval_info['success_rate']:.3f}")
            
            # Save model
            if episode % self.config.training.save_freq == 0:
                self.save_model(episode)
            
            # Early stopping
            if (self.config.training.early_stopping.enabled and 
                self.early_stopping_counter >= self.config.training.early_stopping.patience):
                print(f"Early stopping at episode {episode}")
                break
        
        # Final evaluation
        print("Running final evaluation...")
        eval_rewards, eval_lengths, eval_info = self.evaluate(
            self.config.evaluation.num_episodes
        )
        self.logger.log_evaluation(episode, eval_rewards, eval_lengths, eval_info)
        
        # Save final model and metrics
        self.save_model(episode, final=True)
        self.logger.create_plots()
        self.logger.save_metrics()
        
        # Training summary
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.2f} seconds")
        print(f"Final evaluation - Mean Reward: {eval_info['mean_reward']:.3f} | "
              f"Success Rate: {eval_info['success_rate']:.3f}")
        
        # Close logger
        self.logger.close()
    
    def save_model(self, episode: int, final: bool = False) -> None:
        """Save the model."""
        model_dir = Path(self.config.model.save_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        if final:
            model_path = model_dir / f"{self.config.env.type}_{self.config.agent.type}_final.pth"
        else:
            model_path = model_dir / f"{self.config.env.type}_{self.config.agent.type}_episode_{episode}.pth"
        
        # Save agent state
        if hasattr(self.agent, 'q_network'):
            torch.save({
                'agent_state_dict': self.agent.q_network.state_dict(),
                'episode': episode,
                'config': self.config if hasattr(self.config, '__dict__') else dict(self.config)
            }, model_path)
        elif hasattr(self.agent, 'policy'):
            torch.save({
                'policy_state_dict': self.agent.policy.state_dict(),
                'value_state_dict': self.agent.value.state_dict(),
                'episode': episode,
                'config': self.config if hasattr(self.config, '__dict__') else dict(self.config)
            }, model_path)
        
        print(f"Model saved to {model_path}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train RL agents for dialogue systems")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--env", type=str, choices=["dialogue", "gridworld", "cartpole", "bandit"], 
                       help="Environment type")
    parser.add_argument("--agent", type=str, choices=["ppo", "dqn", "rainbow_dqn"], 
                       help="Agent type")
    parser.add_argument("--episodes", type=int, help="Number of training episodes")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--gamma", type=float, help="Discount factor")
    parser.add_argument("--seed", type=int, help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seeds
    if args.seed:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # Create trainer
    trainer = RLTrainer(config_path=args.config)
    
    # Override config with command line arguments
    if args.env:
        trainer.config.env.type = args.env
    if args.agent:
        trainer.config.agent.type = args.agent
    if args.episodes:
        trainer.config.training.num_episodes = args.episodes
    if args.lr:
        trainer.config.agent.lr = args.lr
    if args.gamma:
        trainer.config.agent.gamma = args.gamma
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
