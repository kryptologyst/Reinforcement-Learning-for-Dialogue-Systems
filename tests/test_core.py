"""
Unit tests for RL dialogue systems.

This module provides comprehensive unit tests for all core components
including environments, agents, and utilities.
"""

import unittest
import numpy as np
import torch
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.envs.dialogue_env import DialogueEnvironment, DialoguePolicy, create_dialogue_env
from src.envs.mock_envs import (
    GridWorldEnv, ContinuousCartPoleEnv, MultiArmedBanditEnv,
    create_grid_world_env, create_continuous_cartpole_env, create_multi_armed_bandit_env
)
from src.agents.modern_agents import (
    ReplayBuffer, DQNNetwork, RainbowDQNNetwork, ActorCriticNetwork,
    PPOAgent, DQNAgent, RainbowDQNAgent,
    create_ppo_agent, create_dqn_agent, create_rainbow_dqn_agent
)
from src.utils.config import ConfigManager, load_config, create_config_file
from src.utils.logger import Logger, create_logger


class TestDialogueEnvironment(unittest.TestCase):
    """Test cases for DialogueEnvironment."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.env = create_dialogue_env()
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        self.assertIsInstance(self.env, DialogueEnvironment)
        self.assertEqual(self.env.action_space.n, 6)
        self.assertEqual(self.env.observation_space.shape, (2,))
    
    def test_reset(self):
        """Test environment reset."""
        obs, info = self.env.reset()
        self.assertEqual(obs.shape, (2,))
        self.assertIsInstance(info, dict)
        self.assertTrue("slots" in info)
        self.assertTrue("user_goal" in info)
    
    def test_step(self):
        """Test environment step."""
        obs, info = self.env.reset()
        action = 0  # "What food do you want?"
        next_obs, reward, terminated, truncated, step_info = self.env.step(action)
        
        self.assertEqual(next_obs.shape, (2,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(step_info, dict)
    
    def test_task_completion(self):
        """Test task completion logic."""
        obs, info = self.env.reset()
        
        # Ask about food
        obs, reward, terminated, truncated, info = self.env.step(0)
        self.assertEqual(obs[0], 1.0)  # Food slot filled
        self.assertGreater(reward, 0)  # Positive reward
        
        # Ask about service
        obs, reward, terminated, truncated, info = self.env.step(1)
        self.assertEqual(obs[1], 1.0)  # Service slot filled
        self.assertTrue(terminated)  # Task completed
    
    def test_max_turns(self):
        """Test maximum turns limit."""
        env = create_dialogue_env(max_turns=3)
        obs, info = env.reset()
        
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break
        
        self.assertTrue(truncated)


class TestMockEnvironments(unittest.TestCase):
    """Test cases for mock environments."""
    
    def test_grid_world_env(self):
        """Test GridWorld environment."""
        env = create_grid_world_env(size=3, start_pos=(0, 0), goal_pos=(2, 2))
        
        obs, info = env.reset()
        self.assertEqual(obs.shape, (9,))  # 3x3 grid flattened
        
        # Test action
        action = 0  # Up
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertEqual(obs.shape, (9,))
        self.assertIsInstance(reward, float)
    
    def test_continuous_cartpole_env(self):
        """Test Continuous CartPole environment."""
        env = create_continuous_cartpole_env()
        
        obs, info = env.reset()
        self.assertEqual(obs.shape, (4,))
        
        # Test continuous action
        action = np.array([0.5])
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertEqual(obs.shape, (4,))
        self.assertIsInstance(reward, float)
    
    def test_multi_armed_bandit_env(self):
        """Test Multi-Armed Bandit environment."""
        env = create_multi_armed_bandit_env(n_arms=5)
        
        obs, info = env.reset()
        self.assertEqual(obs.shape, (1,))
        
        # Test action
        action = 0
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertEqual(obs.shape, (1,))
        self.assertIsInstance(reward, float)


class TestReplayBuffer(unittest.TestCase):
    """Test cases for ReplayBuffer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.buffer = ReplayBuffer(capacity=100)
    
    def test_buffer_initialization(self):
        """Test buffer initialization."""
        self.assertEqual(len(self.buffer), 0)
        self.assertEqual(self.buffer.capacity, 100)
    
    def test_push_and_sample(self):
        """Test pushing and sampling from buffer."""
        # Push some experiences
        for i in range(10):
            state = np.random.randn(4)
            action = i % 2
            reward = float(i)
            next_state = np.random.randn(4)
            done = i == 9
            
            self.buffer.push(state, action, reward, next_state, done)
        
        self.assertEqual(len(self.buffer), 10)
        
        # Sample batch
        batch = self.buffer.sample(5)
        self.assertEqual(len(batch), 5)
        
        states, actions, rewards, next_states, dones = batch
        self.assertEqual(states.shape, (5, 4))
        self.assertEqual(actions.shape, (5,))
        self.assertEqual(rewards.shape, (5,))
        self.assertEqual(next_states.shape, (5, 4))
        self.assertEqual(dones.shape, (5,))


class TestNeuralNetworks(unittest.TestCase):
    """Test cases for neural networks."""
    
    def test_dqn_network(self):
        """Test DQN network."""
        network = DQNNetwork(state_dim=4, action_dim=2, hidden_dim=32)
        
        state = torch.randn(1, 4)
        output = network(state)
        
        self.assertEqual(output.shape, (1, 2))
    
    def test_rainbow_dqn_network(self):
        """Test Rainbow DQN network."""
        network = RainbowDQNNetwork(state_dim=4, action_dim=2, hidden_dim=32)
        
        state = torch.randn(1, 4)
        output = network(state)
        
        self.assertEqual(output.shape, (1, 2, 51))  # (batch, actions, atoms)
    
    def test_actor_critic_network(self):
        """Test Actor-Critic network."""
        network = ActorCriticNetwork(state_dim=4, action_dim=2, hidden_dim=32)
        
        state = torch.randn(1, 4)
        action, q_value = network(state)
        
        self.assertEqual(action.shape, (1, 2))
        self.assertEqual(q_value.shape, (1, 1))


class TestAgents(unittest.TestCase):
    """Test cases for RL agents."""
    
    def test_ppo_agent(self):
        """Test PPO agent."""
        agent = create_ppo_agent(state_dim=4, action_dim=2)
        
        state = np.random.randn(4)
        action, log_prob, value = agent.get_action(state)
        
        self.assertIsInstance(action, int)
        self.assertIsInstance(log_prob, float)
        self.assertIsInstance(value, float)
        self.assertIn(action, [0, 1])
    
    def test_dqn_agent(self):
        """Test DQN agent."""
        agent = create_dqn_agent(state_dim=4, action_dim=2)
        
        state = np.random.randn(4)
        action = agent.get_action(state, training=True)
        
        self.assertIsInstance(action, int)
        self.assertIn(action, [0, 1])
        
        # Test training
        next_state = np.random.randn(4)
        agent.store_transition(state, action, 1.0, next_state, False)
        train_info = agent.train()
        
        if train_info:
            self.assertIsInstance(train_info, dict)
    
    def test_rainbow_dqn_agent(self):
        """Test Rainbow DQN agent."""
        agent = create_rainbow_dqn_agent(state_dim=4, action_dim=2)
        
        state = np.random.randn(4)
        action = agent.get_action(state, training=True)
        
        self.assertIsInstance(action, int)
        self.assertIn(action, [0, 1])
        
        # Test training
        next_state = np.random.randn(4)
        agent.store_transition(state, action, 1.0, next_state, False)
        train_info = agent.train()
        
        if train_info:
            self.assertIsInstance(train_info, dict)


class TestConfigManager(unittest.TestCase):
    """Test cases for ConfigManager."""
    
    def test_config_initialization(self):
        """Test configuration initialization."""
        config_manager = ConfigManager()
        
        self.assertIsNotNone(config_manager.config)
        self.assertIsInstance(config_manager.config, dict)
    
    def test_config_validation(self):
        """Test configuration validation."""
        config_manager = ConfigManager()
        
        # Valid configuration should pass
        self.assertTrue(config_manager.validate())
        
        # Invalid configuration should fail
        config_manager.set("env.type", "invalid_type")
        self.assertFalse(config_manager.validate())
    
    def test_config_get_set(self):
        """Test configuration get/set methods."""
        config_manager = ConfigManager()
        
        # Test get
        env_type = config_manager.get("env.type")
        self.assertIsNotNone(env_type)
        
        # Test set
        config_manager.set("test.value", 42)
        self.assertEqual(config_manager.get("test.value"), 42)
    
    def test_device_selection(self):
        """Test device selection."""
        config_manager = ConfigManager()
        
        device = config_manager.get_device()
        self.assertIsInstance(device, torch.device)


class TestLogger(unittest.TestCase):
    """Test cases for Logger."""
    
    def test_logger_initialization(self):
        """Test logger initialization."""
        logger = create_logger(
            log_dir="test_logs",
            experiment_name="test",
            enable_tensorboard=False,
            enable_wandb=False
        )
        
        self.assertIsInstance(logger, Logger)
        self.assertEqual(logger.experiment_name, "test")
    
    def test_scalar_logging(self):
        """Test scalar logging."""
        logger = create_logger(
            log_dir="test_logs",
            experiment_name="test",
            enable_tensorboard=False,
            enable_wandb=False
        )
        
        logger.log_scalar("test_metric", 1.0, 0)
        self.assertIn("test_metric", logger.metrics)
    
    def test_episode_logging(self):
        """Test episode logging."""
        logger = create_logger(
            log_dir="test_logs",
            experiment_name="test",
            enable_tensorboard=False,
            enable_wandb=False
        )
        
        logger.log_episode(1, 1.0, 10, {"test": 0.5})
        self.assertEqual(len(logger.episode_rewards), 1)
        self.assertEqual(len(logger.episode_lengths), 1)
    
    def test_evaluation_logging(self):
        """Test evaluation logging."""
        logger = create_logger(
            log_dir="test_logs",
            experiment_name="test",
            enable_tensorboard=False,
            enable_wandb=False
        )
        
        eval_rewards = [1.0, 2.0, 3.0]
        eval_lengths = [10, 20, 30]
        
        logger.log_evaluation(1, eval_rewards, eval_lengths)
        self.assertIn("evaluation/mean_reward", logger.metrics)


class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    def test_dialogue_training_integration(self):
        """Test dialogue training integration."""
        # Create environment
        env = create_dialogue_env()
        
        # Create agent
        agent = create_ppo_agent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n
        )
        
        # Train for a few episodes
        for episode in range(5):
            state, _ = env.reset()
            episode_reward = 0
            
            for step in range(10):
                action, log_prob, value = agent.get_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                agent.store_transition(state, action, reward, value, log_prob)
                
                state = next_state
                episode_reward += reward
                
                if terminated or truncated:
                    break
            
            # Update agent
            agent.update()
            
            # Verify episode completed
            self.assertIsInstance(episode_reward, float)
    
    def test_config_agent_environment_integration(self):
        """Test configuration, agent, and environment integration."""
        # Create configuration
        config_manager = ConfigManager()
        config_manager.set("env.type", "dialogue")
        config_manager.set("agent.type", "ppo")
        
        # Verify configuration
        self.assertTrue(config_manager.validate())
        
        # Create environment based on config
        env_type = config_manager.get("env.type")
        self.assertEqual(env_type, "dialogue")
        
        # Create agent based on config
        agent_type = config_manager.get("agent.type")
        self.assertEqual(agent_type, "ppo")


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestDialogueEnvironment,
        TestMockEnvironments,
        TestReplayBuffer,
        TestNeuralNetworks,
        TestAgents,
        TestConfigManager,
        TestLogger,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)
