"""
Configuration management system for RL experiments.

This module provides configuration loading, validation, and management
using YAML files and OmegaConf for hierarchical configuration.
"""

from typing import Dict, Any, Optional, Union
import yaml
import os
from pathlib import Path
import torch

try:
    from omegaconf import OmegaConf, DictConfig
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False
    # Fallback for when omegaconf is not available
    class DictConfig(dict):
        pass


class ConfigManager:
    """Configuration manager for RL experiments."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> DictConfig:
        """Load configuration from file or create default."""
        if self.config_path and os.path.exists(self.config_path):
            if OMEGACONF_AVAILABLE:
                return OmegaConf.load(self.config_path)
            else:
                with open(self.config_path, 'r') as f:
                    return DictConfig(yaml.safe_load(f))
        else:
            return self._get_default_config()
    
    def _get_default_config(self) -> DictConfig:
        """Get default configuration."""
        default_config = {
            # Environment settings
            "env": {
                "name": "dialogue",
                "type": "dialogue",  # dialogue, gridworld, cartpole, bandit
                "render_mode": None,
                "max_episodes": 1000,
                "max_steps_per_episode": 100,
                "seed": 42
            },
            
            # Agent settings
            "agent": {
                "type": "ppo",  # ppo, dqn, rainbow_dqn
                "lr": 3e-4,
                "gamma": 0.99,
                "hidden_dim": 64,
                "batch_size": 32,
                "buffer_size": 10000,
                "epsilon": 1.0,
                "epsilon_min": 0.01,
                "epsilon_decay": 0.995,
                "eps_clip": 0.2,
                "k_epochs": 4,
                "update_target_freq": 100,
                "n_atoms": 51,
                "v_min": -10.0,
                "v_max": 10.0
            },
            
            # Training settings
            "training": {
                "device": "auto",  # auto, cpu, cuda
                "num_episodes": 1000,
                "eval_freq": 100,
                "save_freq": 500,
                "log_freq": 10,
                "early_stopping": {
                    "enabled": False,
                    "patience": 100,
                    "min_delta": 0.01
                }
            },
            
            # Logging settings
            "logging": {
                "enabled": True,
                "log_dir": "logs",
                "tensorboard": {
                    "enabled": True,
                    "log_dir": "logs/tensorboard"
                },
                "wandb": {
                    "enabled": False,
                    "project": "rl-dialogue",
                    "entity": None,
                    "tags": ["rl", "dialogue", "ppo"]
                },
                "console": {
                    "enabled": True,
                    "level": "INFO"
                }
            },
            
            # Model settings
            "model": {
                "save_dir": "models",
                "load_path": None,
                "checkpoint_freq": 100
            },
            
            # Environment-specific settings
            "dialogue_env": {
                "user_goal": {"food": "pizza", "service": "delivery"},
                "utterances": [
                    "What food do you want?",
                    "Dine in or delivery?",
                    "Thanks for your order.",
                    "Do you want sushi?",
                    "Pickup or delivery?",
                    "Goodbye."
                ],
                "max_turns": 10
            },
            
            "gridworld_env": {
                "size": 5,
                "start_pos": [0, 0],
                "goal_pos": [4, 4],
                "obstacles": [[1, 1], [2, 2], [3, 1]]
            },
            
            "bandit_env": {
                "n_arms": 10,
                "reward_distributions": None  # Will be randomly generated if None
            },
            
            # Evaluation settings
            "evaluation": {
                "num_episodes": 100,
                "deterministic": True,
                "render": False
            }
        }
        
        if OMEGACONF_AVAILABLE:
            return OmegaConf.create(default_config)
        else:
            return DictConfig(default_config)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key."""
        if OMEGACONF_AVAILABLE:
            return OmegaConf.select(self.config, key, default=default)
        else:
            # Simple fallback for nested key access
            keys = key.split('.')
            value = self.config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            return value
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key."""
        if OMEGACONF_AVAILABLE:
            OmegaConf.set(self.config, key, value)
        else:
            # Simple fallback for nested key setting
            keys = key.split('.')
            config = self.config
            for k in keys[:-1]:
                if k not in config:
                    config[k] = {}
                config = config[k]
            config[keys[-1]] = value
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        if OMEGACONF_AVAILABLE:
            self.config = OmegaConf.merge(self.config, updates)
        else:
            # Simple fallback for merging
            def deep_update(d, u):
                for k, v in u.items():
                    if isinstance(v, dict):
                        d[k] = deep_update(d.get(k, {}), v)
                    else:
                        d[k] = v
                return d
            self.config = deep_update(self.config, updates)
    
    def save(self, path: Optional[str] = None) -> None:
        """Save configuration to file."""
        save_path = path or self.config_path
        if save_path:
            with open(save_path, 'w') as f:
                if OMEGACONF_AVAILABLE:
                    yaml.dump(OmegaConf.to_yaml(self.config), f)
                else:
                    yaml.dump(self.config, f)
    
    def get_device(self) -> torch.device:
        """Get PyTorch device based on configuration."""
        device_str = self.get("training.device", "auto")
        
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        else:
            return torch.device(device_str)
    
    def get_env_config(self) -> Dict[str, Any]:
        """Get environment-specific configuration."""
        env_type = self.get("env.type", "dialogue")
        return self.get(f"{env_type}_env", {})
    
    def get_agent_config(self) -> Dict[str, Any]:
        """Get agent configuration."""
        return self.get("agent", {})
    
    def get_training_config(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self.get("training", {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get("logging", {})
    
    def validate(self) -> bool:
        """Validate configuration."""
        try:
            # Check required fields
            required_fields = [
                "env.name",
                "env.type",
                "agent.type",
                "training.num_episodes"
            ]
            
            for field in required_fields:
                if self.get(field) is None:
                    raise ValueError(f"Required field '{field}' is missing")
            
            # Validate environment type
            env_type = self.get("env.type")
            valid_env_types = ["dialogue", "gridworld", "cartpole", "bandit"]
            if env_type not in valid_env_types:
                raise ValueError(f"Invalid environment type: {env_type}")
            
            # Validate agent type
            agent_type = self.get("agent.type")
            valid_agent_types = ["ppo", "dqn", "rainbow_dqn"]
            if agent_type not in valid_agent_types:
                raise ValueError(f"Invalid agent type: {agent_type}")
            
            # Validate numeric ranges
            if self.get("agent.lr", 0) <= 0:
                raise ValueError("Learning rate must be positive")
            
            if not 0 <= self.get("agent.gamma", 0) <= 1:
                raise ValueError("Gamma must be between 0 and 1")
            
            if self.get("training.num_episodes", 0) <= 0:
                raise ValueError("Number of episodes must be positive")
            
            return True
            
        except Exception as e:
            print(f"Configuration validation failed: {e}")
            return False
    
    def __str__(self) -> str:
        """String representation of configuration."""
        if OMEGACONF_AVAILABLE:
            return OmegaConf.to_yaml(self.config)
        else:
            return yaml.dump(self.config, default_flow_style=False)


def load_config(config_path: str) -> ConfigManager:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ConfigManager instance
    """
    return ConfigManager(config_path)


def create_config_file(config_path: str, config: Optional[Dict[str, Any]] = None) -> None:
    """
    Create a configuration file.
    
    Args:
        config_path: Path where to save the configuration
        config: Optional configuration dictionary to save
    """
    config_manager = ConfigManager()
    
    if config:
        config_manager.update(config)
    
    config_manager.save(config_path)
    print(f"Configuration saved to {config_path}")


def get_default_config() -> DictConfig:
    """Get default configuration."""
    config_manager = ConfigManager()
    return config_manager.config


# Predefined configuration templates
TEMPLATES = {
    "dialogue_ppo": {
        "env": {
            "name": "dialogue",
            "type": "dialogue"
        },
        "agent": {
            "type": "ppo",
            "lr": 3e-4,
            "gamma": 0.99,
            "eps_clip": 0.2,
            "k_epochs": 4
        },
        "training": {
            "num_episodes": 1000,
            "eval_freq": 100
        }
    },
    
    "gridworld_dqn": {
        "env": {
            "name": "gridworld",
            "type": "gridworld"
        },
        "agent": {
            "type": "dqn",
            "lr": 1e-3,
            "gamma": 0.99,
            "epsilon": 1.0,
            "epsilon_decay": 0.995
        },
        "training": {
            "num_episodes": 2000,
            "eval_freq": 200
        }
    },
    
    "cartpole_rainbow": {
        "env": {
            "name": "cartpole",
            "type": "cartpole"
        },
        "agent": {
            "type": "rainbow_dqn",
            "lr": 1e-3,
            "gamma": 0.99,
            "epsilon": 1.0,
            "epsilon_decay": 0.995,
            "n_atoms": 51,
            "v_min": -10.0,
            "v_max": 10.0
        },
        "training": {
            "num_episodes": 1000,
            "eval_freq": 100
        }
    }
}


def create_template_config(template_name: str, output_path: str) -> None:
    """
    Create a configuration file from a template.
    
    Args:
        template_name: Name of the template to use
        output_path: Path where to save the configuration
    """
    if template_name not in TEMPLATES:
        raise ValueError(f"Unknown template: {template_name}")
    
    template = TEMPLATES[template_name]
    create_config_file(output_path, template)
    print(f"Configuration template '{template_name}' saved to {output_path}")


if __name__ == "__main__":
    # Test configuration manager
    print("Testing Configuration Manager:")
    
    # Create default config
    config_manager = ConfigManager()
    print("Default configuration:")
    print(config_manager)
    
    # Test validation
    print(f"Configuration valid: {config_manager.validate()}")
    
    # Test device selection
    print(f"Selected device: {config_manager.get_device()}")
    
    # Test template creation
    print("\nCreating template configurations:")
    for template_name in TEMPLATES.keys():
        output_path = f"configs/{template_name}_config.yaml"
        create_template_config(template_name, output_path)
