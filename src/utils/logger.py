"""
Logging and monitoring system for RL experiments.

This module provides comprehensive logging capabilities including
TensorBoard integration, Weights & Biases support, and console logging.
"""

from typing import Dict, Any, Optional, Union, List
import os
import time
import json
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class Logger:
    """Main logger class for RL experiments."""
    
    def __init__(
        self,
        log_dir: str = "logs",
        experiment_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        enable_tensorboard: bool = True,
        enable_wandb: bool = False,
        enable_console: bool = True,
        log_level: str = "INFO"
    ):
        """
        Initialize the logger.
        
        Args:
            log_dir: Directory for log files
            experiment_name: Name of the experiment
            config: Configuration dictionary
            enable_tensorboard: Enable TensorBoard logging
            enable_wandb: Enable Weights & Biases logging
            enable_console: Enable console logging
            log_level: Logging level
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name or f"experiment_{int(time.time())}"
        self.config = config or {}
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize logging
        self._setup_logging(log_level)
        
        # Initialize TensorBoard
        self.tensorboard_writer = None
        if enable_tensorboard and TENSORBOARD_AVAILABLE:
            self._setup_tensorboard()
        
        # Initialize Weights & Biases
        self.wandb_run = None
        if enable_wandb and WANDB_AVAILABLE:
            self._setup_wandb()
        
        # Metrics storage
        self.metrics = {}
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_losses = []
        
        # Console logging
        self.console_logger = logging.getLogger("console")
        if enable_console:
            self._setup_console_logging()
    
    def _setup_logging(self, log_level: str) -> None:
        """Setup file logging."""
        log_file = self.log_dir / f"{self.experiment_name}.log"
        
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(self.experiment_name)
    
    def _setup_tensorboard(self) -> None:
        """Setup TensorBoard logging."""
        tb_dir = self.log_dir / "tensorboard" / self.experiment_name
        tb_dir.mkdir(parents=True, exist_ok=True)
        
        self.tensorboard_writer = SummaryWriter(str(tb_dir))
        self.logger.info(f"TensorBoard logging enabled: {tb_dir}")
    
    def _setup_wandb(self) -> None:
        """Setup Weights & Biases logging."""
        if not WANDB_AVAILABLE:
            self.logger.warning("Weights & Biases not available. Install with: pip install wandb")
            return
        
        # Initialize wandb run
        self.wandb_run = wandb.init(
            project=self.config.get("project", "rl-dialogue"),
            entity=self.config.get("entity"),
            name=self.experiment_name,
            config=self.config,
            tags=self.config.get("tags", ["rl", "dialogue"]),
            dir=str(self.log_dir)
        )
        
        self.logger.info(f"Weights & Biases logging enabled: {self.wandb_run.url}")
    
    def _setup_console_logging(self) -> None:
        """Setup console logging."""
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        
        self.console_logger.addHandler(console_handler)
        self.console_logger.setLevel(logging.INFO)
    
    def log_scalar(self, name: str, value: float, step: int) -> None:
        """
        Log a scalar value.
        
        Args:
            name: Name of the metric
            value: Value to log
            step: Step number
        """
        # Store in metrics
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append((step, value))
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(name, value, step)
        
        # Log to Weights & Biases
        if self.wandb_run:
            wandb.log({name: value}, step=step)
    
    def log_histogram(self, name: str, values: np.ndarray, step: int) -> None:
        """
        Log a histogram.
        
        Args:
            name: Name of the histogram
            values: Values to create histogram from
            step: Step number
        """
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        # Log to Weights & Biases
        if self.wandb_run:
            wandb.log({name: wandb.Histogram(values)}, step=step)
    
    def log_image(self, name: str, image: np.ndarray, step: int) -> None:
        """
        Log an image.
        
        Args:
            name: Name of the image
            image: Image array
            step: Step number
        """
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_image(name, image, step)
        
        # Log to Weights & Biases
        if self.wandb_run:
            wandb.log({name: wandb.Image(image)}, step=step)
    
    def log_text(self, name: str, text: str, step: int) -> None:
        """
        Log text.
        
        Args:
            name: Name of the text
            text: Text to log
            step: Step number
        """
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(name, text, step)
        
        # Log to Weights & Biases
        if self.wandb_run:
            wandb.log({name: text}, step=step)
    
    def log_episode(
        self, 
        episode: int, 
        reward: float, 
        length: int, 
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log episode information.
        
        Args:
            episode: Episode number
            reward: Episode reward
            length: Episode length
            info: Additional episode information
        """
        # Store episode data
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        
        # Log episode metrics
        self.log_scalar("episode/reward", reward, episode)
        self.log_scalar("episode/length", length, episode)
        
        # Log additional info
        if info:
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    self.log_scalar(f"episode/{key}", value, episode)
        
        # Log moving averages
        if len(self.episode_rewards) >= 10:
            avg_reward = np.mean(self.episode_rewards[-10:])
            avg_length = np.mean(self.episode_lengths[-10:])
            
            self.log_scalar("episode/avg_reward_10", avg_reward, episode)
            self.log_scalar("episode/avg_length_10", avg_length, episode)
        
        if len(self.episode_rewards) >= 100:
            avg_reward = np.mean(self.episode_rewards[-100:])
            avg_length = np.mean(self.episode_lengths[-100:])
            
            self.log_scalar("episode/avg_reward_100", avg_reward, episode)
            self.log_scalar("episode/avg_length_100", avg_length, episode)
    
    def log_training_step(
        self, 
        step: int, 
        loss: float, 
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log training step information.
        
        Args:
            step: Training step number
            loss: Training loss
            info: Additional training information
        """
        # Store training data
        self.training_losses.append(loss)
        
        # Log training metrics
        self.log_scalar("training/loss", loss, step)
        
        # Log additional info
        if info:
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    self.log_scalar(f"training/{key}", value, step)
    
    def log_evaluation(
        self, 
        episode: int, 
        eval_rewards: List[float], 
        eval_lengths: List[int],
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log evaluation results.
        
        Args:
            episode: Episode number
            eval_rewards: List of evaluation rewards
            eval_lengths: List of evaluation lengths
            info: Additional evaluation information
        """
        # Calculate evaluation metrics
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        mean_length = np.mean(eval_lengths)
        std_length = np.std(eval_lengths)
        
        # Log evaluation metrics
        self.log_scalar("evaluation/mean_reward", mean_reward, episode)
        self.log_scalar("evaluation/std_reward", std_reward, episode)
        self.log_scalar("evaluation/mean_length", mean_length, episode)
        self.log_scalar("evaluation/std_length", std_length, episode)
        
        # Log reward distribution
        self.log_histogram("evaluation/reward_distribution", np.array(eval_rewards), episode)
        self.log_histogram("evaluation/length_distribution", np.array(eval_lengths), episode)
        
        # Log additional info
        if info:
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    self.log_scalar(f"evaluation/{key}", value, episode)
    
    def create_plots(self, save_dir: Optional[str] = None) -> None:
        """
        Create and save training plots.
        
        Args:
            save_dir: Directory to save plots
        """
        if not self.episode_rewards:
            return
        
        save_dir = save_dir or str(self.log_dir / "plots")
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Create reward plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        episodes = range(1, len(self.episode_rewards) + 1)
        ax.plot(episodes, self.episode_rewards, alpha=0.3, label='Episode Rewards')
        
        # Add moving averages
        if len(self.episode_rewards) >= 10:
            window = min(100, len(self.episode_rewards) // 10)
            moving_avg = np.convolve(self.episode_rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window, len(self.episode_rewards) + 1), moving_avg, 
                   label=f'Moving Average ({window})', linewidth=2)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title(f'Training Progress - {self.experiment_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_rewards.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create length plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(episodes, self.episode_lengths, alpha=0.3, label='Episode Lengths')
        
        # Add moving averages
        if len(self.episode_lengths) >= 10:
            window = min(100, len(self.episode_lengths) // 10)
            moving_avg = np.convolve(self.episode_lengths, np.ones(window)/window, mode='valid')
            ax.plot(range(window, len(self.episode_lengths) + 1), moving_avg, 
                   label=f'Moving Average ({window})', linewidth=2)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Length')
        ax.set_title(f'Episode Lengths - {self.experiment_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'episode_lengths.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create loss plot if available
        if self.training_losses:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            steps = range(1, len(self.training_losses) + 1)
            ax.plot(steps, self.training_losses, alpha=0.7, label='Training Loss')
            
            ax.set_xlabel('Training Step')
            ax.set_ylabel('Loss')
            ax.set_title(f'Training Loss - {self.experiment_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'training_loss.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        self.logger.info(f"Plots saved to {save_dir}")
    
    def save_metrics(self, save_dir: Optional[str] = None) -> None:
        """
        Save metrics to JSON file.
        
        Args:
            save_dir: Directory to save metrics
        """
        save_dir = save_dir or str(self.log_dir)
        
        metrics_data = {
            "experiment_name": self.experiment_name,
            "config": self.config,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "training_losses": self.training_losses,
            "metrics": self.metrics,
            "timestamp": datetime.now().isoformat()
        }
        
        metrics_file = os.path.join(save_dir, f"{self.experiment_name}_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        self.logger.info(f"Metrics saved to {metrics_file}")
    
    def close(self) -> None:
        """Close all logging resources."""
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_run:
            wandb.finish()
        
        self.logger.info("Logger closed")


def create_logger(
    log_dir: str = "logs",
    experiment_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    enable_tensorboard: bool = True,
    enable_wandb: bool = False,
    enable_console: bool = True,
    log_level: str = "INFO"
) -> Logger:
    """
    Factory function to create a logger.
    
    Args:
        log_dir: Directory for log files
        experiment_name: Name of the experiment
        config: Configuration dictionary
        enable_tensorboard: Enable TensorBoard logging
        enable_wandb: Enable Weights & Biases logging
        enable_console: Enable console logging
        log_level: Logging level
        
    Returns:
        Logger instance
    """
    return Logger(
        log_dir=log_dir,
        experiment_name=experiment_name,
        config=config,
        enable_tensorboard=enable_tensorboard,
        enable_wandb=enable_wandb,
        enable_console=enable_console,
        log_level=log_level
    )


if __name__ == "__main__":
    # Test logger
    print("Testing Logger:")
    
    # Create test logger
    logger = create_logger(
        log_dir="test_logs",
        experiment_name="test_experiment",
        config={"test": "config"},
        enable_tensorboard=False,
        enable_wandb=False
    )
    
    # Test logging
    for i in range(10):
        reward = np.random.randn()
        length = np.random.randint(10, 100)
        
        logger.log_episode(i, reward, length, {"test_metric": i * 0.1})
        logger.log_training_step(i, np.random.randn(), {"test_loss": i * 0.01})
    
    # Test evaluation logging
    eval_rewards = np.random.randn(5)
    eval_lengths = np.random.randint(10, 100, 5)
    logger.log_evaluation(10, eval_rewards.tolist(), eval_lengths.tolist())
    
    # Create plots and save metrics
    logger.create_plots()
    logger.save_metrics()
    
    # Close logger
    logger.close()
    
    print("Logger test completed!")
