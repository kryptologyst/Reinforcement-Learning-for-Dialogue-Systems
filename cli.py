#!/usr/bin/env python3
"""
Command-line interface for RL dialogue systems.

This script provides easy access to training, evaluation, and visualization
functionality through command-line arguments.
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.train import RLTrainer
from src.utils.config import ConfigManager, create_template_config, TEMPLATES


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="RL Dialogue Systems - Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train PPO agent on dialogue environment
  python cli.py train --env dialogue --agent ppo --episodes 1000

  # Train DQN agent on GridWorld with custom config
  python cli.py train --config configs/gridworld_dqn_config.yaml

  # Create configuration template
  python cli.py config --template dialogue_ppo --output my_config.yaml

  # List available templates
  python cli.py config --list-templates

  # Launch Streamlit UI
  python cli.py ui

  # Run tests
  python cli.py test
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train RL agents')
    train_parser.add_argument('--config', type=str, help='Path to configuration file')
    train_parser.add_argument('--env', type=str, choices=['dialogue', 'gridworld', 'cartpole', 'bandit'],
                             help='Environment type')
    train_parser.add_argument('--agent', type=str, choices=['ppo', 'dqn', 'rainbow_dqn'],
                             help='Agent type')
    train_parser.add_argument('--episodes', type=int, help='Number of training episodes')
    train_parser.add_argument('--lr', type=float, help='Learning rate')
    train_parser.add_argument('--gamma', type=float, help='Discount factor')
    train_parser.add_argument('--seed', type=int, help='Random seed')
    
    # Config command
    config_parser = subparsers.add_parser('config', help='Configuration management')
    config_parser.add_argument('--template', type=str, help='Configuration template name')
    config_parser.add_argument('--output', type=str, help='Output configuration file path')
    config_parser.add_argument('--list-templates', action='store_true', help='List available templates')
    
    # UI command
    ui_parser = subparsers.add_parser('ui', help='Launch Streamlit UI')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run tests')
    test_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    test_parser.add_argument('--coverage', action='store_true', help='Run with coverage')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained models')
    eval_parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    eval_parser.add_argument('--episodes', type=int, default=100, help='Number of evaluation episodes')
    eval_parser.add_argument('--render', action='store_true', help='Render during evaluation')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_command(args)
    elif args.command == 'config':
        config_command(args)
    elif args.command == 'ui':
        ui_command()
    elif args.command == 'test':
        test_command(args)
    elif args.command == 'eval':
        eval_command(args)
    else:
        parser.print_help()


def train_command(args):
    """Handle train command."""
    print("🚀 Starting RL training...")
    
    try:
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
        if args.seed:
            import torch
            import numpy as np
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
        
        # Start training
        trainer.train()
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        sys.exit(1)


def config_command(args):
    """Handle config command."""
    if args.list_templates:
        print("📋 Available Configuration Templates:")
        for template_name in TEMPLATES.keys():
            print(f"  • {template_name}")
        return
    
    if not args.template:
        print("❌ Template name required. Use --list-templates to see available options.")
        sys.exit(1)
    
    if not args.output:
        args.output = f"configs/{args.template}_config.yaml"
    
    try:
        create_template_config(args.template, args.output)
        print(f"✅ Configuration template '{args.template}' saved to {args.output}")
    except Exception as e:
        print(f"❌ Failed to create configuration: {e}")
        sys.exit(1)


def ui_command():
    """Handle UI command."""
    print("🌐 Launching Streamlit UI...")
    
    try:
        import subprocess
        import sys
        
        # Launch Streamlit app
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 
            'src/ui/streamlit_app.py'
        ])
    except Exception as e:
        print(f"❌ Failed to launch UI: {e}")
        print("Make sure Streamlit is installed: pip install streamlit")
        sys.exit(1)


def test_command(args):
    """Handle test command."""
    print("🧪 Running tests...")
    
    try:
        import subprocess
        import sys
        
        cmd = [sys.executable, '-m', 'pytest', 'tests/']
        
        if args.verbose:
            cmd.append('-v')
        
        if args.coverage:
            cmd.extend(['--cov=src', '--cov-report=html'])
        
        subprocess.run(cmd)
        
    except Exception as e:
        print(f"❌ Tests failed: {e}")
        sys.exit(1)


def eval_command(args):
    """Handle eval command."""
    print(f"📊 Evaluating model: {args.model}")
    
    try:
        import torch
        
        # Load model
        checkpoint = torch.load(args.model)
        print(f"Model trained for {checkpoint['episode']} episodes")
        
        # Create environment and agent based on config
        config = checkpoint['config']
        trainer = RLTrainer()
        trainer.config.update(config)
        
        # Recreate environment and agent
        trainer.env = trainer._create_environment()
        trainer.agent = trainer._create_agent()
        
        # Load agent weights
        if 'agent_state_dict' in checkpoint:
            trainer.agent.q_network.load_state_dict(checkpoint['agent_state_dict'])
        elif 'policy_state_dict' in checkpoint:
            trainer.agent.policy.load_state_dict(checkpoint['policy_state_dict'])
            trainer.agent.value.load_state_dict(checkpoint['value_state_dict'])
        
        # Run evaluation
        eval_rewards, eval_lengths, eval_info = trainer.evaluate(args.episodes)
        
        print(f"📈 Evaluation Results:")
        print(f"  Mean Reward: {eval_info['mean_reward']:.3f}")
        print(f"  Std Reward: {eval_info['std_reward']:.3f}")
        print(f"  Success Rate: {eval_info['success_rate']:.3f}")
        print(f"  Mean Length: {eval_info['mean_length']:.1f}")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
