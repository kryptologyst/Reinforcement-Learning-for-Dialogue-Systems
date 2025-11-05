#!/usr/bin/env python3
"""
Quick Start Script for RL Dialogue Systems

This script provides a simple way to get started with the RL dialogue system
without needing to install all dependencies.
"""

import sys
import os
import subprocess

def check_dependencies():
    """Check if required dependencies are available."""
    required_packages = ['torch', 'numpy', 'matplotlib']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    return missing_packages

def install_dependencies():
    """Install basic dependencies."""
    print("Installing basic dependencies...")
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'torch', 'numpy', 'matplotlib'])

def run_basic_example():
    """Run a basic example to test the system."""
    print("Running basic example...")
    
    # Add src to path
    sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        from src.envs.dialogue_env import create_dialogue_env
        from src.agents.modern_agents import create_ppo_agent
        
        # Create environment and agent
        env = create_dialogue_env()
        agent = create_ppo_agent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n
        )
        
        print("✅ Environment and agent created successfully!")
        print(f"Environment: {env.__class__.__name__}")
        print(f"Agent: {agent.__class__.__name__}")
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
        
        # Test one episode
        state, _ = env.reset()
        print(f"\nInitial state: {state}")
        
        for step in range(3):
            action, log_prob, value = agent.get_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            print(f"Step {step + 1}: Action {action} - '{env.utterances[action]}'")
            print(f"  Reward: {reward:.3f}, State: {next_state}")
            
            state = next_state
            if terminated or truncated:
                break
        
        env.close()
        print("\n🎉 Basic example completed successfully!")
        
    except Exception as e:
        print(f"❌ Error running basic example: {e}")
        return False
    
    return True

def main():
    """Main function."""
    print("🚀 RL Dialogue Systems - Quick Start")
    print("=" * 50)
    
    # Check dependencies
    missing = check_dependencies()
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        response = input("Would you like to install them? (y/n): ")
        if response.lower() == 'y':
            install_dependencies()
        else:
            print("Please install the required dependencies manually:")
            print("pip install torch numpy matplotlib")
            return
    
    # Run basic example
    if run_basic_example():
        print("\n📚 Next Steps:")
        print("1. Install full dependencies: pip install -r requirements.txt")
        print("2. Run training: python src/train.py --env dialogue --agent ppo --episodes 100")
        print("3. Launch UI: python cli.py ui")
        print("4. Run tests: python cli.py test")
        print("5. Explore notebooks: jupyter notebook notebooks/")
        
        print("\n🎯 Available Commands:")
        print("• python cli.py train --env dialogue --agent ppo")
        print("• python cli.py config --list-templates")
        print("• python cli.py ui")
        print("• python cli.py test")
        
        print("\n📖 Documentation:")
        print("• README.md - Complete project documentation")
        print("• src/ - Source code with detailed docstrings")
        print("• configs/ - Configuration templates")
        print("• tests/ - Unit tests")
    else:
        print("❌ Basic example failed. Please check your installation.")

if __name__ == "__main__":
    main()
