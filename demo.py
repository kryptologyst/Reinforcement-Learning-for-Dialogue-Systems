#!/usr/bin/env python3
"""
Demo Script for RL Dialogue Systems

This script demonstrates the key features of the modernized RL dialogue system.
"""

import sys
import os
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def print_banner():
    """Print project banner."""
    print("=" * 60)
    print("🤖 REINFORCEMENT LEARNING FOR DIALOGUE SYSTEMS")
    print("   Modernized & Enhanced Framework")
    print("=" * 60)

def demo_environment():
    """Demonstrate environment creation."""
    print("\n🎯 DEMO 1: Environment Creation")
    print("-" * 40)
    
    try:
        from src.envs.dialogue_env import create_dialogue_env
        
        env = create_dialogue_env(render_mode="human")
        print(f"✅ Created {env.__class__.__name__}")
        print(f"   Action space: {env.action_space}")
        print(f"   Observation space: {env.observation_space}")
        print(f"   User goal: {env.user_goal}")
        print(f"   Available utterances: {len(env.utterances)} actions")
        
        env.close()
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_agent():
    """Demonstrate agent creation."""
    print("\n🧠 DEMO 2: Agent Creation")
    print("-" * 40)
    
    try:
        from src.envs.dialogue_env import create_dialogue_env
        from src.agents.modern_agents import create_ppo_agent
        
        env = create_dialogue_env()
        agent = create_ppo_agent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n
        )
        
        print(f"✅ Created {agent.__class__.__name__}")
        print(f"   State dimension: {env.observation_space.shape[0]}")
        print(f"   Action dimension: {env.action_space.n}")
        print(f"   Learning rate: {agent.lr}")
        print(f"   Discount factor: {agent.gamma}")
        
        env.close()
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_training():
    """Demonstrate quick training."""
    print("\n🚀 DEMO 3: Quick Training")
    print("-" * 40)
    
    try:
        from src.envs.dialogue_env import create_dialogue_env
        from src.agents.modern_agents import create_ppo_agent
        
        env = create_dialogue_env()
        agent = create_ppo_agent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n
        )
        
        print("Training for 5 episodes...")
        episode_rewards = []
        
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
            
            agent.update()
            episode_rewards.append(episode_reward)
            print(f"   Episode {episode + 1}: Reward = {episode_reward:.3f}")
        
        avg_reward = sum(episode_rewards) / len(episode_rewards)
        print(f"✅ Average reward: {avg_reward:.3f}")
        
        env.close()
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_configuration():
    """Demonstrate configuration system."""
    print("\n⚙️ DEMO 4: Configuration System")
    print("-" * 40)
    
    try:
        from src.utils.config import ConfigManager
        
        config_manager = ConfigManager()
        
        print(f"✅ Configuration loaded")
        print(f"   Environment type: {config_manager.get('env.type')}")
        print(f"   Agent type: {config_manager.get('agent.type')}")
        print(f"   Learning rate: {config_manager.get('agent.lr')}")
        print(f"   Device: {config_manager.get_device()}")
        print(f"   Configuration valid: {config_manager.validate()}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def demo_other_environments():
    """Demonstrate other environments."""
    print("\n🎮 DEMO 5: Other Environments")
    print("-" * 40)
    
    try:
        from src.envs.mock_envs import (
            create_grid_world_env, 
            create_continuous_cartpole_env, 
            create_multi_armed_bandit_env
        )
        
        environments = {
            "GridWorld": create_grid_world_env(size=3),
            "CartPole": create_continuous_cartpole_env(),
            "Bandit": create_multi_armed_bandit_env(n_arms=5)
        }
        
        for name, env in environments.items():
            print(f"✅ {name}: {env.action_space} -> {env.observation_space}")
            env.close()
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    """Main demo function."""
    print_banner()
    
    demos = [
        ("Environment Creation", demo_environment),
        ("Agent Creation", demo_agent),
        ("Quick Training", demo_training),
        ("Configuration System", demo_configuration),
        ("Other Environments", demo_other_environments)
    ]
    
    success_count = 0
    
    for name, demo_func in demos:
        try:
            if demo_func():
                success_count += 1
        except KeyboardInterrupt:
            print(f"\n⏹️ Demo interrupted by user")
            break
        except Exception as e:
            print(f"❌ Demo failed: {e}")
    
    print("\n" + "=" * 60)
    print(f"🎉 DEMO COMPLETED: {success_count}/{len(demos)} demos successful")
    print("=" * 60)
    
    if success_count == len(demos):
        print("\n🚀 All demos successful! The RL dialogue system is ready to use.")
        print("\n📚 Next Steps:")
        print("   • Run: python cli.py train --env dialogue --agent ppo --episodes 100")
        print("   • Launch UI: python cli.py ui")
        print("   • Explore notebooks: jupyter notebook notebooks/")
        print("   • Read documentation: README.md")
    else:
        print(f"\n⚠️ {len(demos) - success_count} demos failed. Check dependencies:")
        print("   • Install: pip install -r requirements.txt")
        print("   • Or run: python quick_start.py")

if __name__ == "__main__":
    main()
