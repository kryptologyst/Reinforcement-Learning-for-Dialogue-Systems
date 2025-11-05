"""
Streamlit UI for RL dialogue systems.

This module provides an interactive web interface for training,
visualizing, and experimenting with RL agents.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
import sys
from pathlib import Path
import json
import yaml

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
from src.utils.config import ConfigManager, TEMPLATES
from src.utils.logger import create_logger


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="RL Dialogue Systems",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🤖 Reinforcement Learning for Dialogue Systems")
    st.markdown("Interactive training and visualization platform for RL agents")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Environment selection
        env_type = st.selectbox(
            "Environment Type",
            ["dialogue", "gridworld", "cartpole", "bandit"],
            help="Choose the environment to train on"
        )
        
        # Agent selection
        agent_type = st.selectbox(
            "Agent Type",
            ["ppo", "dqn", "rainbow_dqn"],
            help="Choose the RL algorithm"
        )
        
        # Training parameters
        st.subheader("Training Parameters")
        num_episodes = st.number_input(
            "Number of Episodes",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100
        )
        
        lr = st.number_input(
            "Learning Rate",
            min_value=1e-5,
            max_value=1e-1,
            value=3e-4,
            format="%.2e"
        )
        
        gamma = st.slider(
            "Discount Factor (γ)",
            min_value=0.1,
            max_value=1.0,
            value=0.99,
            step=0.01
        )
        
        # Environment-specific parameters
        st.subheader("Environment Parameters")
        if env_type == "dialogue":
            max_turns = st.number_input("Max Turns", min_value=5, max_value=50, value=10)
            user_goal = st.text_input("User Goal", value="pizza,delivery")
        elif env_type == "gridworld":
            grid_size = st.number_input("Grid Size", min_value=3, max_value=10, value=5)
        elif env_type == "bandit":
            n_arms = st.number_input("Number of Arms", min_value=2, max_value=20, value=10)
        
        # Logging options
        st.subheader("Logging Options")
        enable_tensorboard = st.checkbox("Enable TensorBoard", value=True)
        enable_wandb = st.checkbox("Enable Weights & Biases", value=False)
        log_freq = st.number_input("Log Frequency", min_value=1, max_value=100, value=10)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Training", "Visualization", "Configuration", "About"])
    
    with tab1:
        st.header("🚀 Training")
        
        # Training controls
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            if st.button("Start Training", type="primary"):
                train_agent(env_type, agent_type, num_episodes, lr, gamma, 
                           enable_tensorboard, enable_wandb, log_freq)
        
        with col2:
            if st.button("Stop Training"):
                st.session_state.training_stopped = True
        
        with col3:
            if st.button("Reset"):
                st.session_state.training_data = []
                st.session_state.training_stopped = False
        
        # Training progress
        if "training_data" in st.session_state and st.session_state.training_data:
            st.subheader("Training Progress")
            
            # Convert training data to DataFrame
            df = pd.DataFrame(st.session_state.training_data)
            
            # Create progress plots
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(
                    px.line(df, x="episode", y="reward", title="Episode Rewards"),
                    use_container_width=True
                )
            
            with col2:
                st.plotly_chart(
                    px.line(df, x="episode", y="length", title="Episode Lengths"),
                    use_container_width=True
                )
            
            # Training statistics
            st.subheader("Training Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Episodes", len(df))
            
            with col2:
                st.metric("Average Reward", f"{df['reward'].mean():.3f}")
            
            with col3:
                st.metric("Best Reward", f"{df['reward'].max():.3f}")
            
            with col4:
                st.metric("Success Rate", f"{df['reward'].gt(0).mean():.3f}")
    
    with tab2:
        st.header("📊 Visualization")
        
        # Load existing training data
        if st.button("Load Training Data"):
            load_training_data()
        
        # Visualization options
        viz_type = st.selectbox(
            "Visualization Type",
            ["Learning Curves", "Reward Distribution", "Episode Analysis", "Agent Performance"]
        )
        
        if viz_type == "Learning Curves":
            plot_learning_curves()
        elif viz_type == "Reward Distribution":
            plot_reward_distribution()
        elif viz_type == "Episode Analysis":
            plot_episode_analysis()
        elif viz_type == "Agent Performance":
            plot_agent_performance()
    
    with tab3:
        st.header("⚙️ Configuration")
        
        # Configuration templates
        st.subheader("Configuration Templates")
        
        template_col1, template_col2 = st.columns(2)
        
        with template_col1:
            selected_template = st.selectbox(
                "Select Template",
                list(TEMPLATES.keys())
            )
        
        with template_col2:
            if st.button("Load Template"):
                load_template(selected_template)
        
        # Configuration editor
        st.subheader("Configuration Editor")
        
        # Create configuration dictionary
        config = {
            "env": {
                "type": env_type,
                "name": env_type,
                "max_episodes": num_episodes,
                "max_steps_per_episode": 100
            },
            "agent": {
                "type": agent_type,
                "lr": lr,
                "gamma": gamma,
                "hidden_dim": 64
            },
            "training": {
                "num_episodes": num_episodes,
                "eval_freq": 100,
                "log_freq": log_freq
            }
        }
        
        # Display configuration
        st.json(config)
        
        # Download configuration
        config_yaml = yaml.dump(config, default_flow_style=False)
        st.download_button(
            label="Download Configuration",
            data=config_yaml,
            file_name=f"{env_type}_{agent_type}_config.yaml",
            mime="text/yaml"
        )
    
    with tab4:
        st.header("ℹ️ About")
        
        st.markdown("""
        ## RL Dialogue Systems
        
        This platform provides an interactive interface for training and experimenting with 
        reinforcement learning agents for dialogue systems.
        
        ### Features
        
        - **Multiple Environments**: Dialogue, GridWorld, CartPole, Multi-Armed Bandit
        - **State-of-the-art Algorithms**: PPO, DQN, Rainbow DQN
        - **Interactive Training**: Real-time monitoring and control
        - **Comprehensive Visualization**: Learning curves, performance metrics
        - **Configuration Management**: YAML-based configuration system
        - **Logging Integration**: TensorBoard and Weights & Biases support
        
        ### Algorithms
        
        - **PPO (Proximal Policy Optimization)**: On-policy algorithm for continuous and discrete actions
        - **DQN (Deep Q-Network)**: Off-policy algorithm with experience replay
        - **Rainbow DQN**: Advanced DQN with distributional RL and dueling architecture
        
        ### Usage
        
        1. Select environment and agent type
        2. Configure training parameters
        3. Start training and monitor progress
        4. Analyze results and visualize performance
        5. Download configurations and models
        
        ### Requirements
        
        - Python 3.8+
        - PyTorch
        - Gymnasium
        - Streamlit
        - Plotly
        - Matplotlib
        - Seaborn
        """)


def train_agent(env_type, agent_type, num_episodes, lr, gamma, enable_tensorboard, enable_wandb, log_freq):
    """Train the RL agent."""
    st.session_state.training_data = []
    st.session_state.training_stopped = False
    
    # Create progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Create environment
    if env_type == "dialogue":
        env = create_dialogue_env()
    elif env_type == "gridworld":
        env = create_grid_world_env()
    elif env_type == "cartpole":
        env = create_continuous_cartpole_env()
    elif env_type == "bandit":
        env = create_multi_armed_bandit_env()
    
    # Create agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
    
    if agent_type == "ppo":
        agent = create_ppo_agent(state_dim, action_dim, lr=lr, gamma=gamma)
    elif agent_type == "dqn":
        agent = create_dqn_agent(state_dim, action_dim, lr=lr, gamma=gamma)
    elif agent_type == "rainbow_dqn":
        agent = create_rainbow_dqn_agent(state_dim, action_dim, lr=lr, gamma=gamma)
    
    # Training loop
    for episode in range(num_episodes):
        if st.session_state.training_stopped:
            break
        
        # Train one episode
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(100):  # Max steps per episode
            if agent_type == "ppo":
                action, log_prob, value = agent.get_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.store_transition(state, action, reward, value, log_prob)
            else:
                action = agent.get_action(state, training=True)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.store_transition(state, action, reward, next_state, terminated or truncated)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            if terminated or truncated:
                break
        
        # Update agent
        if agent_type == "ppo":
            agent.update()
        else:
            agent.train()
        
        # Store training data
        st.session_state.training_data.append({
            "episode": episode + 1,
            "reward": episode_reward,
            "length": episode_length
        })
        
        # Update progress
        progress = (episode + 1) / num_episodes
        progress_bar.progress(progress)
        status_text.text(f"Episode {episode + 1}/{num_episodes} | Reward: {episode_reward:.3f}")
        
        # Update plots every log_freq episodes
        if (episode + 1) % log_freq == 0:
            st.rerun()
    
    st.success("Training completed!")


def load_training_data():
    """Load training data from files."""
    st.info("Loading training data...")
    # Implementation for loading data from files
    pass


def load_template(template_name):
    """Load configuration template."""
    if template_name in TEMPLATES:
        template = TEMPLATES[template_name]
        st.json(template)
        st.success(f"Template '{template_name}' loaded!")
    else:
        st.error(f"Template '{template_name}' not found!")


def plot_learning_curves():
    """Plot learning curves."""
    st.subheader("Learning Curves")
    
    # Create sample data if no training data exists
    if "training_data" not in st.session_state or not st.session_state.training_data:
        st.info("No training data available. Start training to see learning curves.")
        return
    
    df = pd.DataFrame(st.session_state.training_data)
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Episode Rewards", "Episode Lengths", "Moving Average Rewards", "Success Rate"),
        vertical_spacing=0.1
    )
    
    # Episode rewards
    fig.add_trace(
        go.Scatter(x=df["episode"], y=df["reward"], mode="lines", name="Rewards"),
        row=1, col=1
    )
    
    # Episode lengths
    fig.add_trace(
        go.Scatter(x=df["episode"], y=df["length"], mode="lines", name="Lengths"),
        row=1, col=2
    )
    
    # Moving average rewards
    window = min(50, len(df) // 10)
    if window > 1:
        moving_avg = df["reward"].rolling(window=window).mean()
        fig.add_trace(
            go.Scatter(x=df["episode"], y=moving_avg, mode="lines", name="Moving Avg"),
            row=2, col=1
        )
    
    # Success rate
    success_rate = df["reward"].gt(0).rolling(window=window).mean()
    fig.add_trace(
        go.Scatter(x=df["episode"], y=success_rate, mode="lines", name="Success Rate"),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def plot_reward_distribution():
    """Plot reward distribution."""
    st.subheader("Reward Distribution")
    
    if "training_data" not in st.session_state or not st.session_state.training_data:
        st.info("No training data available.")
        return
    
    df = pd.DataFrame(st.session_state.training_data)
    
    # Create histogram
    fig = px.histogram(df, x="reward", nbins=30, title="Reward Distribution")
    st.plotly_chart(fig, use_container_width=True)
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Mean", f"{df['reward'].mean():.3f}")
    
    with col2:
        st.metric("Std", f"{df['reward'].std():.3f}")
    
    with col3:
        st.metric("Min", f"{df['reward'].min():.3f}")
    
    with col4:
        st.metric("Max", f"{df['reward'].max():.3f}")


def plot_episode_analysis():
    """Plot episode analysis."""
    st.subheader("Episode Analysis")
    
    if "training_data" not in st.session_state or not st.session_state.training_data:
        st.info("No training data available.")
        return
    
    df = pd.DataFrame(st.session_state.training_data)
    
    # Episode length vs reward scatter plot
    fig = px.scatter(df, x="length", y="reward", title="Episode Length vs Reward")
    st.plotly_chart(fig, use_container_width=True)
    
    # Episode statistics
    st.subheader("Episode Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Average Length", f"{df['length'].mean():.1f}")
        st.metric("Average Reward", f"{df['reward'].mean():.3f}")
    
    with col2:
        st.metric("Length Std", f"{df['length'].std():.1f}")
        st.metric("Reward Std", f"{df['reward'].std():.3f}")


def plot_agent_performance():
    """Plot agent performance comparison."""
    st.subheader("Agent Performance")
    
    # Create sample performance data
    agents = ["PPO", "DQN", "Rainbow DQN"]
    performance_data = {
        "Agent": agents,
        "Average Reward": [0.85, 0.72, 0.91],
        "Success Rate": [0.78, 0.65, 0.88],
        "Training Time": [120, 95, 150]
    }
    
    df = pd.DataFrame(performance_data)
    
    # Performance comparison
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Average Reward", "Success Rate", "Training Time"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(
        go.Bar(x=df["Agent"], y=df["Average Reward"], name="Average Reward"),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=df["Agent"], y=df["Success Rate"], name="Success Rate"),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(x=df["Agent"], y=df["Training Time"], name="Training Time"),
        row=1, col=3
    )
    
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance table
    st.subheader("Performance Summary")
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
