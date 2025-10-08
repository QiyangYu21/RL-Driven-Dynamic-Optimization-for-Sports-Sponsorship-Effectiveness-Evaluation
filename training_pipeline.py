"""
Training Pipeline for RL-Driven Sports Sponsorship Optimization
Complete training, evaluation, and deployment pipeline
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import wandb
import ray
from ray import tune
from ray.rllib.agents.sac import SACTrainer
import pickle
import json
import os
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from config import SystemConfig, TrainingConfig
from multimodal_encoder import MultiModalStateEncoder
from hierarchical_agents import HierarchicalAgent, MultiAgentCoordinator
from reward_engineering import RewardAggregator
from environment import SponsorshipEnvironment

class TrainingPipeline:
    """
    Complete training pipeline for sports sponsorship RL system
    """
    def __init__(self, config: SystemConfig, training_config: TrainingConfig):
        self.config = config
        self.training_config = training_config
        
        # Initialize environment
        self.env = SponsorshipEnvironment(config)
        self.eval_env = SponsorshipEnvironment(config)
        
        # Initialize agent
        self.agent = HierarchicalAgent(config, None)  # State encoder will be initialized
        self.multi_agent_coordinator = MultiAgentCoordinator(
            training_config.num_agents,
            config.state_dim,
            config.action_dim,
            config
        )
        
        # Initialize logging
        self.setup_logging()
        
        # Training metrics
        self.episode_rewards = []
        self.evaluation_scores = []
        self.best_reward = float('-inf')
        self.convergence_tracker = ConvergenceTracker()
        
        # Distributed training setup if multiple GPUs
        self.distributed = config.num_gpus > 1
        if self.distributed:
            self.setup_distributed_training()
        
    def setup_logging(self):
        """Setup logging infrastructure"""
        # Create directories
        os.makedirs(self.config.log_dir, exist_ok=True)
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        
        # TensorBoard
        if self.config.tensorboard:
            self.writer = SummaryWriter(
                os.path.join(self.config.log_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            )
        
        # Weights & Biases
        if self.config.wandb_project:
            wandb.init(
                project=self.config.wandb_project,
                config={
                    **self.config.__dict__,
                    **self.training_config.__dict__
                }
            )
        
        # CSV logger
        self.csv_logger = CSVLogger(os.path.join(self.config.log_dir, "training_log.csv"))
        
    def setup_distributed_training(self):
        """Setup distributed training with Ray"""
        ray.init(num_gpus=self.config.num_gpus)
        
    def train(self):
        """Main training loop"""
        print("Starting training pipeline...")
        print(f"Configuration: {self.config}")
        print(f"Training config: {self.training_config}")
        
        for episode in tqdm(range(self.training_config.num_episodes), desc="Training"):
            # Reset environment
            obs = self.env.reset()
            episode_reward = 0
            episode_losses = []
            
            # Episode loop
            for step in range(self.training_config.max_steps_per_episode):
                # Multi-level action selection
                state = torch.tensor(obs['state'], dtype=torch.float32)
                
                # Strategic decision (quarterly)
                if step % self.config.strategic_interval == 0:
                    strategic_action = self.agent.select_action(
                        state.unsqueeze(0), level='strategic'
                    )
                
                # Tactical decision (weekly)
                if step % self.config.tactical_interval == 0:
                    state_with_strategic = torch.cat([
                        state,
                        torch.tensor(strategic_action).flatten()
                    ])
                    tactical_action = self.agent.select_action(
                        state_with_strategic.unsqueeze(0), level='tactical'
                    )
                
                # Operational decision (real-time)
                state_with_tactical = torch.cat([
                    state,
                    torch.tensor(tactical_action).flatten()
                ])
                action = self.agent.select_action(
                    state_with_tactical.unsqueeze(0), level='operational'
                )
                
                # Multi-agent coordination
                if self.training_config.num_agents > 1:
                    agent_states = state.unsqueeze(0).repeat(
                        self.training_config.num_agents, 1
                    ).unsqueeze(0)
                    coordinated_actions, _ = self.multi_agent_coordinator(
                        agent_states, deterministic=False
                    )
                    action = coordinated_actions[0, 0].detach().numpy()
                
                # Environment step
                next_obs, reward, done, info = self.env.step(action)
                
                # Store experience
                self.store_experience(obs, action, reward, next_obs, done, info)
                
                # Update networks
                if len(self.agent.operational_buffer) >= self.config.batch_size:
                    losses = self.agent.update_hierarchy(self.config.batch_size)
                    episode_losses.append(losses)
                
                # Update state
                obs = next_obs
                episode_reward += reward
                
                if done:
                    break
            
            # Episode complete
            self.episode_rewards.append(episode_reward)
            
            # Logging
            self.log_episode(episode, episode_reward, episode_losses)
            
            # Evaluation
            if episode % self.training_config.eval_interval == 0:
                eval_score = self.evaluate()
                self.evaluation_scores.append(eval_score)
                
                # Save best model
                if eval_score > self.best_reward:
                    self.best_reward = eval_score
                    self.save_checkpoint(episode, is_best=True)
            
            # Regular checkpoint
            if episode % self.training_config.checkpoint_interval == 0:
                self.save_checkpoint(episode)
            
            # Curriculum learning progression
            if self.check_curriculum_advancement(episode_reward):
                self.advance_curriculum()
            
            # Early stopping check
            if self.convergence_tracker.check_convergence(self.episode_rewards):
                print(f"Converged at episode {episode}")
                break
        
        # Training complete
        self.finalize_training()
        
    def store_experience(self, obs, action, reward, next_obs, done, info):
        """Store experience in replay buffers"""
        from hierarchical_agents import Experience
        
        state = obs['state']
        next_state = next_obs['state']
        
        # Create experience tuple
        exp = Experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            goal=None,  # Will be set by hierarchical agent
            info=info
        )
        
        # Store in appropriate buffers
        self.agent.operational_buffer.push(exp)
        
        # Store tactical and strategic experiences at appropriate intervals
        if self.env.current_step % self.config.tactical_interval == 0:
            self.agent.tactical_buffer.push(exp)
        
        if self.env.current_step % self.config.strategic_interval == 0:
            self.agent.strategic_buffer.push(exp)
    
    def evaluate(self):
        """Evaluate agent performance"""
        print("\nEvaluating agent...")
        eval_rewards = []
        eval_metrics = {
            'roi': [],
            'engagement': [],
            'sentiment': [],
            'market_share': []
        }
        
        for eval_episode in range(10):  # 10 evaluation episodes
            obs = self.eval_env.reset()
            episode_reward = 0
            
            for step in range(self.training_config.max_steps_per_episode):
                state = torch.tensor(obs['state'], dtype=torch.float32)
                
                # Deterministic action selection for evaluation
                action = self.agent.select_action(
                    state.unsqueeze(0), 
                    level='operational',
                    deterministic=True
                )
                
                obs, reward, done, info = self.eval_env.step(action)
                episode_reward += reward
                
                # Collect metrics
                if 'metrics' in info:
                    eval_metrics['roi'].append(info['metrics']['roi'])
                    eval_metrics['engagement'].append(info['metrics']['engagement'])
                    eval_metrics['sentiment'].append(info['metrics']['sentiment'])
                if 'market_share' in info:
                    eval_metrics['market_share'].append(info['market_share'])
                
                if done:
                    break
            
            eval_rewards.append(episode_reward)
        
        # Calculate evaluation statistics
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        
        eval_results = {
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'mean_roi': np.mean(eval_metrics['roi']),
            'mean_engagement': np.mean(eval_metrics['engagement']),
            'mean_sentiment': np.mean(eval_metrics['sentiment']),
            'mean_market_share': np.mean(eval_metrics['market_share'])
        }
        
        print(f"Evaluation Results: {eval_results}")
        
        # Log evaluation results
        if self.config.wandb_project:
            wandb.log(eval_results)
        
        return mean_reward
    
    def log_episode(self, episode, reward, losses):
        """Log episode metrics"""
        # Calculate average losses
        avg_losses = {}
        if losses:
            for level in ['strategic', 'tactical', 'operational']:
                if level in losses[0]:
                    level_losses = [l[level] for l in losses if level in l]
                    if level_losses:
                        avg_losses[f'{level}_critic_loss'] = np.mean(
                            [l['critic1_loss'] for l in level_losses]
                        )
                        avg_losses[f'{level}_actor_loss'] = np.mean(
                            [l['actor_loss'] for l in level_losses]
                        )
                        avg_losses[f'{level}_alpha'] = np.mean(
                            [l['alpha'] for l in level_losses]
                        )
        
        # TensorBoard logging
        if self.config.tensorboard:
            self.writer.add_scalar('Training/Episode_Reward', reward, episode)
            for key, value in avg_losses.items():
                self.writer.add_scalar(f'Training/{key}', value, episode)
        
        # W&B logging
        if self.config.wandb_project:
            wandb.log({
                'episode': episode,
                'episode_reward': reward,
                **avg_losses
            })
        
        # CSV logging
        self.csv_logger.log({
            'episode': episode,
            'reward': reward,
            **avg_losses
        })
    
    def save_checkpoint(self, episode, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'episode': episode,
            'agent_state_dict': self.agent.state_dict(),
            'coordinator_state_dict': self.multi_agent_coordinator.state_dict(),
            'config': self.config,
            'training_config': self.training_config,
            'episode_rewards': self.episode_rewards,
            'evaluation_scores': self.evaluation_scores,
            'best_reward': self.best_reward
        }
        
        if is_best:
            path = os.path.join(self.config.checkpoint_dir, 'best_model.pth')
        else:
            path = os.path.join(self.config.checkpoint_dir, f'checkpoint_episode_{episode}.pth')
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """Load model from checkpoint"""
        checkpoint = torch.load(path)
        
        self.agent.load_state_dict(checkpoint['agent_state_dict'])
        self.multi_agent_coordinator.load_state_dict(checkpoint['coordinator_state_dict'])
        self.episode_rewards = checkpoint['episode_rewards']
        self.evaluation_scores = checkpoint['evaluation_scores']
        self.best_reward = checkpoint['best_reward']
        
        print(f"Loaded checkpoint from episode {checkpoint['episode']}")
        
        return checkpoint['episode']
    
    def check_curriculum_advancement(self, episode_reward):
        """Check if curriculum should advance"""
        recent_rewards = self.episode_rewards[-100:]
        if len(recent_rewards) >= 100:
            mean_reward = np.mean(recent_rewards)
            threshold = 0.7 * self.env.reward_aggregator.reward_statistics['max']
            return mean_reward >= threshold
        return False
    
    def advance_curriculum(self):
        """Advance curriculum learning stage"""
        advanced = self.env.reward_aggregator.curriculum.advance_stage(True)
        if advanced:
            print(f"Advanced to curriculum stage {self.env.reward_aggregator.curriculum.current_stage}")
    
    def finalize_training(self):
        """Finalize training and generate reports"""
        print("\nFinalizing training...")
        
        # Generate training report
        report = TrainingReport(
            self.episode_rewards,
            self.evaluation_scores,
            self.config,
            self.training_config
        )
        report.generate()
        
        # Close logging
        if self.config.tensorboard:
            self.writer.close()
        
        if self.config.wandb_project:
            wandb.finish()
        
        # Clean up Ray if distributed
        if self.distributed:
            ray.shutdown()
        
        print("Training complete!")

class ConvergenceTracker:
    """Track and detect convergence of training"""
    def __init__(self, patience=20, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = float('-inf')
        self.counter = 0
        
    def check_convergence(self, rewards):
        """Check if training has converged"""
        if len(rewards) < 100:
            return False
        
        recent_mean = np.mean(rewards[-100:])
        
        if recent_mean > self.best_score + self.min_delta:
            self.best_score = recent_mean
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience

class CSVLogger:
    """CSV logging for training metrics"""
    def __init__(self, filepath):
        self.filepath = filepath
        self.data = []
        
    def log(self, metrics):
        """Log metrics to CSV"""
        self.data.append(metrics)
        
        # Write to file periodically
        if len(self.data) % 10 == 0:
            df = pd.DataFrame(self.data)
            df.to_csv(self.filepath, index=False)

class TrainingReport:
    """Generate comprehensive training report"""
    def __init__(self, episode_rewards, evaluation_scores, config, training_config):
        self.episode_rewards = episode_rewards
        self.evaluation_scores = evaluation_scores
        self.config = config
        self.training_config = training_config
        
    def generate(self):
        """Generate training report with visualizations"""
        # Create report directory
        report_dir = os.path.join(self.config.log_dir, 'training_report')
        os.makedirs(report_dir, exist_ok=True)
        
        # Plot training curves
        self.plot_training_curves(report_dir)
        
        # Generate statistics
        self.generate_statistics(report_dir)
        
        # Generate hyperparameter summary
        self.generate_hyperparameter_summary(report_dir)
        
    def plot_training_curves(self, report_dir):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        
        # Moving average
        window = 100
        if len(self.episode_rewards) >= window:
            moving_avg = pd.Series(self.episode_rewards).rolling(window).mean()
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title(f'Moving Average (window={window})')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Average Reward')
        
        # Evaluation scores
        if self.evaluation_scores:
            eval_episodes = list(range(0, len(self.evaluation_scores) * self.training_config.eval_interval,
                                      self.training_config.eval_interval))
            axes[1, 0].plot(eval_episodes, self.evaluation_scores, 'ro-')
            axes[1, 0].set_title('Evaluation Scores')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Evaluation Score')
        
        # Reward distribution
        axes[1, 1].hist(self.episode_rewards, bins=50, edgecolor='black')
        axes[1, 1].set_title('Reward Distribution')
        axes[1, 1].set_xlabel('Reward')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(os.path.join(report_dir, 'training_curves.png'), dpi=300)
        plt.close()
        
    def generate_statistics(self, report_dir):
        """Generate training statistics"""
        stats = {
            'Total Episodes': len(self.episode_rewards),
            'Mean Reward': np.mean(self.episode_rewards),
            'Std Reward': np.std(self.episode_rewards),
            'Max Reward': np.max(self.episode_rewards),
            'Min Reward': np.min(self.episode_rewards),
            'Final 100 Episodes Mean': np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else 'N/A',
            'Best Evaluation Score': np.max(self.evaluation_scores) if self.evaluation_scores else 'N/A'
        }
        
        # Save statistics
        with open(os.path.join(report_dir, 'statistics.json'), 'w') as f:
            json.dump(stats, f, indent=4)
        
    def generate_hyperparameter_summary(self, report_dir):
        """Generate hyperparameter summary"""
        summary = {
            'System Config': self.config.__dict__,
            'Training Config': self.training_config.__dict__
        }
        
        with open(os.path.join(report_dir, 'hyperparameters.json'), 'w') as f:
            json.dump(summary, f, indent=4, default=str)

class ModelDeployment:
    """Deploy trained model for production use"""
    def __init__(self, model_path, config):
        self.config = config
        self.agent = self.load_model(model_path)
        self.setup_inference_optimization()
        
    def load_model(self, model_path):
        """Load trained model"""
        checkpoint = torch.load(model_path, map_location=self.config.device)
        
        agent = HierarchicalAgent(self.config, None)
        agent.load_state_dict(checkpoint['agent_state_dict'])
        agent.eval()
        
        return agent
    
    def setup_inference_optimization(self):
        """Optimize model for inference"""
        # Quantization for edge deployment
        if self.config.edge_deployment:
            self.agent = torch.quantization.quantize_dynamic(
                self.agent, {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.qint8
            )
        
        # JIT compilation
        example_input = torch.randn(1, self.config.state_dim)
        self.agent = torch.jit.trace(self.agent.operational_agent.actor['shared'], example_input)
        
    def predict(self, state):
        """Make prediction for given state"""
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            action = self.agent.select_action(state_tensor, deterministic=True)
        
        return action
    
    def batch_predict(self, states):
        """Batch prediction for multiple states"""
        with torch.no_grad():
            states_tensor = torch.tensor(states, dtype=torch.float32)
            actions = []
            
            for state in states_tensor:
                action = self.agent.select_action(state.unsqueeze(0), deterministic=True)
                actions.append(action)
        
        return np.array(actions)
