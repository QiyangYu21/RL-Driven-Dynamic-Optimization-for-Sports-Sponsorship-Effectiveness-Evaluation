"""
Main Execution Script for RL-Driven Sports Sponsorship Optimization System
Complete end-to-end pipeline for training and deployment
"""
import argparse
import os
import sys
import torch
import numpy as np
import random
import json
from datetime import datetime
import multiprocessing as mp
from pathlib import Path

# Import all components
from config import (
    SystemConfig, CVConfig, NLPConfig, GNNConfig, TrainingConfig
)
from multimodal_encoder import MultiModalStateEncoder
from hierarchical_agents import HierarchicalAgent, MultiAgentCoordinator
from reward_engineering import RewardAggregator, SponsorshipMetrics
from environment import SponsorshipEnvironment
from training_pipeline import TrainingPipeline, ModelDeployment

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="RL-Driven Sports Sponsorship Optimization System"
    )
    
    # Mode selection
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'evaluate', 'deploy', 'hyperopt', 'demo'],
        default='train',
        help='Execution mode'
    )
    
    # Configuration files
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to custom configuration JSON file'
    )
    
    # Training parameters
    parser.add_argument(
        '--episodes',
        type=int,
        default=10000,
        help='Number of training episodes'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8192,
        help='Batch size for training'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=3e-4,
        help='Learning rate'
    )
    
    # Model parameters
    parser.add_argument(
        '--state-dim',
        type=int,
        default=512,
        help='State dimension'
    )
    
    parser.add_argument(
        '--action-dim',
        type=int,
        default=128,
        help='Action dimension'
    )
    
    parser.add_argument(
        '--hidden-dims',
        nargs='+',
        type=int,
        default=[512, 256, 128],
        help='Hidden layer dimensions'
    )
    
    # Distributed training
    parser.add_argument(
        '--distributed',
        action='store_true',
        help='Enable distributed training'
    )
    
    parser.add_argument(
        '--num-gpus',
        type=int,
        default=torch.cuda.device_count(),
        help='Number of GPUs to use'
    )
    
    # Checkpoint management
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to checkpoint to load'
    )
    
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints'
    )
    
    # Logging
    parser.add_argument(
        '--log-dir',
        type=str,
        default='./logs',
        help='Directory for logs'
    )
    
    parser.add_argument(
        '--tensorboard',
        action='store_true',
        help='Enable TensorBoard logging'
    )
    
    parser.add_argument(
        '--wandb-project',
        type=str,
        default=None,
        help='Weights & Biases project name'
    )
    
    # Deployment
    parser.add_argument(
        '--deploy-model',
        type=str,
        default='./checkpoints/best_model.pth',
        help='Path to model for deployment'
    )
    
    parser.add_argument(
        '--api-port',
        type=int,
        default=8080,
        help='Port for deployment API'
    )
    
    # Debug
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    return parser.parse_args()

def load_custom_config(config_path):
    """Load custom configuration from JSON file"""
    with open(config_path, 'r') as f:
        custom_config = json.load(f)
    
    # Create config objects with custom parameters
    system_config = SystemConfig(**custom_config.get('system', {}))
    cv_config = CVConfig(**custom_config.get('cv', {}))
    nlp_config = NLPConfig(**custom_config.get('nlp', {}))
    gnn_config = GNNConfig(**custom_config.get('gnn', {}))
    training_config = TrainingConfig(**custom_config.get('training', {}))
    
    return system_config, cv_config, nlp_config, gnn_config, training_config

def train_model(args):
    """Main training function"""
    print("=" * 80)
    print("RL-DRIVEN SPORTS SPONSORSHIP OPTIMIZATION SYSTEM")
    print("Training Mode")
    print("=" * 80)
    
    # Load configuration
    if args.config:
        configs = load_custom_config(args.config)
        system_config, cv_config, nlp_config, gnn_config, training_config = configs
    else:
        # Create configs from command line args
        system_config = SystemConfig(
            state_dim=args.state_dim,
            action_dim=args.action_dim,
            hidden_dims=args.hidden_dims,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            num_gpus=args.num_gpus,
            log_dir=args.log_dir,
            checkpoint_dir=args.checkpoint_dir,
            tensorboard=args.tensorboard,
            wandb_project=args.wandb_project
        )
        cv_config = CVConfig()
        nlp_config = NLPConfig()
        gnn_config = GNNConfig()
        training_config = TrainingConfig(num_episodes=args.episodes)
    
    # Initialize training pipeline
    pipeline = TrainingPipeline(system_config, training_config)
    
    # Load checkpoint if provided
    if args.checkpoint:
        start_episode = pipeline.load_checkpoint(args.checkpoint)
        print(f"Resuming from episode {start_episode}")
    
    # Start training
    try:
        pipeline.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        pipeline.save_checkpoint(pipeline.episode, is_best=False)
    except Exception as e:
        print(f"\nError during training: {e}")
        if args.debug:
            raise
    
    print("\nTraining completed successfully!")

def evaluate_model(args):
    """Evaluate trained model"""
    print("=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)
    
    # Load configuration
    system_config = SystemConfig(
        checkpoint_dir=args.checkpoint_dir,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Load model
    model_path = args.deploy_model
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
    
    print(f"Loading model from {model_path}")
    
    # Create environment
    env = SponsorshipEnvironment(system_config)
    
    # Load agent
    checkpoint = torch.load(model_path)
    agent = HierarchicalAgent(system_config, None)
    agent.load_state_dict(checkpoint['agent_state_dict'])
    agent.eval()
    
    # Evaluation metrics
    eval_metrics = {
        'episode_rewards': [],
        'roi_values': [],
        'engagement_rates': [],
        'sentiment_scores': [],
        'market_shares': [],
        'conversion_rates': []
    }
    
    num_eval_episodes = 100
    print(f"Running {num_eval_episodes} evaluation episodes...")
    
    for episode in range(num_eval_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_metrics = []
        
        done = False
        while not done:
            state = torch.tensor(obs['state'], dtype=torch.float32)
            action = agent.select_action(
                state.unsqueeze(0),
                level='operational',
                deterministic=True
            )
            
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            
            if 'metrics' in info:
                episode_metrics.append(info['metrics'])
        
        eval_metrics['episode_rewards'].append(episode_reward)
        
        # Aggregate episode metrics
        if episode_metrics:
            eval_metrics['roi_values'].append(
                np.mean([m['roi'] for m in episode_metrics])
            )
            eval_metrics['engagement_rates'].append(
                np.mean([m['engagement'] for m in episode_metrics])
            )
            eval_metrics['sentiment_scores'].append(
                np.mean([m['sentiment'] for m in episode_metrics])
            )
        
        if episode % 10 == 0:
            print(f"Episode {episode}: Reward = {episode_reward:.2f}")
    
    # Calculate statistics
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    results = {
        'Mean Episode Reward': np.mean(eval_metrics['episode_rewards']),
        'Std Episode Reward': np.std(eval_metrics['episode_rewards']),
        'Max Episode Reward': np.max(eval_metrics['episode_rewards']),
        'Min Episode Reward': np.min(eval_metrics['episode_rewards']),
        'Mean ROI (%)': np.mean(eval_metrics['roi_values']) if eval_metrics['roi_values'] else 0,
        'Mean Engagement Rate': np.mean(eval_metrics['engagement_rates']) if eval_metrics['engagement_rates'] else 0,
        'Mean Sentiment Score': np.mean(eval_metrics['sentiment_scores']) if eval_metrics['sentiment_scores'] else 0
    }
    
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")
    
    # Save results
    results_path = os.path.join(args.log_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\nResults saved to {results_path}")

def deploy_model(args):
    """Deploy model as API service"""
    print("=" * 80)
    print("MODEL DEPLOYMENT")
    print("=" * 80)
    
    from flask import Flask, request, jsonify
    import logging
    
    # Load configuration
    system_config = SystemConfig(
        device='cuda' if torch.cuda.is_available() else 'cpu',
        edge_deployment=True
    )
    
    # Initialize deployment
    print(f"Loading model from {args.deploy_model}")
    deployment = ModelDeployment(args.deploy_model, system_config)
    
    # Create Flask app
    app = Flask(__name__)
    logging.basicConfig(level=logging.INFO)
    
    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'healthy'})
    
    @app.route('/predict', methods=['POST'])
    def predict():
        try:
            data = request.json
            state = data.get('state')
            
            if state is None:
                return jsonify({'error': 'No state provided'}), 400
            
            # Make prediction
            action = deployment.predict(state)
            
            # Parse action into sponsorship decisions
            response = {
                'action': action.tolist(),
                'budget_allocation': action[:32].tolist(),
                'event_selection': action[32:64].tolist(),
                'spot_preferences': action[64:96].tolist(),
                'bid_multipliers': action[96:128].tolist()
            }
            
            return jsonify(response)
        
        except Exception as e:
            logging.error(f"Prediction error: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/batch_predict', methods=['POST'])
    def batch_predict():
        try:
            data = request.json
            states = data.get('states')
            
            if states is None:
                return jsonify({'error': 'No states provided'}), 400
            
            # Batch prediction
            actions = deployment.batch_predict(states)
            
            return jsonify({'actions': actions.tolist()})
        
        except Exception as e:
            logging.error(f"Batch prediction error: {e}")
            return jsonify({'error': str(e)}), 500
    
    # Start server
    print(f"Starting API server on port {args.api_port}")
    app.run(host='0.0.0.0', port=args.api_port, debug=args.debug)

def hyperparameter_optimization(args):
    """Hyperparameter optimization using Ray Tune"""
    print("=" * 80)
    print("HYPERPARAMETER OPTIMIZATION")
    print("=" * 80)
    
    import ray
    from ray import tune
    from ray.tune import CLIReporter
    from ray.tune.schedulers import ASHAScheduler
    
    def train_function(config):
        """Training function for Ray Tune"""
        # Create system config with hyperparameters
        system_config = SystemConfig(
            learning_rate=config['learning_rate'],
            batch_size=config['batch_size'],
            hidden_dims=config['hidden_dims'],
            gamma=config['gamma'],
            tau=config['tau'],
            alpha=config['alpha']
        )
        
        training_config = TrainingConfig(
            num_episodes=1000  # Shorter for hyperopt
        )
        
        # Train model
        pipeline = TrainingPipeline(system_config, training_config)
        pipeline.train()
        
        # Report metrics
        tune.report(
            mean_reward=np.mean(pipeline.episode_rewards[-100:]),
            best_eval_score=max(pipeline.evaluation_scores) if pipeline.evaluation_scores else 0
        )
    
    # Define search space
    search_space = {
        'learning_rate': tune.loguniform(1e-5, 1e-2),
        'batch_size': tune.choice([2048, 4096, 8192, 16384]),
        'hidden_dims': tune.choice([
            [256, 128, 64],
            [512, 256, 128],
            [1024, 512, 256]
        ]),
        'gamma': tune.uniform(0.95, 0.99),
        'tau': tune.loguniform(1e-3, 1e-1),
        'alpha': tune.uniform(0.1, 0.3)
    }
    
    # Initialize Ray
    ray.init(num_gpus=args.num_gpus)
    
    # Configure scheduler
    scheduler = ASHAScheduler(
        metric="mean_reward",
        mode="max",
        max_t=1000,
        grace_period=100
    )
    
    # Configure reporter
    reporter = CLIReporter(
        metric_columns=["mean_reward", "best_eval_score", "training_iteration"]
    )
    
    # Run optimization
    print("Starting hyperparameter search...")
    result = tune.run(
        train_function,
        config=search_space,
        num_samples=50,
        scheduler=scheduler,
        progress_reporter=reporter,
        local_dir=args.log_dir
    )
    
    # Get best config
    best_config = result.get_best_config(metric="mean_reward", mode="max")
    
    print("\n" + "=" * 80)
    print("BEST HYPERPARAMETERS")
    print("=" * 80)
    for param, value in best_config.items():
        print(f"{param}: {value}")
    
    # Save best config
    config_path = os.path.join(args.log_dir, 'best_hyperparameters.json')
    with open(config_path, 'w') as f:
        json.dump(best_config, f, indent=4)
    
    print(f"\nBest configuration saved to {config_path}")
    
    # Shutdown Ray
    ray.shutdown()

def run_demo(args):
    """Run interactive demo"""
    print("=" * 80)
    print("INTERACTIVE DEMO")
    print("=" * 80)
    
    # Load configuration
    system_config = SystemConfig(
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Create environment
    env = SponsorshipEnvironment(system_config)
    
    # Load model if available
    if os.path.exists(args.deploy_model):
        print(f"Loading trained model from {args.deploy_model}")
        deployment = ModelDeployment(args.deploy_model, system_config)
        use_trained_model = True
    else:
        print("No trained model found, using random actions")
        use_trained_model = False
    
    # Interactive loop
    print("\nStarting interactive demo...")
    print("Commands: 'step', 'reset', 'info', 'render', 'quit'")
    
    obs = env.reset()
    total_reward = 0
    
    while True:
        command = input("\n> ").strip().lower()
        
        if command == 'quit':
            break
        
        elif command == 'reset':
            obs = env.reset()
            total_reward = 0
            print("Environment reset")
        
        elif command == 'step':
            if use_trained_model:
                action = deployment.predict(obs['state'])
            else:
                action = env.action_space.sample()
            
            obs, reward, done, info = env.step(action)
            total_reward += reward
            
            print(f"Reward: {reward:.4f}")
            print(f"Total Reward: {total_reward:.4f}")
            print(f"Done: {done}")
            
            if done:
                print("\nEpisode finished!")
                print(f"Final reward: {total_reward:.4f}")
                obs = env.reset()
                total_reward = 0
        
        elif command == 'info':
            print(f"Current step: {env.current_step}")
            print(f"Budget: ${env.portfolio['budget']:,.2f}")
            print(f"Active sponsorships: {len(env.portfolio['current_sponsorships'])}")
            print(f"Market share: {env._calculate_market_share():.2%}")
        
        elif command == 'render':
            env.render()
        
        else:
            print("Unknown command. Use: 'step', 'reset', 'info', 'render', 'quit'")
    
    print("\nDemo ended")

def main():
    """Main entry point"""
    args = parse_arguments()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create directories
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Execute based on mode
    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'evaluate':
        evaluate_model(args)
    elif args.mode == 'deploy':
        deploy_model(args)
    elif args.mode == 'hyperopt':
        hyperparameter_optimization(args)
    elif args.mode == 'demo':
        run_demo(args)
    else:
        print(f"Unknown mode: {args.mode}")
        sys.exit(1)

if __name__ == "__main__":
    main()
