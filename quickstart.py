#!/usr/bin/env python
"""
Quick Start Script for Sports Sponsorship RL System
Run this script to quickly test the installation and basic functionality
"""
import os
import sys
import torch
import numpy as np
import argparse
from pathlib import Path
import json
import time
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

# Import project modules
try:
    from config import SystemConfig, TrainingConfig
    from environment import SponsorshipEnvironment
    from hierarchical_agents import HierarchicalAgent
    from multimodal_encoder import MultiModalStateEncoder
    print("✅ All modules imported successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure all dependencies are installed: pip install -r requirements.txt")
    sys.exit(1)

def check_system():
    """Check system requirements and configuration"""
    print("\n" + "="*80)
    print("SYSTEM CHECK")
    print("="*80)
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    if python_version.major < 3 or python_version.minor < 8:
        print("⚠️  Warning: Python 3.8+ recommended")
    
    # Check PyTorch and CUDA
    print(f"PyTorch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"    Memory: {memory:.2f} GB")
    else:
        print("⚠️  No CUDA device found. Training will be slower on CPU.")
    
    # Check available memory
    import psutil
    memory = psutil.virtual_memory()
    print(f"System RAM: {memory.total / 1e9:.2f} GB")
    print(f"Available RAM: {memory.available / 1e9:.2f} GB")
    
    # Check directories
    print("\nChecking directories...")
    directories = ['logs', 'checkpoints', 'data', 'configs']
    for dir_name in directories:
        dir_path = project_root / dir_name
        if not dir_path.exists():
            dir_path.mkdir(parents=True)
            print(f"  Created: {dir_name}/")
        else:
            print(f"  ✓ {dir_name}/")
    
    print("\n✅ System check complete!")
    return cuda_available

def test_environment():
    """Test environment creation and basic functionality"""
    print("\n" + "="*80)
    print("TESTING ENVIRONMENT")
    print("="*80)
    
    try:
        # Create configuration
        config = SystemConfig(
            state_dim=512,
            action_dim=128,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        # Create environment
        print("Creating environment...")
        env = SponsorshipEnvironment(config)
        print("✅ Environment created successfully!")
        
        # Test reset
        print("\nTesting environment reset...")
        obs = env.reset()
        print(f"  State shape: {obs['state'].shape}")
        print(f"  State range: [{obs['state'].min():.3f}, {obs['state'].max():.3f}]")
        
        # Test step
        print("\nTesting environment step...")
        action = env.action_space.sample()
        next_obs, reward, done, info = env.step(action)
        print(f"  Action shape: {action.shape}")
        print(f"  Reward: {reward:.4f}")
        print(f"  Done: {done}")
        print(f"  Info keys: {list(info.keys())}")
        
        # Test multiple steps
        print("\nRunning mini episode (10 steps)...")
        total_reward = 0
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, done, _ = env.step(action)
            total_reward += reward
            if done:
                break
        print(f"  Total reward: {total_reward:.4f}")
        
        print("\n✅ Environment test complete!")
        return True
        
    except Exception as e:
        print(f"\n❌ Environment test failed: {e}")
        return False

def test_model():
    """Test model creation and forward pass"""
    print("\n" + "="*80)
    print("TESTING MODEL")
    print("="*80)
    
    try:
        # Create configuration
        config = SystemConfig(
            state_dim=512,
            action_dim=128,
            hidden_dims=[256, 128, 64],
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        # Create agent
        print("Creating hierarchical agent...")
        agent = HierarchicalAgent(config, None)
        print("✅ Agent created successfully!")
        
        # Count parameters
        total_params = sum(p.numel() for p in agent.parameters())
        trainable_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        # Test forward pass
        print("\nTesting forward pass...")
        batch_size = 32
        state = torch.randn(batch_size, config.state_dim)
        
        # Test action selection
        with torch.no_grad():
            action = agent.select_action(state[0:1], level='operational')
        print(f"  Action shape: {action.shape}")
        print(f"  Action range: [{action.min():.3f}, {action.max():.3f}]")
        
        # Test update (without actual training)
        print("\nTesting update mechanism...")
        from hierarchical_agents import Experience
        
        # Create dummy experiences
        for _ in range(100):
            exp = Experience(
                state=torch.randn(config.state_dim).numpy(),
                action=torch.randn(config.action_dim).numpy(),
                reward=np.random.randn(),
                next_state=torch.randn(config.state_dim).numpy(),
                done=False,
                goal=None,
                info={}
            )
            agent.operational_buffer.push(exp)
        
        # Test update
        losses = agent.update_hierarchy(batch_size=32)
        if losses:
            print("  ✅ Update successful!")
            if 'operational' in losses:
                print(f"    Critic loss: {losses['operational']['critic1_loss']:.4f}")
                print(f"    Actor loss: {losses['operational']['actor_loss']:.4f}")
                print(f"    Alpha: {losses['operational']['alpha']:.4f}")
        
        print("\n✅ Model test complete!")
        return True
        
    except Exception as e:
        print(f"\n❌ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def quick_train(episodes=10):
    """Run quick training test"""
    print("\n" + "="*80)
    print("QUICK TRAINING TEST")
    print("="*80)
    
    try:
        # Create configuration
        config = SystemConfig(
            state_dim=512,
            action_dim=128,
            batch_size=256,
            learning_rate=3e-4,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        training_config = TrainingConfig(
            num_episodes=episodes,
            max_steps_per_episode=100
        )
        
        # Create environment and agent
        env = SponsorshipEnvironment(config)
        agent = HierarchicalAgent(config, None)
        
        print(f"Running {episodes} training episodes...")
        episode_rewards = []
        
        for episode in range(episodes):
            obs = env.reset()
            episode_reward = 0
            
            for step in range(training_config.max_steps_per_episode):
                # Select action
                state = torch.tensor(obs['state'], dtype=torch.float32)
                action = agent.select_action(state.unsqueeze(0), level='operational')
                
                # Environment step
                next_obs, reward, done, info = env.step(action)
                episode_reward += reward
                
                # Store experience
                from hierarchical_agents import Experience
                exp = Experience(
                    state=obs['state'],
                    action=action,
                    reward=reward,
                    next_state=next_obs['state'],
                    done=done,
                    goal=None,
                    info=info
                )
                agent.operational_buffer.push(exp)
                
                # Update
                if len(agent.operational_buffer) >= 256:
                    agent.update_hierarchy(batch_size=256)
                
                obs = next_obs
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            print(f"  Episode {episode+1}/{episodes}: Reward = {episode_reward:.4f}")
        
        # Print statistics
        print(f"\nTraining Statistics:")
        print(f"  Mean reward: {np.mean(episode_rewards):.4f}")
        print(f"  Std reward: {np.std(episode_rewards):.4f}")
        print(f"  Max reward: {np.max(episode_rewards):.4f}")
        print(f"  Min reward: {np.min(episode_rewards):.4f}")
        
        print("\n✅ Quick training test complete!")
        return True
        
    except Exception as e:
        print(f"\n❌ Quick training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_sample_data():
    """Create sample data files for testing"""
    print("\n" + "="*80)
    print("CREATING SAMPLE DATA")
    print("="*80)
    
    data_dir = project_root / 'data'
    
    # Create sample events database
    events_file = data_dir / 'sample_events.json'
    if not events_file.exists():
        events = []
        sports = ['Football', 'Basketball', 'Soccer', 'Tennis']
        venues = ['Stadium A', 'Arena B', 'Court C']
        
        for i in range(20):
            event = {
                'id': f'EVT_{i:04d}',
                'sport': np.random.choice(sports),
                'date': (datetime.now().timestamp() + i * 86400),
                'venue': np.random.choice(venues),
                'teams': [f'Team_{np.random.randint(1, 10)}', f'Team_{np.random.randint(11, 20)}'],
                'attendance': int(np.random.uniform(10000, 50000)),
                'broadcast_reach': int(np.random.uniform(100000, 5000000))
            }
            events.append(event)
        
        with open(events_file, 'w') as f:
            json.dump(events, f, indent=2)
        print(f"  Created: {events_file}")
    
    # Create sample configuration
    config_file = project_root / 'configs' / 'sample_config.json'
    if not config_file.exists():
        config = {
            'system': {
                'state_dim': 256,
                'action_dim': 64,
                'learning_rate': 1e-3
            },
            'training': {
                'num_episodes': 100,
                'batch_size': 128
            }
        }
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"  Created: {config_file}")
    
    print("\n✅ Sample data creation complete!")

def main():
    """Main quick start function"""
    parser = argparse.ArgumentParser(description="Quick Start for Sports Sponsorship RL")
    parser.add_argument('--skip-train', action='store_true', help='Skip training test')
    parser.add_argument('--episodes', type=int, default=5, help='Number of training episodes for quick test')
    args = parser.parse_args()
    
    print("="*80)
    print("SPORTS SPONSORSHIP RL - QUICK START")
    print("="*80)
    print(f"Project root: {project_root}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Run tests
    all_passed = True
    
    # System check
    cuda_available = check_system()
    
    # Create sample data
    create_sample_data()
    
    # Test environment
    if not test_environment():
        all_passed = False
    
    # Test model
    if not test_model():
        all_passed = False
    
    # Quick training test
    if not args.skip_train:
        if not quick_train(episodes=args.episodes):
            all_passed = False
    
    # Final summary
    print("\n" + "="*80)
    print("QUICK START SUMMARY")
    print("="*80)
    
    if all_passed:
        print("✅ All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. For full training: python main.py --mode train")
        print("2. For evaluation: python main.py --mode evaluate")
        print("3. For deployment: python main.py --mode deploy")
        print("4. Check README.md for detailed documentation")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("Common fixes:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check CUDA installation if using GPU")
        print("3. Ensure sufficient memory (16GB+ RAM recommended)")
    
    print("\n" + "="*80)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
