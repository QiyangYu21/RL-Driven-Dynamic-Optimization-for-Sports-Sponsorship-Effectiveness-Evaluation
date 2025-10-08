"""
Configuration file for RL-Driven Sports Sponsorship Optimization System
"""
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import torch

@dataclass
class SystemConfig:
    """Main system configuration"""
    # Device settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus: int = torch.cuda.device_count()
    
    # Model dimensions
    state_dim: int = 512
    action_dim: int = 128
    hidden_dims: List[int] = None
    
    # Multi-modal components
    vision_backbone: str = "yolov8x"
    nlp_model: str = "roberta-large"
    gnn_model: str = "graphsage"
    
    # Training parameters
    learning_rate: float = 3e-4
    batch_size: int = 8192
    buffer_size: int = 1000000
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    target_entropy: Optional[float] = None
    
    # Hierarchical RL settings
    strategic_interval: int = 90  # days
    tactical_interval: int = 7    # days
    operational_interval: int = 1  # real-time
    
    # Reward weights
    reward_weights: Dict[str, float] = None
    
    # Data paths
    data_root: str = "/data/sports_sponsorship"
    sportlogo_path: str = "/data/SportLogo"
    twitter_path: str = "/data/TED-S"
    api_endpoints: Dict[str, str] = None
    
    # Deployment settings
    inference_batch_size: int = 32
    max_latency_ms: float = 100.0
    edge_deployment: bool = True
    
    # Logging
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    tensorboard: bool = True
    wandb_project: str = "sports-sponsorship-rl"
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [512, 256, 128]
        
        if self.reward_weights is None:
            self.reward_weights = {
                "brand_exposure": 0.3,
                "engagement": 0.25,
                "sentiment": 0.2,
                "roi": 0.25,
                "attribution": 0.1
            }
        
        if self.api_endpoints is None:
            self.api_endpoints = {
                "sportradar": "https://api.sportradar.com/v1",
                "nielsen": "https://api.nielsen.com/sports",
                "twitter": "https://api.twitter.com/2"
            }
        
        if self.target_entropy is None:
            self.target_entropy = -self.action_dim

@dataclass
class CVConfig:
    """Computer Vision configuration"""
    input_size: Tuple[int, int] = (640, 640)
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    tracker: str = "bytetrack"
    fps_target: int = 45
    logo_classes: List[str] = None
    
    def __post_init__(self):
        if self.logo_classes is None:
            self.logo_classes = [
                "nike", "adidas", "puma", "reebok", "under_armour",
                "coca_cola", "pepsi", "red_bull", "gatorade",
                "mastercard", "visa", "emirates", "samsung", "sony"
            ]

@dataclass
class NLPConfig:
    """Natural Language Processing configuration"""
    max_length: int = 512
    embedding_dim: int = 768
    sentiment_classes: int = 5
    language_model: str = "roberta-large"
    fine_tune: bool = True
    dropout: float = 0.1

@dataclass
class GNNConfig:
    """Graph Neural Network configuration"""
    node_features: int = 128
    edge_features: int = 32
    num_layers: int = 3
    aggregation: str = "attention"
    node_types: List[str] = None
    edge_types: List[str] = None
    
    def __post_init__(self):
        if self.node_types is None:
            self.node_types = ["athlete", "team", "fan", "brand", "event"]
        
        if self.edge_types is None:
            self.edge_types = ["sponsorship", "social_connection", "engagement", "participation"]

@dataclass
class TrainingConfig:
    """Training configuration"""
    num_episodes: int = 10000
    max_steps_per_episode: int = 1000
    eval_interval: int = 100
    checkpoint_interval: int = 500
    early_stopping_patience: int = 20
    
    # Meta-learning settings
    meta_batch_size: int = 16
    meta_lr: float = 1e-4
    adaptation_steps: int = 5
    
    # Multi-agent settings
    num_agents: int = 4
    agent_types: List[str] = None
    
    # Experience replay
    prioritized_replay: bool = True
    per_alpha: float = 0.6
    per_beta: float = 0.4
    
    # Curriculum learning
    curriculum_stages: int = 5
    difficulty_increase_rate: float = 0.1
    
    def __post_init__(self):
        if self.agent_types is None:
            self.agent_types = ["brand_manager", "event_coordinator", "social_media", "analytics"]

# Create global config instance
config = SystemConfig()
cv_config = CVConfig()
nlp_config = NLPConfig()
gnn_config = GNNConfig()
training_config = TrainingConfig()
