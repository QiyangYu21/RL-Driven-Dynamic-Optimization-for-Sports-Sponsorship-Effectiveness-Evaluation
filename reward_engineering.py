"""
Advanced Reward Engineering for Sports Sponsorship Optimization
Implements multi-objective reward functions with attribution modeling
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import math

@dataclass
class SponsorshipMetrics:
    """Container for sponsorship performance metrics"""
    brand_exposure: float
    engagement_rate: float
    sentiment_score: float
    roi: float
    reach: int
    conversions: int
    brand_recall: float
    purchase_intent: float
    social_mentions: int
    media_value: float

class NeuralAttributionNetwork(nn.Module):
    """
    Neural network for learning attribution across delayed sponsorship impacts
    """
    def __init__(self, state_dim, action_dim, window_size=90):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.window_size = window_size
        
        # Temporal convolution for capturing patterns
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(state_dim + action_dim, 256, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Attention mechanism for credit assignment
        self.attention = nn.MultiheadAttention(
            embed_dim=64,
            num_heads=8,
            batch_first=True
        )
        
        # Attribution predictor
        self.attribution_net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)  # Attribution weights sum to 1
        )
        
        # Impact decay modeling
        self.decay_net = nn.Sequential(
            nn.Linear(window_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, window_size),
            nn.Sigmoid()
        )
        
    def forward(self, state_action_history, current_reward):
        """
        Calculate attribution weights for historical actions
        Args:
            state_action_history: Tensor of shape (B, T, state_dim + action_dim)
            current_reward: Current observed reward
        Returns:
            attribution_weights: Weights for each time step
        """
        batch_size, seq_len = state_action_history.shape[:2]
        
        # Apply temporal convolution
        conv_input = state_action_history.transpose(1, 2)
        conv_features = self.temporal_conv(conv_input)
        conv_features = conv_features.transpose(1, 2)
        
        # Self-attention for temporal dependencies
        attended_features, _ = self.attention(
            conv_features, conv_features, conv_features
        )
        
        # Calculate attribution weights
        attribution_weights = self.attribution_net(attended_features)
        attribution_weights = attribution_weights.squeeze(-1)
        
        # Apply decay function
        time_indices = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0)
        decay_factors = self.decay_net(time_indices)
        
        # Combine attribution and decay
        final_weights = attribution_weights * decay_factors
        final_weights = F.softmax(final_weights, dim=1)
        
        return final_weights

class MultiObjectiveRewardFunction(nn.Module):
    """
    Multi-objective reward function with dynamic weighting
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Learnable reward weights
        self.reward_weights = nn.Parameter(
            torch.tensor([
                config.reward_weights['brand_exposure'],
                config.reward_weights['engagement'],
                config.reward_weights['sentiment'],
                config.reward_weights['roi'],
                config.reward_weights['attribution']
            ])
        )
        
        # Reward shaping network (potential function)
        self.potential_function = nn.Sequential(
            nn.Linear(config.state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Attribution network
        self.attribution_net = NeuralAttributionNetwork(
            config.state_dim, config.action_dim
        )
        
        # Objective-specific reward processors
        self.exposure_processor = ExposureRewardProcessor()
        self.engagement_processor = EngagementRewardProcessor()
        self.sentiment_processor = SentimentRewardProcessor()
        self.roi_processor = ROIRewardProcessor()
        
        # Pareto frontier tracker
        self.pareto_buffer = []
        self.pareto_size = 100
        
    def calculate_reward(self, state, action, next_state, metrics, history=None):
        """
        Calculate multi-objective reward
        Args:
            state: Current state
            action: Action taken
            next_state: Resulting state
            metrics: SponsorshipMetrics object
            history: Optional state-action history for attribution
        Returns:
            total_reward: Scalar reward value
            reward_components: Dict of individual reward components
        """
        # Calculate individual reward components
        exposure_reward = self.exposure_processor(metrics.brand_exposure)
        engagement_reward = self.engagement_processor(
            metrics.engagement_rate,
            metrics.social_mentions
        )
        sentiment_reward = self.sentiment_processor(metrics.sentiment_score)
        roi_reward = self.roi_processor(
            metrics.roi,
            metrics.media_value,
            metrics.conversions
        )
        
        # Apply attribution if history provided
        if history is not None:
            state_action = torch.cat([state, action], dim=-1)
            history_with_current = torch.cat([
                history,
                state_action.unsqueeze(0)
            ], dim=0)
            
            attribution_weights = self.attribution_net(
                history_with_current.unsqueeze(0),
                roi_reward
            )
            attribution_reward = (attribution_weights * roi_reward).sum()
        else:
            attribution_reward = torch.tensor(0.0)
        
        # Combine rewards with learnable weights
        reward_vector = torch.stack([
            exposure_reward,
            engagement_reward,
            sentiment_reward,
            roi_reward,
            attribution_reward
        ])
        
        # Normalize weights
        normalized_weights = F.softmax(self.reward_weights, dim=0)
        
        # Calculate weighted sum
        immediate_reward = (normalized_weights * reward_vector).sum()
        
        # Add reward shaping
        potential_current = self.potential_function(state)
        potential_next = self.potential_function(next_state)
        shaping_reward = self.config.gamma * potential_next - potential_current
        
        total_reward = immediate_reward + 0.1 * shaping_reward
        
        # Track for Pareto optimization
        self.update_pareto_frontier(reward_vector)
        
        reward_components = {
            'exposure': exposure_reward.item(),
            'engagement': engagement_reward.item(),
            'sentiment': sentiment_reward.item(),
            'roi': roi_reward.item(),
            'attribution': attribution_reward.item(),
            'shaping': shaping_reward.item(),
            'total': total_reward.item()
        }
        
        return total_reward, reward_components
    
    def update_pareto_frontier(self, reward_vector):
        """Update Pareto frontier for multi-objective optimization"""
        # Convert to numpy for easier manipulation
        new_point = reward_vector.detach().cpu().numpy()
        
        # Check if new point dominates any existing points
        dominated = []
        for i, point in enumerate(self.pareto_buffer):
            if np.all(new_point >= point) and np.any(new_point > point):
                dominated.append(i)
        
        # Remove dominated points
        for i in reversed(dominated):
            del self.pareto_buffer[i]
        
        # Check if new point is dominated
        is_dominated = False
        for point in self.pareto_buffer:
            if np.all(point >= new_point) and np.any(point > new_point):
                is_dominated = True
                break
        
        # Add if not dominated
        if not is_dominated:
            self.pareto_buffer.append(new_point)
            
            # Maintain buffer size
            if len(self.pareto_buffer) > self.pareto_size:
                # Remove oldest point
                self.pareto_buffer.pop(0)
    
    def get_pareto_frontier(self):
        """Get current Pareto frontier"""
        return np.array(self.pareto_buffer) if self.pareto_buffer else None

class ExposureRewardProcessor(nn.Module):
    """Process brand exposure metrics into rewards"""
    def __init__(self):
        super().__init__()
        
        self.quality_net = nn.Sequential(
            nn.Linear(5, 32),  # Multiple exposure metrics
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
    def forward(self, exposure_value, additional_metrics=None):
        """
        Calculate exposure reward
        Args:
            exposure_value: Primary exposure metric (0-1)
            additional_metrics: Optional tensor with [duration, prominence, clarity, frequency, reach]
        """
        if additional_metrics is not None:
            quality_score = self.quality_net(additional_metrics)
            reward = exposure_value * quality_score
        else:
            # Simple scaling with diminishing returns
            reward = torch.log1p(exposure_value * 10) / torch.log(torch.tensor(11.0))
        
        return reward

class EngagementRewardProcessor(nn.Module):
    """Process engagement metrics into rewards"""
    def __init__(self):
        super().__init__()
        
        self.engagement_net = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Tanh()
        )
        
    def forward(self, engagement_rate, social_mentions):
        """Calculate engagement reward"""
        # Normalize inputs
        normalized_rate = torch.tensor(engagement_rate).float()
        normalized_mentions = torch.log1p(torch.tensor(social_mentions).float()) / 10
        
        combined = torch.stack([normalized_rate, normalized_mentions])
        reward = self.engagement_net(combined)
        
        # Add viral bonus
        if social_mentions > 10000:
            viral_bonus = torch.log(torch.tensor(social_mentions / 10000.0))
            reward = reward + 0.1 * viral_bonus
        
        return reward

class SentimentRewardProcessor(nn.Module):
    """Process sentiment scores into rewards"""
    def __init__(self):
        super().__init__()
        
        self.sentiment_net = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
    def forward(self, sentiment_score):
        """
        Calculate sentiment reward
        Args:
            sentiment_score: Sentiment value (-1 to 1)
        """
        sentiment_tensor = torch.tensor([sentiment_score]).float()
        
        # Apply non-linear transformation
        # Penalize negative sentiment more heavily
        if sentiment_score < 0:
            reward = 2 * sentiment_score  # Double penalty for negative
        else:
            reward = sentiment_score
        
        # Process through network for complex mapping
        processed_reward = self.sentiment_net(sentiment_tensor)
        
        return processed_reward

class ROIRewardProcessor(nn.Module):
    """Process ROI and financial metrics into rewards"""
    def __init__(self):
        super().__init__()
        
        self.roi_net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        # Risk adjustment factor
        self.risk_factor = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, roi, media_value, conversions):
        """
        Calculate ROI reward
        Args:
            roi: Return on investment percentage
            media_value: Equivalent media value
            conversions: Number of conversions
        """
        # Normalize inputs
        roi_normalized = torch.tanh(torch.tensor(roi / 100.0))
        media_normalized = torch.log1p(torch.tensor(media_value / 10000.0))
        conversions_normalized = torch.log1p(torch.tensor(conversions))
        
        combined = torch.stack([
            roi_normalized,
            media_normalized,
            conversions_normalized
        ])
        
        reward = self.roi_net(combined)
        
        # Apply risk adjustment
        if roi < 0:
            reward = reward * (1 + self.risk_factor)
        
        return reward

class ConstraintAwareReward(nn.Module):
    """
    Reward function with constraint handling
    """
    def __init__(self, budget_limit, brand_safety_threshold):
        super().__init__()
        self.budget_limit = budget_limit
        self.brand_safety_threshold = brand_safety_threshold
        
        # Learnable penalty weights
        self.budget_penalty_weight = nn.Parameter(torch.tensor(1.0))
        self.safety_penalty_weight = nn.Parameter(torch.tensor(2.0))
        
    def calculate_penalties(self, action, state, metrics):
        """
        Calculate constraint violation penalties
        Args:
            action: Proposed action
            state: Current state
            metrics: Current metrics
        Returns:
            penalty: Total penalty value
        """
        penalty = torch.tensor(0.0)
        
        # Budget constraint
        budget_used = state[:, 0]  # Assume first dimension is budget
        budget_violation = F.relu(budget_used - self.budget_limit)
        penalty += self.budget_penalty_weight * budget_violation
        
        # Brand safety constraint
        if metrics.sentiment_score < self.brand_safety_threshold:
            safety_violation = self.brand_safety_threshold - metrics.sentiment_score
            penalty += self.safety_penalty_weight * safety_violation
        
        return penalty

class CurriculumReward(nn.Module):
    """
    Curriculum learning with progressive reward complexity
    """
    def __init__(self, num_stages=5):
        super().__init__()
        self.num_stages = num_stages
        self.current_stage = 0
        
        # Stage-specific reward functions
        self.stage_rewards = nn.ModuleList([
            self._create_stage_reward(i) for i in range(num_stages)
        ])
        
    def _create_stage_reward(self, stage):
        """Create reward function for specific curriculum stage"""
        # Increasing complexity with stage
        complexity = 32 * (stage + 1)
        
        return nn.Sequential(
            nn.Linear(512, complexity),
            nn.ReLU(),
            nn.Linear(complexity, complexity // 2),
            nn.ReLU(),
            nn.Linear(complexity // 2, 1)
        )
    
    def forward(self, state, action, metrics):
        """Calculate stage-appropriate reward"""
        # Use current stage reward function
        reward = self.stage_rewards[self.current_stage](state)
        
        # Add complexity based on stage
        if self.current_stage > 0:
            reward += 0.1 * metrics.engagement_rate
        if self.current_stage > 1:
            reward += 0.1 * metrics.sentiment_score
        if self.current_stage > 2:
            reward += 0.1 * metrics.roi
        if self.current_stage > 3:
            reward += 0.1 * metrics.brand_recall
        
        return reward
    
    def advance_stage(self, performance_threshold_met):
        """Advance to next curriculum stage if threshold met"""
        if performance_threshold_met and self.current_stage < self.num_stages - 1:
            self.current_stage += 1
            return True
        return False

class RewardAggregator:
    """
    Aggregates all reward components into final reward signal
    """
    def __init__(self, config):
        self.config = config
        
        # Initialize reward components
        self.multi_objective = MultiObjectiveRewardFunction(config)
        self.constraint_aware = ConstraintAwareReward(
            budget_limit=1000000,
            brand_safety_threshold=-0.2
        )
        self.curriculum = CurriculumReward()
        
        # Tracking metrics
        self.episode_rewards = []
        self.reward_statistics = {
            'mean': 0,
            'std': 0,
            'min': float('inf'),
            'max': float('-inf')
        }
        
    def calculate_total_reward(self, state, action, next_state, metrics, history=None):
        """
        Calculate total reward combining all components
        """
        # Multi-objective reward
        base_reward, components = self.multi_objective.calculate_reward(
            state, action, next_state, metrics, history
        )
        
        # Constraint penalties
        penalties = self.constraint_aware.calculate_penalties(
            action, state, metrics
        )
        
        # Curriculum adjustment
        curriculum_bonus = self.curriculum(state, action, metrics)
        
        # Final reward
        total_reward = base_reward - penalties + 0.1 * curriculum_bonus
        
        # Update statistics
        self.update_statistics(total_reward.item())
        
        return total_reward, components
    
    def update_statistics(self, reward):
        """Update reward statistics for normalization"""
        self.episode_rewards.append(reward)
        
        if len(self.episode_rewards) > 1000:
            self.episode_rewards.pop(0)
        
        if len(self.episode_rewards) > 0:
            self.reward_statistics['mean'] = np.mean(self.episode_rewards)
            self.reward_statistics['std'] = np.std(self.episode_rewards)
            self.reward_statistics['min'] = min(self.reward_statistics['min'], reward)
            self.reward_statistics['max'] = max(self.reward_statistics['max'], reward)
    
    def normalize_reward(self, reward):
        """Normalize reward using running statistics"""
        if self.reward_statistics['std'] > 0:
            normalized = (reward - self.reward_statistics['mean']) / self.reward_statistics['std']
        else:
            normalized = reward
        
        return np.clip(normalized, -10, 10)
