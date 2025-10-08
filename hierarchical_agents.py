"""
Hierarchical Reinforcement Learning Agents with Meta-SAC
Implements three-level hierarchy for sports sponsorship optimization
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque, namedtuple
import random
from typing import Dict, List, Tuple, Optional, Any
import copy
import math

# Experience tuple for replay buffer
Experience = namedtuple('Experience', 
    ['state', 'action', 'reward', 'next_state', 'done', 'goal', 'info'])

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer"""
    def __init__(self, capacity, alpha=0.6, beta=0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.beta_schedule = lambda t: min(1.0, beta + t * (1.0 - beta) / 100000)
        self.frame = 1
        
    def push(self, experience):
        max_priority = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        N = len(self.buffer)
        
        if N == 0:
            return [], [], []
        
        # Calculate sampling probabilities
        priorities = self.priorities[:N]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(N, batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        # Calculate importance sampling weights
        beta = self.beta_schedule(self.frame)
        self.frame += 1
        
        weights = (N * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights)
        
        return samples, indices, weights
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6
    
    def __len__(self):
        return len(self.buffer)

class MetaSAC(nn.Module):
    """
    Meta-SAC: Soft Actor-Critic with automatic entropy tuning via metagradients
    """
    def __init__(self, state_dim, action_dim, hidden_dims, config):
        super().__init__()
        self.config = config
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Actor network (policy)
        self.actor = self._build_actor(state_dim, action_dim, hidden_dims)
        
        # Twin Q-networks (critics)
        self.critic1 = self._build_critic(state_dim, action_dim, hidden_dims)
        self.critic2 = self._build_critic(state_dim, action_dim, hidden_dims)
        
        # Target networks
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)
        
        # Automatic entropy tuning
        self.target_entropy = config.target_entropy if config.target_entropy else -action_dim
        self.log_alpha = nn.Parameter(torch.zeros(1, requires_grad=True))
        self.alpha = self.log_alpha.exp()
        
        # Meta-gradient components
        self.meta_lr = 1e-4
        self.meta_optimizer = optim.Adam([self.log_alpha], lr=self.meta_lr)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=config.learning_rate)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=config.learning_rate)
        
    def _build_actor(self, state_dim, action_dim, hidden_dims):
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        # Gaussian policy with mean and log_std
        mean_layer = nn.Linear(prev_dim, action_dim)
        log_std_layer = nn.Linear(prev_dim, action_dim)
        
        return nn.ModuleDict({
            'shared': nn.Sequential(*layers),
            'mean': mean_layer,
            'log_std': log_std_layer
        })
    
    def _build_critic(self, state_dim, action_dim, hidden_dims):
        layers = []
        prev_dim = state_dim + action_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        return nn.Sequential(*layers)
    
    def forward_actor(self, state, deterministic=False):
        """Forward pass through actor network"""
        features = self.actor['shared'](state)
        mean = self.actor['mean'](features)
        log_std = self.actor['log_std'](features)
        log_std = torch.clamp(log_std, -20, 2)
        
        if deterministic:
            action = torch.tanh(mean)
            log_prob = None
        else:
            std = log_std.exp()
            normal = torch.distributions.Normal(mean, std)
            x_t = normal.rsample()
            action = torch.tanh(x_t)
            
            # Calculate log probability with correction for tanh
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob
    
    def forward_critics(self, state, action):
        """Forward pass through both critic networks"""
        state_action = torch.cat([state, action], dim=1)
        q1 = self.critic1(state_action)
        q2 = self.critic2(state_action)
        return q1, q2
    
    def update_meta_gradient(self, state_batch, alpha_loss):
        """Update entropy temperature using meta-gradients"""
        # Compute meta-gradient
        meta_grad = torch.autograd.grad(
            outputs=alpha_loss,
            inputs=self.log_alpha,
            retain_graph=True
        )[0]
        
        # Update using meta-learning rate
        self.meta_optimizer.zero_grad()
        self.log_alpha.grad = meta_grad
        self.meta_optimizer.step()
        
        # Update alpha
        self.alpha = self.log_alpha.exp()
    
    def update(self, batch, weights=None):
        """Update SAC networks"""
        states = torch.FloatTensor([e.state for e in batch])
        actions = torch.FloatTensor([e.action for e in batch])
        rewards = torch.FloatTensor([e.reward for e in batch]).unsqueeze(1)
        next_states = torch.FloatTensor([e.next_state for e in batch])
        dones = torch.FloatTensor([e.done for e in batch]).unsqueeze(1)
        
        if weights is None:
            weights = torch.ones_like(rewards)
        else:
            weights = weights.unsqueeze(1)
        
        # Update critics
        with torch.no_grad():
            next_actions, next_log_probs = self.forward_actor(next_states)
            next_q1_target, next_q2_target = self.critic1_target(
                torch.cat([next_states, next_actions], dim=1)
            ), self.critic2_target(
                torch.cat([next_states, next_actions], dim=1)
            )
            next_q_target = torch.min(next_q1_target, next_q2_target)
            target_q = rewards + (1 - dones) * self.config.gamma * (
                next_q_target - self.alpha.detach() * next_log_probs
            )
        
        current_q1, current_q2 = self.forward_critics(states, actions)
        
        critic1_loss = (weights * F.mse_loss(current_q1, target_q, reduction='none')).mean()
        critic2_loss = (weights * F.mse_loss(current_q2, target_q, reduction='none')).mean()
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic2_optimizer.step()
        
        # Update actor
        new_actions, log_probs = self.forward_actor(states)
        q1_new, q2_new = self.forward_critics(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (weights * (self.alpha.detach() * log_probs - q_new)).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # Update alpha with meta-gradient
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.update_meta_gradient(states, alpha_loss)
        
        # Soft update target networks
        self.soft_update(self.critic1_target, self.critic1)
        self.soft_update(self.critic2_target, self.critic2)
        
        # Calculate TD errors for prioritized replay
        td_errors = torch.abs(target_q - current_q1).detach().cpu().numpy().flatten()
        
        return {
            'critic1_loss': critic1_loss.item(),
            'critic2_loss': critic2_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'alpha': self.alpha.item(),
            'td_errors': td_errors
        }
    
    def soft_update(self, target, source):
        """Soft update of target network parameters"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1.0 - self.config.tau) * target_param.data
            )

class HierarchicalAgent(nn.Module):
    """
    Three-level hierarchical RL agent for sports sponsorship
    """
    def __init__(self, config, state_encoder):
        super().__init__()
        self.config = config
        self.state_encoder = state_encoder
        
        # Strategic level (quarterly decisions)
        self.strategic_agent = MetaSAC(
            state_dim=config.state_dim,
            action_dim=32,  # High-level goals
            hidden_dims=[512, 256],
            config=config
        )
        
        # Tactical level (weekly decisions)
        self.tactical_agent = MetaSAC(
            state_dim=config.state_dim + 32,  # State + strategic goal
            action_dim=64,  # Mid-level actions
            hidden_dims=[512, 256],
            config=config
        )
        
        # Operational level (real-time decisions)
        self.operational_agent = MetaSAC(
            state_dim=config.state_dim + 64,  # State + tactical goal
            action_dim=config.action_dim,  # Low-level actions
            hidden_dims=config.hidden_dims,
            config=config
        )
        
        # Goal networks for sub-goal generation
        self.strategic_goal_net = nn.Sequential(
            nn.Linear(config.state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.Tanh()
        )
        
        self.tactical_goal_net = nn.Sequential(
            nn.Linear(config.state_dim + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Tanh()
        )
        
        # Hindsight experience replay buffers
        self.strategic_buffer = PrioritizedReplayBuffer(100000)
        self.tactical_buffer = PrioritizedReplayBuffer(100000)
        self.operational_buffer = PrioritizedReplayBuffer(100000)
        
        # Intrinsic reward calculators
        self.strategic_reward_net = nn.Sequential(
            nn.Linear(config.state_dim * 2 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.tactical_reward_net = nn.Sequential(
            nn.Linear(config.state_dim * 2 + 64, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Meta-learning components for fast adaptation
        self.meta_batch_size = 16
        self.adaptation_steps = 5
        
    def select_action(self, state, level='operational', deterministic=False):
        """Select action at specified hierarchy level"""
        with torch.no_grad():
            if level == 'strategic':
                action, _ = self.strategic_agent.forward_actor(state, deterministic)
            elif level == 'tactical':
                action, _ = self.tactical_agent.forward_actor(state, deterministic)
            else:  # operational
                action, _ = self.operational_agent.forward_actor(state, deterministic)
        
        return action.cpu().numpy()
    
    def generate_subgoal(self, state, level='strategic'):
        """Generate sub-goal for lower levels"""
        with torch.no_grad():
            if level == 'strategic':
                goal = self.strategic_goal_net(state)
            else:  # tactical
                goal = self.tactical_goal_net(state)
        
        return goal
    
    def calculate_intrinsic_reward(self, state, next_state, goal, level='strategic'):
        """Calculate intrinsic reward for achieving sub-goals"""
        combined = torch.cat([state, next_state, goal], dim=-1)
        
        if level == 'strategic':
            reward = self.strategic_reward_net(combined)
        else:  # tactical
            reward = self.tactical_reward_net(combined)
        
        # Add goal achievement bonus
        goal_distance = F.mse_loss(next_state[:, :goal.shape[1]], goal, reduction='none').mean(dim=1)
        achievement_bonus = torch.exp(-goal_distance)
        
        return reward.squeeze() + achievement_bonus
    
    def update_hierarchy(self, batch_size=256):
        """Update all levels of hierarchy"""
        losses = {}
        
        # Update strategic level
        if len(self.strategic_buffer) >= batch_size:
            batch, indices, weights = self.strategic_buffer.sample(batch_size)
            strategic_losses = self.strategic_agent.update(batch, weights)
            self.strategic_buffer.update_priorities(indices, strategic_losses['td_errors'])
            losses['strategic'] = strategic_losses
        
        # Update tactical level
        if len(self.tactical_buffer) >= batch_size:
            batch, indices, weights = self.tactical_buffer.sample(batch_size)
            tactical_losses = self.tactical_agent.update(batch, weights)
            self.tactical_buffer.update_priorities(indices, tactical_losses['td_errors'])
            losses['tactical'] = tactical_losses
        
        # Update operational level
        if len(self.operational_buffer) >= batch_size:
            batch, indices, weights = self.operational_buffer.sample(batch_size)
            operational_losses = self.operational_agent.update(batch, weights)
            self.operational_buffer.update_priorities(indices, operational_losses['td_errors'])
            losses['operational'] = operational_losses
        
        return losses
    
    def meta_adapt(self, support_batch, query_batch):
        """Meta-learning adaptation for fast transfer"""
        # Clone networks for adaptation
        adapted_operational = copy.deepcopy(self.operational_agent)
        
        # Inner loop: adapt on support batch
        for _ in range(self.adaptation_steps):
            support_losses = adapted_operational.update(support_batch)
        
        # Outer loop: evaluate on query batch
        query_losses = adapted_operational.update(query_batch)
        
        # Update original network with meta-gradient
        meta_grad = []
        for param, adapted_param in zip(
            self.operational_agent.parameters(),
            adapted_operational.parameters()
        ):
            meta_grad.append(adapted_param - param)
        
        # Apply meta-update
        for param, grad in zip(self.operational_agent.parameters(), meta_grad):
            param.data += self.config.learning_rate * grad
        
        return query_losses

class MultiAgentCoordinator(nn.Module):
    """
    Multi-agent coordination using RA-VDN (Relationship-Aware Value Decomposition Networks)
    """
    def __init__(self, num_agents, state_dim, action_dim, config):
        super().__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # Individual agent networks
        self.agents = nn.ModuleList([
            MetaSAC(state_dim, action_dim, config.hidden_dims, config)
            for _ in range(num_agents)
        ])
        
        # Relationship modeling network
        self.relationship_net = nn.Sequential(
            nn.Linear(state_dim * num_agents, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_agents * num_agents),
            nn.Sigmoid()
        )
        
        # Value decomposition network
        self.vdn_net = nn.Sequential(
            nn.Linear(state_dim + action_dim * num_agents, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Communication network
        self.communication_net = nn.MultiheadAttention(
            embed_dim=state_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Constraint handler
        self.constraint_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Sigmoid()
        )
        
    def forward(self, states, deterministic=False):
        """
        Forward pass for multi-agent system
        Args:
            states: Tensor of shape (batch_size, num_agents, state_dim)
        Returns:
            actions: Tensor of shape (batch_size, num_agents, action_dim)
        """
        batch_size = states.shape[0]
        
        # Extract individual states
        individual_states = states.view(batch_size * self.num_agents, self.state_dim)
        
        # Communication between agents
        communicated_states, _ = self.communication_net(
            states, states, states
        )
        
        # Compute relationship matrix
        flattened_states = states.view(batch_size, -1)
        relationships = self.relationship_net(flattened_states)
        relationships = relationships.view(batch_size, self.num_agents, self.num_agents)
        
        # Generate actions for each agent
        actions = []
        log_probs = []
        
        for i, agent in enumerate(self.agents):
            agent_state = communicated_states[:, i]
            
            # Weight state by relationships
            weighted_state = torch.matmul(
                relationships[:, i].unsqueeze(1),
                communicated_states
            ).squeeze(1)
            
            # Generate action
            action, log_prob = agent.forward_actor(weighted_state, deterministic)
            
            # Apply constraints
            constraints = self.constraint_net(
                torch.cat([weighted_state, action], dim=-1)
            )
            constrained_action = action * constraints
            
            actions.append(constrained_action)
            if log_prob is not None:
                log_probs.append(log_prob)
        
        actions = torch.stack(actions, dim=1)
        
        # Calculate joint value
        joint_state_action = torch.cat([
            states.view(batch_size, -1),
            actions.view(batch_size, -1)
        ], dim=-1)
        joint_value = self.vdn_net(joint_state_action)
        
        return actions, joint_value
    
    def coordinate_decisions(self, global_state, individual_observations):
        """
        Coordinate decisions across multiple agents
        Args:
            global_state: Global state visible to all agents
            individual_observations: Local observations for each agent
        Returns:
            coordinated_actions: Agreed upon actions for all agents
        """
        batch_size = global_state.shape[0]
        
        # Combine global and local information
        combined_states = []
        for i in range(self.num_agents):
            combined = torch.cat([
                global_state,
                individual_observations[:, i]
            ], dim=-1)
            combined_states.append(combined)
        
        combined_states = torch.stack(combined_states, dim=1)
        
        # Generate coordinated actions
        actions, joint_value = self.forward(combined_states)
        
        return actions, joint_value
