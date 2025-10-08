"""
Sports Sponsorship Environment
Realistic simulation environment for training RL agents
"""
import gym
from gym import spaces
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import random
import json
from datetime import datetime, timedelta
import requests
from collections import defaultdict

from config import SystemConfig, CVConfig, NLPConfig, GNNConfig
from reward_engineering import SponsorshipMetrics, RewardAggregator
from multimodal_encoder import MultiModalStateEncoder

class SportsEvent:
    """Represents a single sports event"""
    def __init__(self, event_id, sport, date, venue, teams, attendance, broadcast_reach):
        self.event_id = event_id
        self.sport = sport
        self.date = date
        self.venue = venue
        self.teams = teams
        self.attendance = attendance
        self.broadcast_reach = broadcast_reach
        self.sponsorship_spots = self._initialize_spots()
        self.current_sponsors = {}
        self.metrics_history = []
        
    def _initialize_spots(self):
        """Initialize available sponsorship spots"""
        spots = {
            'stadium_naming': {'price': 1000000, 'exposure': 1.0, 'available': True},
            'jersey_front': {'price': 500000, 'exposure': 0.9, 'available': True},
            'jersey_back': {'price': 300000, 'exposure': 0.7, 'available': True},
            'sideline_boards': {'price': 100000, 'exposure': 0.5, 'available': True},
            'digital_overlay': {'price': 50000, 'exposure': 0.3, 'available': True},
            'social_media': {'price': 25000, 'exposure': 0.2, 'available': True}
        }
        return spots
    
    def place_sponsorship(self, sponsor_id, spot_type, bid_amount):
        """Place a sponsorship bid"""
        if spot_type not in self.sponsorship_spots:
            return False, "Invalid spot type"
        
        spot = self.sponsorship_spots[spot_type]
        if not spot['available']:
            return False, "Spot already taken"
        
        if bid_amount < spot['price']:
            return False, "Bid too low"
        
        # Accept bid
        spot['available'] = False
        self.current_sponsors[spot_type] = {
            'sponsor_id': sponsor_id,
            'amount': bid_amount,
            'exposure_multiplier': spot['exposure']
        }
        
        return True, "Sponsorship placed successfully"
    
    def calculate_event_metrics(self):
        """Calculate metrics for this event"""
        total_exposure = 0
        total_reach = 0
        
        for spot_type, sponsor in self.current_sponsors.items():
            exposure = sponsor['exposure_multiplier'] * self.attendance
            reach = sponsor['exposure_multiplier'] * self.broadcast_reach
            
            total_exposure += exposure
            total_reach += reach
        
        # Add random variation
        exposure_variance = np.random.normal(1.0, 0.1)
        engagement_rate = np.random.beta(2, 5)  # Skewed towards lower values
        
        metrics = {
            'total_exposure': total_exposure * exposure_variance,
            'total_reach': total_reach,
            'engagement_rate': engagement_rate,
            'sentiment': np.random.normal(0.7, 0.2)
        }
        
        self.metrics_history.append(metrics)
        return metrics

class SponsorshipEnvironment(gym.Env):
    """
    OpenAI Gym environment for sports sponsorship optimization
    """
    def __init__(self, config: SystemConfig):
        super().__init__()
        self.config = config
        
        # Action and observation spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(config.action_dim,), dtype=np.float32
        )
        
        self.observation_space = spaces.Dict({
            'state': spaces.Box(
                low=-np.inf, high=np.inf, shape=(config.state_dim,), dtype=np.float32
            ),
            'visual': spaces.Box(
                low=0, high=255, shape=(3, 640, 640), dtype=np.uint8
            ),
            'text': spaces.Box(
                low=0, high=10000, shape=(100,), dtype=np.int32
            ),
            'graph': spaces.Dict({
                'nodes': spaces.Box(low=-np.inf, high=np.inf, shape=(100, 128)),
                'edges': spaces.Box(low=0, high=100, shape=(2, 500))
            })
        })
        
        # Initialize components
        self.reward_aggregator = RewardAggregator(config)
        self.state_encoder = MultiModalStateEncoder(
            config, CVConfig(), NLPConfig(), GNNConfig()
        )
        
        # Environment state
        self.current_step = 0
        self.max_steps = 1000
        self.episode = 0
        
        # Sports events database
        self.events_database = self._load_events_database()
        self.upcoming_events = []
        
        # Market simulation
        self.market_state = self._initialize_market()
        
        # Sponsor portfolio
        self.portfolio = {
            'budget': 10000000,
            'current_sponsorships': [],
            'historical_roi': [],
            'brand_metrics': defaultdict(float)
        }
        
        # Social media simulator
        self.social_simulator = SocialMediaSimulator()
        
        # Competition tracking
        self.competitors = self._initialize_competitors()
        
        # Data buffers for multi-modal inputs
        self.visual_buffer = []
        self.text_buffer = []
        self.graph_buffer = None
        
    def _load_events_database(self):
        """Load or generate sports events database"""
        events = []
        sports = ['Football', 'Basketball', 'Baseball', 'Soccer', 'Tennis', 'Golf']
        venues = ['Stadium A', 'Arena B', 'Field C', 'Court D', 'Stadium E']
        
        for i in range(1000):
            event = SportsEvent(
                event_id=f"EVT_{i:04d}",
                sport=random.choice(sports),
                date=datetime.now() + timedelta(days=random.randint(1, 365)),
                venue=random.choice(venues),
                teams=(f"Team_{random.randint(1,30)}", f"Team_{random.randint(1,30)}"),
                attendance=random.randint(10000, 80000),
                broadcast_reach=random.randint(100000, 10000000)
            )
            events.append(event)
        
        return sorted(events, key=lambda x: x.date)
    
    def _initialize_market(self):
        """Initialize market conditions"""
        return {
            'economic_index': 100.0,
            'sports_popularity': 0.7,
            'digital_engagement_trend': 0.8,
            'competitor_activity': 0.5,
            'seasonal_factor': self._get_seasonal_factor(),
            'regulatory_environment': 0.9
        }
    
    def _get_seasonal_factor(self):
        """Calculate seasonal factor based on current date"""
        month = datetime.now().month
        # Higher during major sports seasons
        seasonal_factors = {
            1: 0.7, 2: 0.8, 3: 0.9, 4: 0.85,
            5: 0.7, 6: 0.6, 7: 0.5, 8: 0.6,
            9: 0.9, 10: 1.0, 11: 0.95, 12: 0.8
        }
        return seasonal_factors.get(month, 0.7)
    
    def _initialize_competitors(self):
        """Initialize competitor agents"""
        competitors = []
        for i in range(5):
            competitor = {
                'id': f"COMP_{i}",
                'budget': np.random.uniform(5000000, 15000000),
                'strategy': random.choice(['aggressive', 'conservative', 'balanced']),
                'market_share': np.random.uniform(0.1, 0.3)
            }
            competitors.append(competitor)
        return competitors
    
    def reset(self):
        """Reset environment to initial state"""
        self.current_step = 0
        self.episode += 1
        
        # Reset portfolio
        self.portfolio['budget'] = 10000000
        self.portfolio['current_sponsorships'] = []
        
        # Reset market with some variation
        self.market_state = self._initialize_market()
        self.market_state['economic_index'] *= np.random.uniform(0.9, 1.1)
        
        # Select upcoming events
        start_idx = (self.episode * 20) % len(self.events_database)
        self.upcoming_events = self.events_database[start_idx:start_idx+20]
        
        # Clear buffers
        self.visual_buffer = []
        self.text_buffer = []
        
        # Get initial observation
        obs = self._get_observation()
        
        return obs
    
    def step(self, action):
        """Execute action in environment"""
        self.current_step += 1
        
        # Parse action into sponsorship decisions
        sponsorship_decisions = self._parse_action(action)
        
        # Execute sponsorship placements
        placement_results = self._execute_sponsorships(sponsorship_decisions)
        
        # Simulate market response
        self._update_market_state()
        
        # Generate social media response
        social_metrics = self.social_simulator.generate_response(
            placement_results,
            self.market_state
        )
        
        # Update competitor actions
        self._update_competitors()
        
        # Calculate metrics
        metrics = self._calculate_comprehensive_metrics(
            placement_results,
            social_metrics
        )
        
        # Get state representation
        state = self._get_state_vector()
        next_state = self._get_state_vector()  # After environment update
        
        # Calculate reward
        sponsorship_metrics = SponsorshipMetrics(
            brand_exposure=metrics['exposure'],
            engagement_rate=metrics['engagement'],
            sentiment_score=metrics['sentiment'],
            roi=metrics['roi'],
            reach=metrics['reach'],
            conversions=metrics['conversions'],
            brand_recall=metrics.get('brand_recall', 0.7),
            purchase_intent=metrics.get('purchase_intent', 0.5),
            social_mentions=metrics['social_mentions'],
            media_value=metrics['media_value']
        )
        
        reward, reward_components = self.reward_aggregator.calculate_total_reward(
            torch.tensor(state),
            torch.tensor(action),
            torch.tensor(next_state),
            sponsorship_metrics
        )
        
        # Check termination
        done = (
            self.current_step >= self.max_steps or
            self.portfolio['budget'] <= 0 or
            len(self.upcoming_events) == 0
        )
        
        # Get new observation
        obs = self._get_observation()
        
        # Compile info
        info = {
            'metrics': metrics,
            'reward_components': reward_components,
            'portfolio_value': self._calculate_portfolio_value(),
            'market_share': self._calculate_market_share(),
            'step': self.current_step,
            'episode': self.episode
        }
        
        return obs, reward.item(), done, info
    
    def _parse_action(self, action):
        """Parse continuous action into sponsorship decisions"""
        decisions = []
        
        # Action dimensions:
        # [0-31]: Budget allocation across sports
        # [32-63]: Event selection
        # [64-95]: Sponsorship type selection
        # [96-127]: Bid amounts
        
        # Budget allocation
        budget_allocation = torch.softmax(torch.tensor(action[:32]), dim=0).numpy()
        allocated_budgets = budget_allocation * self.portfolio['budget']
        
        # Event selection (top-k events)
        event_scores = action[32:64]
        k = min(5, len(self.upcoming_events))
        selected_events = np.argsort(event_scores)[-k:]
        
        # Sponsorship type preferences
        spot_preferences = action[64:96].reshape(8, 4)  # 8 spot types, 4 features each
        
        # Bid multipliers
        bid_multipliers = 1 + torch.sigmoid(torch.tensor(action[96:128])).numpy()
        
        # Generate decisions
        for event_idx in selected_events:
            if event_idx < len(self.upcoming_events):
                event = self.upcoming_events[event_idx]
                sport_idx = ['Football', 'Basketball', 'Baseball', 'Soccer', 'Tennis', 'Golf'].index(event.sport)
                budget = allocated_budgets[sport_idx % 32]
                
                # Select sponsorship spot
                best_spot = None
                best_score = -np.inf
                
                for spot_type, spot_info in event.sponsorship_spots.items():
                    if spot_info['available']:
                        # Score based on preferences and budget
                        score = np.random.randn()  # Simplified scoring
                        if score > best_score and budget >= spot_info['price']:
                            best_score = score
                            best_spot = spot_type
                
                if best_spot:
                    decisions.append({
                        'event': event,
                        'spot_type': best_spot,
                        'bid_amount': event.sponsorship_spots[best_spot]['price'] * bid_multipliers[0]
                    })
        
        return decisions
    
    def _execute_sponsorships(self, decisions):
        """Execute sponsorship placements"""
        results = []
        
        for decision in decisions:
            event = decision['event']
            spot_type = decision['spot_type']
            bid_amount = decision['bid_amount']
            
            # Check budget
            if bid_amount > self.portfolio['budget']:
                results.append({
                    'success': False,
                    'reason': 'Insufficient budget',
                    'event': event.event_id
                })
                continue
            
            # Attempt placement
            success, message = event.place_sponsorship(
                sponsor_id='AGENT',
                spot_type=spot_type,
                bid_amount=bid_amount
            )
            
            if success:
                self.portfolio['budget'] -= bid_amount
                self.portfolio['current_sponsorships'].append({
                    'event_id': event.event_id,
                    'spot_type': spot_type,
                    'amount': bid_amount,
                    'date': event.date
                })
            
            results.append({
                'success': success,
                'message': message,
                'event': event.event_id,
                'metrics': event.calculate_event_metrics() if success else None
            })
        
        return results
    
    def _update_market_state(self):
        """Update market conditions"""
        # Economic fluctuation
        self.market_state['economic_index'] *= np.random.uniform(0.98, 1.02)
        
        # Trend updates
        self.market_state['digital_engagement_trend'] += np.random.normal(0, 0.01)
        self.market_state['digital_engagement_trend'] = np.clip(
            self.market_state['digital_engagement_trend'], 0, 1
        )
        
        # Competitor activity
        self.market_state['competitor_activity'] = np.random.beta(2, 2)
        
        # Seasonal adjustment
        self.market_state['seasonal_factor'] = self._get_seasonal_factor()
    
    def _update_competitors(self):
        """Update competitor actions"""
        for competitor in self.competitors:
            # Simulate competitor sponsorship decisions
            if competitor['strategy'] == 'aggressive':
                spending = np.random.uniform(0.15, 0.25) * competitor['budget']
            elif competitor['strategy'] == 'conservative':
                spending = np.random.uniform(0.05, 0.10) * competitor['budget']
            else:  # balanced
                spending = np.random.uniform(0.10, 0.15) * competitor['budget']
            
            competitor['budget'] -= spending
            
            # Update market share
            competitor['market_share'] *= np.random.uniform(0.95, 1.05)
            competitor['market_share'] = np.clip(competitor['market_share'], 0, 0.5)
    
    def _calculate_comprehensive_metrics(self, placement_results, social_metrics):
        """Calculate all sponsorship metrics"""
        metrics = {
            'exposure': 0,
            'engagement': 0,
            'sentiment': 0,
            'roi': 0,
            'reach': 0,
            'conversions': 0,
            'social_mentions': 0,
            'media_value': 0
        }
        
        # Aggregate from successful placements
        for result in placement_results:
            if result['success'] and result['metrics']:
                event_metrics = result['metrics']
                metrics['exposure'] += event_metrics.get('total_exposure', 0) / 1000000
                metrics['reach'] += event_metrics.get('total_reach', 0)
                metrics['engagement'] += event_metrics.get('engagement_rate', 0)
                metrics['sentiment'] += event_metrics.get('sentiment', 0)
        
        # Add social metrics
        metrics['social_mentions'] = social_metrics.get('mentions', 0)
        metrics['sentiment'] = np.mean([metrics['sentiment'], social_metrics.get('sentiment', 0)])
        
        # Calculate conversions (simplified model)
        metrics['conversions'] = int(
            metrics['reach'] * metrics['engagement'] * 0.001 * 
            max(0, metrics['sentiment'])
        )
        
        # Calculate media value
        metrics['media_value'] = (
            metrics['exposure'] * 1000 +
            metrics['social_mentions'] * 10 +
            metrics['conversions'] * 100
        )
        
        # Calculate ROI
        total_spent = 10000000 - self.portfolio['budget']
        if total_spent > 0:
            metrics['roi'] = ((metrics['media_value'] - total_spent) / total_spent) * 100
        else:
            metrics['roi'] = 0
        
        # Normalize metrics
        metrics['exposure'] = np.clip(metrics['exposure'], 0, 1)
        metrics['engagement'] = np.clip(metrics['engagement'], 0, 1)
        metrics['sentiment'] = np.clip(metrics['sentiment'], -1, 1)
        
        return metrics
    
    def _get_state_vector(self):
        """Get current state as vector"""
        # Market features
        market_features = np.array([
            self.market_state['economic_index'] / 100,
            self.market_state['sports_popularity'],
            self.market_state['digital_engagement_trend'],
            self.market_state['competitor_activity'],
            self.market_state['seasonal_factor'],
            self.market_state['regulatory_environment']
        ])
        
        # Portfolio features
        portfolio_features = np.array([
            self.portfolio['budget'] / 10000000,
            len(self.portfolio['current_sponsorships']) / 100,
            np.mean(self.portfolio['historical_roi']) if self.portfolio['historical_roi'] else 0,
            self.portfolio['brand_metrics'].get('awareness', 0),
            self.portfolio['brand_metrics'].get('consideration', 0),
            self.portfolio['brand_metrics'].get('preference', 0)
        ])
        
        # Event features (next 5 events)
        event_features = []
        for i in range(5):
            if i < len(self.upcoming_events):
                event = self.upcoming_events[i]
                event_features.extend([
                    event.attendance / 100000,
                    event.broadcast_reach / 10000000,
                    len([s for s in event.sponsorship_spots.values() if s['available']]) / 6
                ])
            else:
                event_features.extend([0, 0, 0])
        
        # Competitor features
        competitor_features = []
        for comp in self.competitors[:3]:  # Top 3 competitors
            competitor_features.extend([
                comp['budget'] / 10000000,
                comp['market_share']
            ])
        
        # Combine all features
        state = np.concatenate([
            market_features,
            portfolio_features,
            event_features,
            competitor_features
        ])
        
        # Pad to state_dim
        if len(state) < self.config.state_dim:
            state = np.pad(state, (0, self.config.state_dim - len(state)))
        else:
            state = state[:self.config.state_dim]
        
        return state
    
    def _get_observation(self):
        """Get multi-modal observation"""
        obs = {
            'state': self._get_state_vector(),
            'visual': self._get_visual_observation(),
            'text': self._get_text_observation(),
            'graph': self._get_graph_observation()
        }
        return obs
    
    def _get_visual_observation(self):
        """Generate visual observation (placeholder)"""
        # In real implementation, this would be actual broadcast frames
        return np.random.randint(0, 255, (3, 640, 640), dtype=np.uint8)
    
    def _get_text_observation(self):
        """Generate text observation from social media"""
        # In real implementation, this would be actual social media texts
        return np.random.randint(0, 10000, (100,), dtype=np.int32)
    
    def _get_graph_observation(self):
        """Generate graph observation of relationships"""
        # Node features (athletes, teams, brands, fans)
        num_nodes = 50
        nodes = np.random.randn(num_nodes, 128)
        
        # Edge connections
        num_edges = 200
        edges = np.random.randint(0, num_nodes, (2, num_edges))
        
        return {'nodes': nodes, 'edges': edges}
    
    def _calculate_portfolio_value(self):
        """Calculate total portfolio value"""
        value = self.portfolio['budget']
        
        for sponsorship in self.portfolio['current_sponsorships']:
            # Add estimated future value
            value += sponsorship['amount'] * 1.1  # 10% expected return
        
        return value
    
    def _calculate_market_share(self):
        """Calculate agent's market share"""
        total_market = sum([c['market_share'] for c in self.competitors])
        agent_share = 1 - total_market
        return max(0, min(1, agent_share))
    
    def render(self, mode='human'):
        """Render environment state"""
        if mode == 'human':
            print(f"\n=== Step {self.current_step} ===")
            print(f"Budget: ${self.portfolio['budget']:,.2f}")
            print(f"Active Sponsorships: {len(self.portfolio['current_sponsorships'])}")
            print(f"Market Share: {self._calculate_market_share():.2%}")
            print(f"Economic Index: {self.market_state['economic_index']:.2f}")

class SocialMediaSimulator:
    """Simulates social media response to sponsorship activities"""
    def __init__(self):
        self.sentiment_model = self._initialize_sentiment_model()
        self.virality_threshold = 0.8
        
    def _initialize_sentiment_model(self):
        """Initialize sentiment analysis model"""
        # Placeholder for actual sentiment model
        return lambda x: np.random.normal(0.7, 0.2)
    
    def generate_response(self, placement_results, market_state):
        """Generate social media metrics"""
        base_mentions = len(placement_results) * 1000
        
        # Adjust based on market conditions
        mentions = int(base_mentions * market_state['digital_engagement_trend'])
        
        # Calculate sentiment
        sentiment = self.sentiment_model(placement_results)
        
        # Check for viral potential
        if np.random.random() > self.virality_threshold:
            mentions *= np.random.randint(5, 20)  # Viral multiplier
        
        return {
            'mentions': mentions,
            'sentiment': sentiment,
            'engagement_rate': np.random.beta(2, 5),
            'hashtag_performance': np.random.random()
        }
