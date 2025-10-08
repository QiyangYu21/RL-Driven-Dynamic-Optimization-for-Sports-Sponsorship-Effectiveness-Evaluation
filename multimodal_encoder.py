"""
Multi-modal State Encoder for Sports Sponsorship RL System
Integrates Computer Vision, NLP, and Graph Neural Networks
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool
from torch_geometric.data import Data, Batch
from transformers import RobertaModel, RobertaTokenizer
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import cv2
from ultralytics import YOLO
from collections import deque
import time

class MultiModalBottleneckTransformer(nn.Module):
    """
    Multimodal Bottleneck Transformer for efficient cross-modal fusion
    Based on Google Research MBT architecture
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Modal-specific encoders
        self.temporal_dim = config.state_dim // 3
        self.spatial_dim = config.state_dim // 3
        self.context_dim = config.state_dim // 3
        
        # Bottleneck tokens
        self.num_bottlenecks = 8
        self.bottleneck_tokens = nn.Parameter(
            torch.randn(1, self.num_bottlenecks, config.state_dim)
        )
        
        # Cross-attention layers
        self.temporal_cross_attn = nn.MultiheadAttention(
            config.state_dim, num_heads=8, batch_first=True
        )
        self.spatial_cross_attn = nn.MultiheadAttention(
            config.state_dim, num_heads=8, batch_first=True
        )
        self.context_cross_attn = nn.MultiheadAttention(
            config.state_dim, num_heads=8, batch_first=True
        )
        
        # Self-attention for bottleneck refinement
        self.bottleneck_self_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.state_dim,
                nhead=8,
                dim_feedforward=2048,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=3
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.LayerNorm(config.state_dim),
            nn.Linear(config.state_dim, config.state_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, temporal_features, spatial_features, context_features):
        batch_size = temporal_features.shape[0]
        
        # Expand bottleneck tokens for batch
        bottleneck = self.bottleneck_tokens.expand(batch_size, -1, -1)
        
        # Cross-attention with each modality
        bottleneck_t, _ = self.temporal_cross_attn(
            bottleneck, temporal_features, temporal_features
        )
        bottleneck_s, _ = self.spatial_cross_attn(
            bottleneck, spatial_features, spatial_features
        )
        bottleneck_c, _ = self.context_cross_attn(
            bottleneck, context_features, context_features
        )
        
        # Combine bottlenecks
        combined_bottleneck = bottleneck_t + bottleneck_s + bottleneck_c
        
        # Self-attention refinement
        refined = self.bottleneck_self_attn(combined_bottleneck)
        
        # Global pooling and projection
        output = refined.mean(dim=1)  # Average over bottleneck dimension
        output = self.output_projection(output)
        
        return output

class ComputerVisionEncoder(nn.Module):
    """
    Real-time brand exposure measurement using YOLOv8 and tracking
    """
    def __init__(self, cv_config):
        super().__init__()
        self.config = cv_config
        
        # YOLOv8 for logo detection
        self.detector = YOLO('yolov8x.pt')
        
        # Feature extractor CNN
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # ResNet-style blocks
            self._make_resblock(64, 128, 2),
            self._make_resblock(128, 256, 2),
            self._make_resblock(256, 512, 2),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Exposure quality scorer
        self.quality_scorer = nn.Sequential(
            nn.Linear(256 + 4, 128),  # features + bbox info
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Tracking history
        self.tracking_history = deque(maxlen=30)
        self.last_frame_time = 0
    
    def _make_resblock(self, in_channels, out_channels, num_blocks):
        layers = []
        layers.append(ResBlock(in_channels, out_channels, stride=2))
        for _ in range(1, num_blocks):
            layers.append(ResBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def detect_logos(self, frame):
        """Detect brand logos in frame"""
        results = self.detector(frame, conf=self.config.confidence_threshold)
        detections = []
        
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'class': cls,
                        'area': (x2-x1) * (y2-y1)
                    })
        
        return detections
    
    def calculate_exposure_quality(self, detection, frame_shape):
        """Calculate quality score for brand exposure"""
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        
        # Normalized position and size
        frame_h, frame_w = frame_shape[:2]
        center_x = (x1 + x2) / 2 / frame_w
        center_y = (y1 + y2) / 2 / frame_h
        width = (x2 - x1) / frame_w
        height = (y2 - y1) / frame_h
        
        # Prominence factors
        size_factor = width * height
        centrality = 1 - np.sqrt((center_x - 0.5)**2 + (center_y - 0.5)**2)
        clarity = detection['confidence']
        
        # Combined quality score
        quality = (size_factor * 0.3 + centrality * 0.3 + clarity * 0.4)
        
        return quality
    
    def forward(self, frames):
        """
        Process batch of frames
        Args:
            frames: Tensor of shape (B, T, C, H, W)
        Returns:
            features: Tensor of shape (B, T, 256)
        """
        batch_size, seq_len = frames.shape[:2]
        features = []
        
        for b in range(batch_size):
            seq_features = []
            for t in range(seq_len):
                frame = frames[b, t]
                
                # Extract CNN features
                frame_features = self.feature_extractor(frame.unsqueeze(0))
                
                # Detect logos and calculate exposure
                frame_np = frame.permute(1, 2, 0).cpu().numpy()
                frame_np = (frame_np * 255).astype(np.uint8)
                detections = self.detect_logos(frame_np)
                
                # Aggregate exposure metrics
                if detections:
                    exposure_scores = []
                    for det in detections:
                        quality = self.calculate_exposure_quality(det, frame_np.shape)
                        exposure_scores.append(quality)
                    
                    avg_exposure = np.mean(exposure_scores)
                    max_exposure = np.max(exposure_scores)
                    num_brands = len(detections)
                    total_area = sum([d['area'] for d in detections])
                else:
                    avg_exposure = max_exposure = num_brands = total_area = 0
                
                # Combine features with exposure metrics
                exposure_tensor = torch.tensor(
                    [avg_exposure, max_exposure, num_brands, total_area / (frame_np.shape[0] * frame_np.shape[1])],
                    dtype=torch.float32, device=frame_features.device
                )
                
                combined = torch.cat([frame_features, exposure_tensor.unsqueeze(0)], dim=1)
                quality_score = self.quality_scorer(combined)
                
                # Weight features by quality
                weighted_features = frame_features * quality_score
                seq_features.append(weighted_features)
            
            features.append(torch.stack(seq_features, dim=1))
        
        return torch.stack(features, dim=0)

class ResBlock(nn.Module):
    """Residual block for feature extraction"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class NLPSentimentEncoder(nn.Module):
    """
    RoBERTa-based sentiment analysis for social media monitoring
    """
    def __init__(self, nlp_config):
        super().__init__()
        self.config = nlp_config
        
        # Load pre-trained RoBERTa
        self.tokenizer = RobertaTokenizer.from_pretrained(nlp_config.language_model)
        self.roberta = RobertaModel.from_pretrained(nlp_config.language_model)
        
        # Sentiment classification head
        self.sentiment_classifier = nn.Sequential(
            nn.Linear(self.roberta.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(nlp_config.dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(nlp_config.dropout),
            nn.Linear(256, nlp_config.sentiment_classes)
        )
        
        # Engagement predictor
        self.engagement_predictor = nn.Sequential(
            nn.Linear(self.roberta.config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # likes, retweets, replies
        )
        
        # Brand mention extractor
        self.brand_attention = nn.MultiheadAttention(
            self.roberta.config.hidden_size, num_heads=8, batch_first=True
        )
        
    def extract_brand_mentions(self, text_embeddings, attention_mask):
        """Extract brand-specific features using attention"""
        # Create brand query tokens (learnable)
        batch_size = text_embeddings.shape[0]
        brand_query = self.brand_attention.in_proj_weight[:self.roberta.config.hidden_size].unsqueeze(0)
        brand_query = brand_query.expand(batch_size, 1, -1)
        
        # Apply attention to find brand mentions
        brand_features, attention_weights = self.brand_attention(
            brand_query, text_embeddings, text_embeddings,
            key_padding_mask=~attention_mask.bool()
        )
        
        return brand_features.squeeze(1), attention_weights
    
    def forward(self, texts, metadata=None):
        """
        Process batch of texts
        Args:
            texts: List of strings
            metadata: Optional dict with engagement metrics
        Returns:
            features: Tensor of shape (B, 768)
            sentiments: Tensor of shape (B, 5)
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        # Get RoBERTa embeddings
        outputs = self.roberta(
            input_ids=encoded['input_ids'],
            attention_mask=encoded['attention_mask']
        )
        
        # Pool token embeddings
        text_embeddings = outputs.last_hidden_state
        pooled = outputs.pooler_output
        
        # Extract brand features
        brand_features, brand_attention = self.extract_brand_mentions(
            text_embeddings, encoded['attention_mask']
        )
        
        # Predict sentiment
        sentiments = self.sentiment_classifier(pooled)
        sentiment_probs = F.softmax(sentiments, dim=-1)
        
        # Predict engagement
        engagement = self.engagement_predictor(pooled)
        engagement = F.relu(engagement)  # Ensure non-negative
        
        # Combine features
        combined_features = torch.cat([
            pooled,
            brand_features,
            sentiment_probs,
            engagement
        ], dim=-1)
        
        return combined_features, sentiment_probs

class GraphInfluenceNetwork(nn.Module):
    """
    GraphSAGE for modeling sponsor-team-fan relationships
    """
    def __init__(self, gnn_config):
        super().__init__()
        self.config = gnn_config
        
        # Node type embeddings
        self.node_embeddings = nn.ModuleDict({
            node_type: nn.Embedding(10000, gnn_config.node_features)
            for node_type in gnn_config.node_types
        })
        
        # GraphSAGE layers
        self.conv1 = SAGEConv(
            gnn_config.node_features,
            gnn_config.node_features * 2,
            aggr='mean'
        )
        self.conv2 = SAGEConv(
            gnn_config.node_features * 2,
            gnn_config.node_features * 2,
            aggr='mean'
        )
        self.conv3 = SAGEConv(
            gnn_config.node_features * 2,
            gnn_config.node_features,
            aggr='mean'
        )
        
        # Attention aggregator
        self.attention = nn.Sequential(
            nn.Linear(gnn_config.node_features, gnn_config.node_features),
            nn.Tanh(),
            nn.Linear(gnn_config.node_features, 1, bias=False)
        )
        
        # Edge type embeddings
        self.edge_embeddings = nn.Embedding(
            len(gnn_config.edge_types),
            gnn_config.edge_features
        )
        
        # Influence scorer
        self.influence_scorer = nn.Sequential(
            nn.Linear(gnn_config.node_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, graph_data):
        """
        Process graph data
        Args:
            graph_data: PyG Data object with node features, edge indices, etc.
        Returns:
            influence_scores: Tensor of shape (num_nodes,)
            graph_embedding: Tensor of shape (embedding_dim,)
        """
        x = graph_data.x
        edge_index = graph_data.edge_index
        batch = graph_data.batch if hasattr(graph_data, 'batch') else None
        
        # Apply GraphSAGE convolutions
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        
        x = self.conv3(x, edge_index)
        
        # Calculate influence scores
        influence_scores = self.influence_scorer(x).squeeze()
        
        # Graph-level embedding using attention pooling
        if batch is not None:
            attention_weights = self.attention(x)
            attention_weights = F.softmax(attention_weights, dim=0)
            graph_embedding = global_mean_pool(x * attention_weights, batch)
        else:
            graph_embedding = x.mean(dim=0, keepdim=True)
        
        return influence_scores, graph_embedding

class TemporalEncoder(nn.Module):
    """
    LSTM-based temporal encoding for sequential data
    """
    def __init__(self, input_dim, hidden_dim, num_layers=2):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.output_projection = nn.Linear(hidden_dim * 2, hidden_dim)
    
    def forward(self, x, lengths=None):
        """
        Process sequential data
        Args:
            x: Tensor of shape (B, T, D)
            lengths: Optional tensor of sequence lengths
        Returns:
            output: Tensor of shape (B, hidden_dim)
        """
        # Pack if lengths provided
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
        
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Unpack if needed
        if lengths is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True
            )
        
        # Attention pooling
        attention_weights = self.attention(lstm_out)
        attention_weights = F.softmax(attention_weights, dim=1)
        attended = (lstm_out * attention_weights).sum(dim=1)
        
        output = self.output_projection(attended)
        
        return output

class MultiModalStateEncoder(nn.Module):
    """
    Complete multi-modal state encoder integrating all components
    """
    def __init__(self, system_config, cv_config, nlp_config, gnn_config):
        super().__init__()
        
        self.config = system_config
        
        # Component encoders
        self.cv_encoder = ComputerVisionEncoder(cv_config)
        self.nlp_encoder = NLPSentimentEncoder(nlp_config)
        self.gnn_encoder = GraphInfluenceNetwork(gnn_config)
        
        # Temporal encoder for sequential features
        self.temporal_encoder = TemporalEncoder(
            input_dim=256,  # CV features
            hidden_dim=system_config.state_dim // 3
        )
        
        # Spatial encoder for venue/geographic features
        self.spatial_encoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, system_config.state_dim // 3),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Context encoder for market conditions
        self.context_encoder = nn.Sequential(
            nn.Linear(nlp_config.embedding_dim + gnn_config.node_features, 512),
            nn.ReLU(),
            nn.Linear(512, system_config.state_dim // 3),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Multi-modal fusion
        self.fusion = MultiModalBottleneckTransformer(system_config)
        
    def forward(self, visual_data, text_data, graph_data, spatial_features, market_features):
        """
        Encode multi-modal state
        Args:
            visual_data: Video frames or images
            text_data: Social media texts
            graph_data: Graph structure data
            spatial_features: Venue and geographic features
            market_features: Market condition features
        Returns:
            state: Unified state representation of shape (B, state_dim)
        """
        # Process visual data
        if visual_data is not None:
            cv_features = self.cv_encoder(visual_data)
            temporal_features = self.temporal_encoder(cv_features)
        else:
            temporal_features = torch.zeros(
                1, self.config.state_dim // 3,
                device=next(self.parameters()).device
            )
        
        # Process text data
        if text_data is not None:
            nlp_features, sentiments = self.nlp_encoder(text_data)
        else:
            nlp_features = torch.zeros(
                1, self.nlp_config.embedding_dim,
                device=next(self.parameters()).device
            )
        
        # Process graph data
        if graph_data is not None:
            influence_scores, graph_features = self.gnn_encoder(graph_data)
        else:
            graph_features = torch.zeros(
                1, self.gnn_config.node_features,
                device=next(self.parameters()).device
            )
        
        # Encode spatial features
        if spatial_features is not None:
            spatial_encoded = self.spatial_encoder(spatial_features)
        else:
            spatial_encoded = torch.zeros(
                1, self.config.state_dim // 3,
                device=next(self.parameters()).device
            )
        
        # Combine context features
        context_combined = torch.cat([nlp_features, graph_features], dim=-1)
        context_encoded = self.context_encoder(context_combined)
        
        # Multi-modal fusion
        state = self.fusion(
            temporal_features.unsqueeze(1),
            spatial_encoded.unsqueeze(1),
            context_encoded.unsqueeze(1)
        )
        
        return state
