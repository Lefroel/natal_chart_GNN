import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_mean_pool

class AstroGNN(nn.Module):
    def __init__(self, num_planets=12, num_houses=13, hidden_dim=32, heads=2, num_classes=100):  # Added num_classes parameter
        # ↓ FIX 1: Reduced hidden_dim from 64→32, heads from 4→2
        # This cuts model capacity by ~75% to prevent memorization
        super(AstroGNN, self).__init__()
        
        # 1. Embedding Layers for Categorical Node Features
        self.planet_embedding = nn.Embedding(num_planets, hidden_dim)
        self.house_embedding = nn.Embedding(num_houses, hidden_dim)
        
        # 2. Continuous Feature Projection
        self.continuous_proj = nn.Linear(4, hidden_dim)  # Changed from 6 to 4 to match actual features
        
        # 3. Initial Node Combination
        self.node_init = nn.Linear(hidden_dim * 3, hidden_dim)
        
        # 4. Edge Attribute Embedding
        self.edge_embedding = nn.Embedding(6, hidden_dim)
        
        # 5. Graph Transformer Encoder (GATv2)
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=True, edge_dim=hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim * heads)  # Added BatchNorm layer
        
        self.conv2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, concat=False, edge_dim=hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)  # Added BatchNorm layer
        
        # ↓ FIX 3: Increased dropout from 0.3→0.5
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(0.1)  # Added LeakyReLU for better gradient flow
        
        # 6. Single Classification Head (instead of multiple binary heads)
        # ↓ FIX 4: Changed to single classification head
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(32, 1)  # Single output for binary
        )
        
        # 7. Edge prediction module for pre-training
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, data, mode='fine-tune'):
        x_cont = data.x
        p_ids = data.planet_ids
        h_ids = data.house_ids
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        
        # Embed Categorical Inputs
        x_planet = self.planet_embedding(p_ids)
        x_house = self.house_embedding(h_ids)
        x_cont_proj = self.continuous_proj(x_cont)
        
        # Combine Node Features
        x = torch.cat([x_planet, x_house, x_cont_proj], dim=1)
        x = self.node_init(x)
        
        # Embed Edge Features
        if edge_attr.numel() > 0:
            edge_emb = self.edge_embedding(edge_attr.squeeze(-1))
        else:
            edge_emb = torch.zeros(0, x.shape[1]).to(x.device)

        # GAT Layers with Normalization
        x = self.conv1(x, edge_index, edge_emb)
        x = self.bn1(x)  # Added BatchNorm
        x = self.dropout(self.leaky_relu(x))
        
        x = self.conv2(x, edge_index, edge_emb)
        x = self.bn2(x)  # Added BatchNorm
        x = self.dropout(self.leaky_relu(x))
        
        # Global Pooling
        if hasattr(data, 'batch'):
            batch = data.batch
        else:
            batch = torch.zeros(data.num_nodes, dtype=torch.long).to(x.device)
            
        graph_emb = global_mean_pool(x, batch)
        
        logits = self.classification_head(graph_emb)
        return logits  # Shape: (batch, 1), no softmax here
    
    def predict_edge(self, src_emb, dst_emb):
        """
        Predicts whether an edge exists between two nodes based on their embeddings
        """
        edge_input = torch.cat([src_emb, dst_emb], dim=-1)
        pred = self.edge_predictor(edge_input)
        # Only squeeze the last dimension to avoid converting multi-element tensor to scalar
        return pred.squeeze(-1)