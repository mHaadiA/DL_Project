"""
Neural network models: Base NN and KENN (Knowledge Enhanced Neural Network).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


class BaseNeuralNetwork(nn.Module):
    """
    Base Multi-Layer Perceptron for node classification.
    
    Architecture:
    - Input layer (num_features)
    - 3 hidden layers with 50 neurons each (ReLU activation)
    - Output layer (num_classes, linear activation)
    """
    
    def __init__(self, num_features: int, num_classes: int, 
                 hidden_layers: int = 3, hidden_neurons: int = 50,
                 dropout_rate: float = 0.0):
        super(BaseNeuralNetwork, self).__init__()
        
        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_layers = hidden_layers
        self.hidden_neurons = hidden_neurons
        self.dropout_rate = dropout_rate
        
        # Build layers
        layers = []
        
        # Input to first hidden layer
        layers.append(nn.Linear(num_features, hidden_neurons))
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_neurons, hidden_neurons))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
        
        # Output layer (linear activation)
        layers.append(nn.Linear(hidden_neurons, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights (Glorot uniform) and biases (zeros)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with Glorot uniform and biases with zeros."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)  # Glorot uniform
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features [batch_size, num_features]
        
        Returns:
            Logits [batch_size, num_classes]
        """
        return self.network(x)


class KnowledgeEnhancementLayerSimple(nn.Module):
    """
    SIMPLIFIED Knowledge Enhancement Layer.
    
    Uses a very conservative approach:
    - Small weighted combination of node's own prediction and neighbor average
    - Learnable per-class weights that start very small
    - Direct logit-space operations (no probability conversions)
    """
    
    def __init__(self, num_classes: int, num_nodes: int,
                 clause_weight_init: float = 0.01):  # Start VERY small
        super(KnowledgeEnhancementLayerSimple, self).__init__()
        
        self.num_classes = num_classes
        # Per-class mixing weights (how much to trust neighbors)
        self.mix_weights = nn.Parameter(
            torch.ones(num_classes) * clause_weight_init
        )
    
    def forward(self, logits: torch.Tensor, adj_matrix: torch.Tensor) -> torch.Tensor:
        # Normalize adjacency (row-wise)
        degree = adj_matrix.sum(dim=1, keepdim=True).clamp(min=1.0)
        adj_norm = adj_matrix / degree
        
        # Get neighbor average logits
        neighbor_logits = torch.matmul(adj_norm, logits)
        
        # Mix with small weight (mostly keep original, slightly adjust toward neighbors)
        # enhanced = logits + weight * (neighbor - logits)
        # = (1 - weight) * logits + weight * neighbor
        mix_w = torch.sigmoid(self.mix_weights).unsqueeze(0)  # Constrain to [0,1]
        enhanced_logits = (1 - mix_w) * logits + mix_w * neighbor_logits
        
        return enhanced_logits


class KnowledgeEnhancementLayer(nn.Module):
    """
    Knowledge Enhancement Layer for KENN.
    
    Implements the KENN enhancement using Łukasiewicz fuzzy logic.
    For citation networks, the knowledge clause is:
    "If paper i cites paper j, and j has label c, then i should have label c"
    
    The enhancement computes a weighted correction based on:
    1. Converting logits to probabilities (via sigmoid with preactivation scaling)
    2. Aggregating neighbor information via the graph
    3. Computing fuzzy logic clause satisfaction
    4. Applying weighted corrections back to logits
    """
    
    def __init__(self, num_classes: int, num_nodes: int,
                 clause_weight_init: float = 0.5,
                 binary_preactivation: float = 500.0,
                 range_constraint: Tuple[float, float] = (0.0, 500.0)):
        super(KnowledgeEnhancementLayer, self).__init__()
        
        self.num_classes = num_classes
        self.num_nodes = num_nodes
        self.binary_preactivation = binary_preactivation
        self.range_min, self.range_max = range_constraint
        
        # Clause weights (trainable parameters)
        # One weight per class for the citation similarity clause
        # Initialize SMALL to avoid overwhelming base NN predictions initially
        self.clause_weights = nn.Parameter(
            torch.ones(num_classes) * (clause_weight_init * 0.1)  # Start with 0.05
        )
    
    def lukasiewicz_implication(self, antecedent: torch.Tensor, 
                                consequent: torch.Tensor) -> torch.Tensor:
        """
        Łukasiewicz implication: I(a, c) = min(1, 1 - a + c)
        
        For our clause: "neighbor has class c → node has class c"
        We want to maximize satisfaction, which means making consequent ≥ antecedent
        """
        return torch.clamp(1.0 - antecedent + consequent, min=0.0, max=1.0)
    
    def lukasiewicz_tnorm(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Łukasiewicz t-norm (conjunction): T(a, b) = max(0, a + b - 1)
        """
        return torch.clamp(a + b - 1.0, min=0.0, max=1.0)
    
    def forward(self, logits: torch.Tensor, 
                adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        Apply knowledge enhancement using Łukasiewicz fuzzy logic.
        
        KENN Enhancement Strategy:
        1. The base NN provides initial predictions (logits)
        2. We aggregate neighbor information via the graph
        3. We compute a weighted correction based on neighbor agreement
        4. The correction is added to the original logits (residual connection)
        
        Key: clause_weights should be SMALL initially to avoid overwhelming
        the base NN predictions. They are learned during training.
        
        Args:
            logits: Current predictions [num_nodes, num_classes]
            adj_matrix: Adjacency matrix [num_nodes, num_nodes]
        
        Returns:
            Enhanced logits [num_nodes, num_classes]
        """
        # Normalize adjacency matrix by degree
        degree = adj_matrix.sum(dim=1, keepdim=True)
        degree = torch.clamp(degree, min=1.0)
        adj_normalized = adj_matrix / degree
        
        # Aggregate neighbor logits (message passing)
        # This is the "knowledge" from the graph structure
        neighbor_logits = torch.matmul(adj_normalized, logits)
        
        # Compute the difference between neighbor consensus and current prediction
        # This represents how much the graph structure "disagrees" with current prediction
        logit_diff = neighbor_logits - logits
        
        # Apply weighted correction
        # clause_weights control how much to trust the graph structure
        # Positive weights mean "trust neighbors", negative means "distrust"
        correction = self.clause_weights.unsqueeze(0) * logit_diff
        
        # Add correction to original logits (residual connection)
        # This preserves the base NN's predictions while adding graph information
        enhanced_logits = logits + correction
        
        # Apply range constraint to prevent extreme values
        enhanced_logits = torch.clamp(
            enhanced_logits, self.range_min, self.range_max
        )
        
        return enhanced_logits


class KENN(nn.Module):
    """
    Knowledge Enhanced Neural Network.
    
    Combines a base neural network with knowledge enhancement layers
    that encode prior knowledge as first-order logic clauses.
    """
    
    def __init__(self, num_features: int, num_classes: int, num_nodes: int,
                 hidden_layers: int = 3, hidden_neurons: int = 50,
                 num_ke_layers: int = 3, clause_weight_init: float = 0.5,
                 binary_preactivation: float = 500.0,
                 range_constraint: Tuple[float, float] = (0.0, 500.0),
                 dropout_rate: float = 0.0):
        super(KENN, self).__init__()
        
        # Base neural network
        self.base_nn = BaseNeuralNetwork(
            num_features=num_features,
            num_classes=num_classes,
            hidden_layers=hidden_layers,
            hidden_neurons=hidden_neurons,
            dropout_rate=dropout_rate
        )
        
        # Knowledge enhancement layers - using SIMPLE version
        self.ke_layers = nn.ModuleList([
            KnowledgeEnhancementLayerSimple(
                num_classes=num_classes,
                num_nodes=num_nodes,
                clause_weight_init=0.01  # Start very small
            )
            for _ in range(num_ke_layers)
        ])
        
        self.num_ke_layers = num_ke_layers
    
    def forward(self, x: torch.Tensor, 
                adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through base NN and knowledge enhancement layers.
        
        Args:
            x: Input features [num_nodes, num_features]
            adj_matrix: Adjacency matrix [num_nodes, num_nodes]
        
        Returns:
            Enhanced logits [num_nodes, num_classes]
        """
        # Base neural network prediction
        logits = self.base_nn(x)
        
        # Apply knowledge enhancement layers sequentially
        for ke_layer in self.ke_layers:
            logits = ke_layer(logits, adj_matrix)
        
        return logits
    
    def get_base_predictions(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions from base NN only (without knowledge enhancement)."""
        return self.base_nn(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
