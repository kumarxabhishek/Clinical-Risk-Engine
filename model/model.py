import torch
import torch.nn as nn

class ClinicalRiskMLP(nn.Module):
    """Multi-Layer Perceptron (MLP) for predicting patient mortality risk.

    Architecture:
    - Input Layer: 20 features
    - Hidden Layers: [256, 128, 64]
    - Each hidden layer block: Linear -> BatchNorm1d -> ReLU -> Dropout(0.3)
    - Output Layer: 1 neuron (outputs raw logits)
    """
    def __init__(self, input_dim: int = 20, hidden_dims: list = [256, 128, 64], dropout: float = 0.3):
        """Initializes the ClinicalRiskMLP model.

        Args:
            input_dim: Number of input features (default: 20).
            hidden_dims: List of dimensions for the hidden layers (default: [256, 128, 64]).
            dropout: Dropout probability (default: 0.3).
        """
        super(ClinicalRiskMLP, self).__init__()
        
        layers = []
        current_dim = input_dim
        
        # Build hidden layers
        for h_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            current_dim = h_dim
            
        # Output layer - single logit output
        # Sigmoid is NOT applied here to allow stable training using BCEWithLogitsLoss.
        # Sigmoid is applied during evaluation and inference.
        layers.append(nn.Linear(current_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Output tensor of shape (batch_size, 1) containing raw logits.
        """
        return self.network(x)
