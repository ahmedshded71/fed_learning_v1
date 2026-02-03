# ==============================================================================
# Enhanced Model Builder for Federated Learning
# ==============================================================================
"""
Advanced neural network builder with support for:
- Multiple activation functions (ReLU, GELU, SiLU, etc.)
- Batch Normalization
- Residual connections
- Weight initialization strategies
- Layer-wise configurations
"""

import torch
import torch.nn as nn
from typing import List, Optional, Literal
from enum import Enum


class InitStrategy(str, Enum):
    """Weight initialization strategies."""
    XAVIER_UNIFORM = "xavier_uniform"
    XAVIER_NORMAL = "xavier_normal"
    KAIMING_UNIFORM = "kaiming_uniform"
    KAIMING_NORMAL = "kaiming_normal"
    ORTHOGONAL = "orthogonal"
    DEFAULT = "default"


def get_activation(name: str) -> nn.Module:
    """
    Maps a string name to a PyTorch activation function.

    Parameters:
    - name (str): Name of the activation function.

    Returns:
    - nn.Module: Corresponding activation function module.
    """
    name = name.lower()
    activations = {
        'relu': nn.ReLU(),
        'tanh': nn.Tanh(),
        'sigmoid': nn.Sigmoid(),
        'leakyrelu': nn.LeakyReLU(negative_slope=0.01),
        'elu': nn.ELU(alpha=1.0),
        'selu': nn.SELU(),
        'gelu': nn.GELU(),
        'silu': nn.SiLU(),  # Also known as Swish
        'mish': nn.Mish(),
        'softmax': nn.Softmax(dim=1),
        'logsoftmax': nn.LogSoftmax(dim=1),
        'prelu': nn.PReLU(),
        'hardswish': nn.Hardswish(),
        'none': nn.Identity(),
    }
    
    if name not in activations:
        raise ValueError(f"Unsupported activation: {name}. Available: {list(activations.keys())}")
    
    return activations[name]


def initialize_weights(module: nn.Module, strategy: InitStrategy = InitStrategy.KAIMING_NORMAL):
    """
    Initialize weights of a module using the specified strategy.
    
    Parameters:
    - module: PyTorch module to initialize
    - strategy: Weight initialization strategy
    """
    if isinstance(module, nn.Linear):
        if strategy == InitStrategy.XAVIER_UNIFORM:
            nn.init.xavier_uniform_(module.weight)
        elif strategy == InitStrategy.XAVIER_NORMAL:
            nn.init.xavier_normal_(module.weight)
        elif strategy == InitStrategy.KAIMING_UNIFORM:
            nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
        elif strategy == InitStrategy.KAIMING_NORMAL:
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        elif strategy == InitStrategy.ORTHOGONAL:
            nn.init.orthogonal_(module.weight)
        
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class ResidualBlock(nn.Module):
    """
    A residual block with optional batch normalization.
    
    Implements: output = activation(batch_norm(linear(x))) + x
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = 'relu',
        use_batch_norm: bool = True,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        
        self.use_residual = (in_features == out_features)
        
        layers = [nn.Linear(in_features, out_features)]
        
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(out_features))
        
        layers.append(get_activation(activation))
        
        if dropout_rate > 0:
            layers.append(nn.Dropout(p=dropout_rate))
        
        self.block = nn.Sequential(*layers)
        
        # Projection layer if dimensions don't match
        if not self.use_residual:
            self.projection = nn.Linear(in_features, out_features)
        else:
            self.projection = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        
        if self.use_residual:
            out = out + x
        elif self.projection is not None:
            out = out + self.projection(x)
        
        return out


class EnhancedFeedForward(nn.Module):
    """
    Enhanced feedforward neural network with advanced features.
    
    Features:
    - Configurable hidden layers and activations
    - Optional batch normalization
    - Optional residual connections
    - Dropout regularization
    - Weight initialization strategies
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int],
        output_dim: int,
        activations: List[str],
        output_activation: Optional[str] = None,
        dropout_rate: float = 0.3,
        use_batch_norm: bool = False,
        use_residual: bool = False,
        init_strategy: InitStrategy = InitStrategy.KAIMING_NORMAL
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for i, layer_dim in enumerate(hidden_layers):
            if use_residual and i > 0:
                # Use residual blocks for all but the first layer
                layers.append(ResidualBlock(
                    prev_dim,
                    layer_dim,
                    activation=activations[i] if i < len(activations) else 'relu',
                    use_batch_norm=use_batch_norm,
                    dropout_rate=dropout_rate
                ))
            else:
                # Standard layers
                layers.append(nn.Linear(prev_dim, layer_dim))
                
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(layer_dim))
                
                activation = activations[i] if i < len(activations) else 'relu'
                layers.append(get_activation(activation))
                
                if dropout_rate > 0:
                    layers.append(nn.Dropout(p=dropout_rate))
            
            prev_dim = layer_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        if output_activation:
            layers.append(get_activation(output_activation))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        if init_strategy != InitStrategy.DEFAULT:
            self.network.apply(lambda m: initialize_weights(m, init_strategy))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_model(
    input_dim: int,
    hidden_layers: List[int],
    output_dim: int,
    activations: List[str],
    output_activation: Optional[str] = None,
    dropout_rate: float = 0.3,
    use_batch_norm: bool = False,
    use_residual: bool = False,
    init_strategy: str = "kaiming_normal"
) -> nn.Module:
    """
    Build a feedforward neural network with customizable architecture.

    Parameters:
    - input_dim (int): Number of input features.
    - hidden_layers (list of int): Sizes of hidden layers.
    - output_dim (int): Size of the output layer (e.g. number of classes).
    - activations (list of str): Activation functions for hidden layers.
    - output_activation (str or None): Optional activation function for the output layer.
    - dropout_rate (float): Dropout rate to apply after each activation (default 0.3).
    - use_batch_norm (bool): Whether to use batch normalization (default False).
    - use_residual (bool): Whether to use residual connections (default False).
    - init_strategy (str): Weight initialization strategy (default "kaiming_normal").

    Returns:
    - nn.Module: The constructed neural network model.
    """
    # Convert init strategy string to enum
    try:
        init_strat = InitStrategy(init_strategy.lower())
    except ValueError:
        init_strat = InitStrategy.DEFAULT
    
    return EnhancedFeedForward(
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        output_dim=output_dim,
        activations=activations,
        output_activation=output_activation,
        dropout_rate=dropout_rate,
        use_batch_norm=use_batch_norm,
        use_residual=use_residual,
        init_strategy=init_strat
    )


def build_simple_model(
    input_dim: int,
    hidden_layers: List[int],
    output_dim: int,
    activations: List[str],
    output_activation: Optional[str] = None,
    dropout_rate: float = 0.3
) -> nn.Sequential:
    """
    Build a simple feedforward neural network (backward compatible).
    
    This is a simplified version that maintains compatibility with existing code.
    """
    layers = []
    prev_dim = input_dim

    # Hidden layers + activation + dropout
    for i, layer_dim in enumerate(hidden_layers):
        layers.append(nn.Linear(prev_dim, layer_dim))
        activation = activations[i] if i < len(activations) else 'relu'
        layers.append(get_activation(activation))
        if dropout_rate > 0:
            layers.append(nn.Dropout(p=dropout_rate))
        prev_dim = layer_dim

    # Output layer
    layers.append(nn.Linear(prev_dim, output_dim))

    # Optional output activation (e.g., softmax, sigmoid)
    if output_activation:
        layers.append(get_activation(output_activation))

    return nn.Sequential(*layers)


# ==============================================================================
# Model Summary Utility
# ==============================================================================

def model_summary(model: nn.Module, input_dim: int = None) -> str:
    """
    Generate a string summary of the model architecture.
    
    Parameters:
    - model: PyTorch model
    - input_dim: Input dimension for shape inference
    
    Returns:
    - String containing model summary
    """
    summary_lines = ["=" * 60]
    summary_lines.append("MODEL SUMMARY")
    summary_lines.append("=" * 60)
    
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        summary_lines.append(f"  {name}: {list(param.shape)}")
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    summary_lines.append("-" * 60)
    summary_lines.append(f"Total parameters: {total_params:,}")
    summary_lines.append(f"Trainable parameters: {trainable_params:,}")
    summary_lines.append(f"Non-trainable parameters: {total_params - trainable_params:,}")
    summary_lines.append("=" * 60)
    
    return "\n".join(summary_lines)


if __name__ == "__main__":
    # Test the model builder
    print("Testing Enhanced Model Builder...")
    
    # Test basic model
    model1 = build_model(
        input_dim=30,
        hidden_layers=[256, 128, 64, 32],
        output_dim=2,
        activations=['relu', 'relu', 'relu', 'relu'],
        output_activation='sigmoid',
        dropout_rate=0.3
    )
    print("\n1. Basic Model:")
    print(model_summary(model1))
    
    # Test model with batch norm
    model2 = build_model(
        input_dim=30,
        hidden_layers=[256, 128, 64],
        output_dim=2,
        activations=['gelu', 'gelu', 'gelu'],
        output_activation='sigmoid',
        dropout_rate=0.2,
        use_batch_norm=True
    )
    print("\n2. Model with Batch Normalization:")
    print(model_summary(model2))
    
    # Test model with residual connections
    model3 = build_model(
        input_dim=30,
        hidden_layers=[128, 128, 128, 128],  # Same dimensions for residual
        output_dim=2,
        activations=['silu', 'silu', 'silu', 'silu'],
        output_activation='sigmoid',
        dropout_rate=0.1,
        use_residual=True,
        use_batch_norm=True
    )
    print("\n3. Model with Residual Connections:")
    print(model_summary(model3))
    
    # Test forward pass
    x = torch.randn(16, 30)
    y1 = model1(x)
    y2 = model2(x)
    y3 = model3(x)
    print(f"\nForward pass test: input {x.shape} -> output {y1.shape}")
    print("✓ All models working correctly!")
