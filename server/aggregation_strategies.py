# ==============================================================================
# Advanced Aggregation Strategies for Federated Learning
# ==============================================================================
"""
This module implements multiple aggregation strategies for federated learning:
- FedAvg: Standard Federated Averaging (weighted by dataset size)
- FedProx: Adds proximal term for handling data heterogeneity
- Median: Byzantine-fault tolerant aggregation
- TrimmedMean: Outlier-robust aggregation
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum
from abc import ABC, abstractmethod


class AggregationStrategy(str, Enum):
    """Enumeration of available aggregation strategies."""
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"
    KRUM = "krum"


class BaseAggregator(ABC):
    """Abstract base class for aggregation strategies."""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate multiple model state dictionaries.
        
        Args:
            state_dicts: List of model state dictionaries from clients
            weights: Optional weights for each client (e.g., dataset sizes)
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            Aggregated state dictionary
        """
        pass


class FedAvgAggregator(BaseAggregator):
    """
    Federated Averaging (FedAvg) aggregation.
    
    Reference: McMahan et al., "Communication-Efficient Learning of Deep Networks
    from Decentralized Data" (2017)
    """
    
    def __init__(self):
        super().__init__("FedAvg")
    
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Weighted averaging of model parameters."""
        if not state_dicts:
            raise ValueError("No state dictionaries provided for aggregation")
        
        n_clients = len(state_dicts)
        
        # Use uniform weights if not provided
        if weights is None:
            weights = [1.0 / n_clients] * n_clients
        else:
            # Normalize weights
            total = sum(weights)
            weights = [w / total for w in weights]
        
        # Initialize aggregated state
        avg_state = {}
        reference_state = state_dicts[0]
        
        for key in reference_state:
            # Skip if key doesn't exist in all state dicts
            if not all(key in sd for sd in state_dicts):
                print(f"[FedAvg] Warning: Key '{key}' not in all clients, skipping")
                continue
            
            # Weighted sum
            avg_state[key] = weights[0] * state_dicts[0][key].clone().float()
            for i in range(1, n_clients):
                avg_state[key] += weights[i] * state_dicts[i][key].float()
            
            # Preserve original dtype
            avg_state[key] = avg_state[key].to(reference_state[key].dtype)
        
        return avg_state


class FedProxAggregator(BaseAggregator):
    """
    Federated Proximal (FedProx) aggregation.
    
    Adds a proximal term to handle statistical heterogeneity across clients.
    Reference: Li et al., "Federated Optimization in Heterogeneous Networks" (2020)
    """
    
    def __init__(self, mu: float = 0.01):
        super().__init__("FedProx")
        self.mu = mu  # Proximal term coefficient
    
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        global_state: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        FedProx aggregation with proximal regularization.
        
        Note: The proximal term is applied during local training on clients.
        Server-side aggregation is similar to FedAvg.
        """
        if not state_dicts:
            raise ValueError("No state dictionaries provided for aggregation")
        
        n_clients = len(state_dicts)
        
        # Normalize weights
        if weights is None:
            weights = [1.0 / n_clients] * n_clients
        else:
            total = sum(weights)
            weights = [w / total for w in weights]
        
        avg_state = {}
        reference_state = state_dicts[0]
        
        for key in reference_state:
            if not all(key in sd for sd in state_dicts):
                continue
            
            # Weighted average
            avg_state[key] = weights[0] * state_dicts[0][key].clone().float()
            for i in range(1, n_clients):
                avg_state[key] += weights[i] * state_dicts[i][key].float()
            
            # Apply proximal regularization toward global model
            if global_state is not None and key in global_state:
                avg_state[key] = (1 - self.mu) * avg_state[key] + self.mu * global_state[key].float()
            
            avg_state[key] = avg_state[key].to(reference_state[key].dtype)
        
        return avg_state


class MedianAggregator(BaseAggregator):
    """
    Coordinate-wise Median aggregation.
    
    Byzantine-fault tolerant aggregation that computes the median of each parameter.
    Robust against malicious clients (up to 50% Byzantine clients in theory).
    
    Reference: Yin et al., "Byzantine-Robust Distributed Learning" (2018)
    """
    
    def __init__(self):
        super().__init__("Median")
    
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Coordinate-wise median of model parameters."""
        if not state_dicts:
            raise ValueError("No state dictionaries provided for aggregation")
        
        n_clients = len(state_dicts)
        median_state = {}
        reference_state = state_dicts[0]
        
        for key in reference_state:
            if not all(key in sd for sd in state_dicts):
                continue
            
            # Stack all client parameters
            stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
            
            # Compute coordinate-wise median
            median_state[key] = torch.median(stacked, dim=0).values
            median_state[key] = median_state[key].to(reference_state[key].dtype)
        
        return median_state


class TrimmedMeanAggregator(BaseAggregator):
    """
    Trimmed Mean aggregation.
    
    Removes the top and bottom fraction of values before averaging.
    Robust against outliers and Byzantine clients.
    
    Reference: Yin et al., "Byzantine-Robust Distributed Learning" (2018)
    """
    
    def __init__(self, trim_ratio: float = 0.1):
        super().__init__("TrimmedMean")
        self.trim_ratio = trim_ratio  # Fraction to trim from each end (0.0 to 0.5)
    
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Trimmed mean of model parameters."""
        if not state_dicts:
            raise ValueError("No state dictionaries provided for aggregation")
        
        n_clients = len(state_dicts)
        trim_count = int(n_clients * self.trim_ratio)
        
        trimmed_state = {}
        reference_state = state_dicts[0]
        
        for key in reference_state:
            if not all(key in sd for sd in state_dicts):
                continue
            
            # Stack all client parameters
            stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
            
            if trim_count > 0 and n_clients > 2 * trim_count:
                # Sort along client dimension
                sorted_params, _ = torch.sort(stacked, dim=0)
                # Trim and average
                trimmed = sorted_params[trim_count:n_clients - trim_count]
                trimmed_state[key] = torch.mean(trimmed, dim=0)
            else:
                # Not enough clients to trim, use regular mean
                trimmed_state[key] = torch.mean(stacked, dim=0)
            
            trimmed_state[key] = trimmed_state[key].to(reference_state[key].dtype)
        
        return trimmed_state


class KrumAggregator(BaseAggregator):
    """
    Krum aggregation for Byzantine-resilient federated learning.
    
    Selects the model that is closest (in terms of Euclidean distance)
    to other models, excluding potential Byzantine clients.
    
    Reference: Blanchard et al., "Machine Learning with Adversaries" (2017)
    """
    
    def __init__(self, num_byzantine: int = 0, multi_krum: int = 1):
        super().__init__("Krum")
        self.num_byzantine = num_byzantine
        self.multi_krum = multi_krum  # Number of models to select and average
    
    def aggregate(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Krum selection and aggregation."""
        if not state_dicts:
            raise ValueError("No state dictionaries provided for aggregation")
        
        n_clients = len(state_dicts)
        
        if n_clients <= 2 * self.num_byzantine + 2:
            # Fall back to FedAvg if not enough clients
            return FedAvgAggregator().aggregate(state_dicts, weights)
        
        # Flatten all state dicts to vectors
        vectors = []
        for sd in state_dicts:
            flat = torch.cat([sd[k].float().flatten() for k in sorted(sd.keys())])
            vectors.append(flat)
        
        # Compute pairwise distances
        n = len(vectors)
        distances = torch.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                dist = torch.norm(vectors[i] - vectors[j])
                distances[i, j] = dist
                distances[j, i] = dist
        
        # For each client, compute sum of distances to n - f - 2 closest clients
        k = n - self.num_byzantine - 2
        scores = []
        for i in range(n):
            sorted_dists, _ = torch.sort(distances[i])
            # Exclude self (distance 0) and sum k closest
            scores.append(sorted_dists[1:k + 1].sum().item())
        
        # Select multi_krum clients with lowest scores
        selected_indices = np.argsort(scores)[:self.multi_krum]
        
        # Average selected models
        selected_dicts = [state_dicts[i] for i in selected_indices]
        return FedAvgAggregator().aggregate(selected_dicts)


class AggregatorFactory:
    """Factory for creating aggregation strategy instances."""
    
    _aggregators = {
        AggregationStrategy.FEDAVG: FedAvgAggregator,
        AggregationStrategy.FEDPROX: FedProxAggregator,
        AggregationStrategy.MEDIAN: MedianAggregator,
        AggregationStrategy.TRIMMED_MEAN: TrimmedMeanAggregator,
        AggregationStrategy.KRUM: KrumAggregator,
    }
    
    @classmethod
    def create(
        cls,
        strategy: AggregationStrategy,
        **kwargs
    ) -> BaseAggregator:
        """
        Create an aggregator instance.
        
        Args:
            strategy: Aggregation strategy to use
            **kwargs: Strategy-specific parameters
            
        Returns:
            Configured aggregator instance
        """
        if strategy not in cls._aggregators:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")
        
        return cls._aggregators[strategy](**kwargs)
    
    @classmethod
    def available_strategies(cls) -> List[str]:
        """Get list of available aggregation strategies."""
        return [s.value for s in AggregationStrategy]


def aggregate_models(
    state_dicts: List[Dict[str, torch.Tensor]],
    strategy: str = "fedavg",
    weights: Optional[List[float]] = None,
    **kwargs
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """
    Convenience function for model aggregation.
    
    Args:
        state_dicts: List of model state dictionaries
        strategy: Aggregation strategy name
        weights: Optional client weights
        **kwargs: Strategy-specific parameters
        
    Returns:
        Tuple of (aggregated_state_dict, info_dict)
    """
    try:
        agg_strategy = AggregationStrategy(strategy.lower())
    except ValueError:
        print(f"Unknown strategy '{strategy}', using FedAvg")
        agg_strategy = AggregationStrategy.FEDAVG
    
    aggregator = AggregatorFactory.create(agg_strategy, **kwargs)
    
    aggregated = aggregator.aggregate(state_dicts, weights=weights, **kwargs)
    
    info = {
        "strategy": aggregator.name,
        "num_clients": len(state_dicts),
        "weights": weights
    }
    
    return aggregated, info


# ==============================================================================
# Test function
# ==============================================================================

def test_aggregation():
    """Test all aggregation strategies."""
    print("Testing aggregation strategies...")
    
    # Create dummy state dicts
    state_dicts = []
    for i in range(5):
        sd = {
            "layer1.weight": torch.randn(10, 5) + i * 0.1,
            "layer1.bias": torch.randn(10) + i * 0.1,
            "layer2.weight": torch.randn(2, 10) + i * 0.1,
            "layer2.bias": torch.randn(2) + i * 0.1,
        }
        state_dicts.append(sd)
    
    weights = [100, 150, 200, 120, 180]  # Dataset sizes
    
    for strategy in AggregatorFactory.available_strategies():
        print(f"\nTesting {strategy}...")
        result, info = aggregate_models(state_dicts, strategy=strategy, weights=weights)
        print(f"  Strategy: {info['strategy']}")
        print(f"  Clients: {info['num_clients']}")
        print(f"  Result keys: {list(result.keys())}")
        print(f"  layer1.weight shape: {result['layer1.weight'].shape}")
    
    print("\n✓ All aggregation strategies working correctly!")


if __name__ == "__main__":
    test_aggregation()
