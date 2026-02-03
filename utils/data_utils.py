# ==============================================================================
# Data Utilities for Federated Learning System
# ==============================================================================
"""
Data preprocessing and validation utilities for FL clients.
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_and_validate_data(
    file_path: str,
    target_column: int = -1,
    verbose: bool = True
) -> Tuple[pd.DataFrame, dict]:
    """
    Load and validate a CSV dataset.
    
    Args:
        file_path: Path to the CSV file
        target_column: Index of the target column (default: -1 for last column)
        verbose: Whether to print dataset info
    
    Returns:
        Tuple of (DataFrame, stats_dict)
    
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If data validation fails
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Validate data
    if df.empty:
        raise ValueError("Dataset is empty")
    
    if df.isnull().any().any():
        null_count = df.isnull().sum().sum()
        print(f"[Warning] Dataset contains {null_count} null values")
    
    # Get statistics
    stats = {
        "file_path": file_path,
        "shape": df.shape,
        "num_features": df.shape[1] - 1,
        "num_samples": df.shape[0],
        "target_column": df.columns[target_column],
        "num_classes": df.iloc[:, target_column].nunique(),
        "class_distribution": df.iloc[:, target_column].value_counts().to_dict()
    }
    
    if verbose:
        print("\n[Dataset Info]")
        print(f"  File: {file_path}")
        print(f"  Shape: {stats['shape']}")
        print(f"  Features: {stats['num_features']}")
        print(f"  Samples: {stats['num_samples']}")
        print(f"  Target: {stats['target_column']}")
        print(f"  Classes: {stats['num_classes']}")
        print(f"  Distribution: {stats['class_distribution']}\n")
    
    return df, stats


def prepare_data_for_training(
    df: pd.DataFrame,
    target_column: int = -1,
    batch_size: int = 16,
    shuffle: bool = True,
    normalize: bool = False
) -> Tuple[DataLoader, int, int]:
    """
    Prepare DataFrame for PyTorch training.
    
    Args:
        df: Input DataFrame
        target_column: Index of target column
        batch_size: Batch size for DataLoader
        shuffle: Whether to shuffle data
        normalize: Whether to normalize features
    
    Returns:
        Tuple of (DataLoader, input_dim, output_dim)
    """
    # Extract features and labels
    X = df.iloc[:, :target_column].values if target_column == -1 else \
        np.concatenate([df.iloc[:, :target_column].values, 
                       df.iloc[:, target_column+1:].values], axis=1)
    
    labels = df.iloc[:, target_column]
    
    # Encode labels if categorical
    if labels.dtype == object:
        encoder = LabelEncoder()
        y = encoder.fit_transform(labels)
    else:
        y = labels.values
    
    # Normalize features if requested
    if normalize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    # Convert to tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    
    # Create DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    # Determine dimensions
    input_dim = X.shape[1]
    num_classes = len(np.unique(y))
    output_dim = num_classes if num_classes > 1 else 2
    
    return data_loader, input_dim, output_dim


def split_data_for_clients(
    df: pd.DataFrame,
    num_clients: int,
    iid: bool = True,
    output_dir: str = None
) -> List[pd.DataFrame]:
    """
    Split dataset among multiple clients.
    
    Args:
        df: Input DataFrame
        num_clients: Number of clients to split data for
        iid: If True, split IID (random). If False, split non-IID (by class)
        output_dir: If provided, save client datasets to this directory
    
    Returns:
        List of DataFrames, one per client
    """
    client_dfs = []
    
    if iid:
        # IID split: random partitioning
        indices = np.random.permutation(len(df))
        split_indices = np.array_split(indices, num_clients)
        
        for i, idx in enumerate(split_indices):
            client_df = df.iloc[idx].reset_index(drop=True)
            client_dfs.append(client_df)
    else:
        # Non-IID split: partition by class
        target = df.iloc[:, -1]
        classes = target.unique()
        
        # Distribute classes among clients
        class_splits = np.array_split(classes, num_clients)
        
        for i, assigned_classes in enumerate(class_splits):
            client_df = df[target.isin(assigned_classes)].reset_index(drop=True)
            client_dfs.append(client_df)
    
    # Save if output directory provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for i, client_df in enumerate(client_dfs):
            path = os.path.join(output_dir, f"client_{i+1}.csv")
            client_df.to_csv(path, index=False)
            print(f"Saved client {i+1} data to: {path}")
    
    return client_dfs


def get_data_statistics(data_loader: DataLoader) -> dict:
    """
    Get statistics about a DataLoader for weighted aggregation.
    
    Args:
        data_loader: PyTorch DataLoader
    
    Returns:
        Dictionary with dataset statistics
    """
    total_samples = 0
    class_counts = {}
    
    for _, labels in data_loader:
        total_samples += len(labels)
        for label in labels.numpy():
            class_counts[label] = class_counts.get(label, 0) + 1
    
    return {
        "num_samples": total_samples,
        "num_batches": len(data_loader),
        "class_distribution": class_counts
    }


if __name__ == "__main__":
    # Test with sample data
    test_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "dataset", "client_datasets", "client_1.csv"
    )
    
    if os.path.exists(test_path):
        df, stats = load_and_validate_data(test_path)
        loader, in_dim, out_dim = prepare_data_for_training(df)
        print(f"Input dim: {in_dim}, Output dim: {out_dim}")
        print(f"Data loader batches: {len(loader)}")
    else:
        print(f"Test file not found: {test_path}")
