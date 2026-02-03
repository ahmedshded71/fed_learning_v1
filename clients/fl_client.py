# ==============================================================================
# Federated Learning Client Implementation
# ==============================================================================
"""
Concrete FL client implementation with visualization support.
"""

import os
import sys
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clients.client_base import FLClientBase


class FLClient(FLClientBase):
    """
    Federated Learning client with visualization support.
    
    Extends the base client with:
    - Training progress visualization
    - Performance plotting
    """
    
    def __init__(self, client_id: str, data_path: str, server_url: str = None):
        super().__init__(client_id, data_path, server_url)
        self.accuracy_history = []
        self.loss_history = []
    
    def run_federated_learning(self, plot_results: bool = True) -> list:
        """
        Execute federated learning with optional visualization.
        
        Args:
            plot_results: Whether to display performance plots
        
        Returns:
            List of metrics for each round
        """
        metrics = super().run_federated_learning()
        
        # Store history
        for m in metrics:
            self.accuracy_history.append(m['accuracy'])
            self.loss_history.append(m['loss'])
        
        if plot_results and len(metrics) > 0:
            self.plot_performance()
        
        return metrics
    
    def plot_performance(self):
        """Plot training performance across rounds."""
        if not self.accuracy_history:
            self.logger.warning("No metrics to plot")
            return
        
        rounds = list(range(1, len(self.accuracy_history) + 1))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Accuracy plot
        ax1.plot(rounds, self.accuracy_history, 'b-o', linewidth=2, markersize=8)
        ax1.set_xlabel('Round', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title(f'{self.client_id} - Accuracy per Round', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1.05])
        
        # Loss plot
        ax2.plot(rounds, self.loss_history, 'r-s', linewidth=2, markersize=8)
        ax2.set_xlabel('Round', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title(f'{self.client_id} - Loss per Round', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        fig_path = os.path.join(self.upload_dir, f"{self.client_id}_performance.png")
        plt.savefig(fig_path, dpi=150)
        self.logger.info(f"Performance plot saved to: {fig_path}")
        
        plt.show()


def main():
    """Example usage of the FL client."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Federated Learning Client')
    parser.add_argument('--client-id', type=str, required=True, help='Unique client identifier')
    parser.add_argument('--data-path', type=str, required=True, help='Path to client dataset')
    parser.add_argument('--server-url', type=str, default=None, help='Server URL (optional)')
    parser.add_argument('--no-plot', action='store_true', help='Disable performance plots')
    
    args = parser.parse_args()
    
    client = FLClient(
        client_id=args.client_id,
        data_path=args.data_path,
        server_url=args.server_url
    )
    
    client.run_federated_learning(plot_results=not args.no_plot)


if __name__ == "__main__":
    main()
