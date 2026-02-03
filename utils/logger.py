# ==============================================================================
# Logging Configuration for Federated Learning System
# ==============================================================================
"""
Structured logging module for the FL system.
Provides file and console logging with rotation.
"""

import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import LOGS_DIR, logging_config
except ImportError:
    LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
    logging_config = None

# Ensure logs directory exists
os.makedirs(LOGS_DIR, exist_ok=True)


class FLLogger:
    """Custom logger for Federated Learning components."""
    
    def __init__(self, name: str, log_file: str = None):
        """
        Initialize the FL logger.
        
        Args:
            name: Logger name (e.g., 'server', 'client_1')
            log_file: Optional custom log file path
        """
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if self.logger.handlers:
            return
        
        # Log format
        formatter = logging.Formatter(
            '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler with rotation
        if log_file is None:
            log_file = os.path.join(LOGS_DIR, f"{name}.log")
        
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def info(self, message: str):
        """Log info level message."""
        self.logger.info(message)
    
    def debug(self, message: str):
        """Log debug level message."""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Log warning level message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error level message."""
        self.logger.error(message)
    
    def critical(self, message: str):
        """Log critical level message."""
        self.logger.critical(message)
    
    def log_metrics(self, client_id: str, round_num: int, accuracy: float, loss: float):
        """Log training metrics in a structured format."""
        self.info(
            f"METRICS | Client: {client_id} | Round: {round_num} | "
            f"Accuracy: {accuracy:.4f} | Loss: {loss:.4f}"
        )
    
    def log_round_start(self, round_num: int, total_rounds: int):
        """Log the start of a training round."""
        self.info(f"{'='*50}")
        self.info(f"Starting Round {round_num}/{total_rounds}")
        self.info(f"{'='*50}")
    
    def log_round_complete(self, round_num: int):
        """Log the completion of a training round."""
        self.info(f"Round {round_num} completed successfully")


def get_logger(name: str, log_file: str = None) -> FLLogger:
    """
    Get a logger instance for the specified component.
    
    Args:
        name: Component name (e.g., 'server', 'client_1')
        log_file: Optional custom log file path
    
    Returns:
        FLLogger instance
    """
    return FLLogger(name, log_file)


# Pre-configured loggers
def get_server_logger() -> FLLogger:
    """Get the server logger."""
    return get_logger("server", os.path.join(LOGS_DIR, "server.log"))


def get_client_logger(client_id: str) -> FLLogger:
    """Get a client logger for the specified client ID."""
    return get_logger(client_id, os.path.join(LOGS_DIR, f"{client_id}.log"))


def get_metrics_logger() -> FLLogger:
    """Get the metrics logger."""
    return get_logger("metrics", os.path.join(LOGS_DIR, "metrics.log"))


if __name__ == "__main__":
    # Test logging
    logger = get_logger("test")
    logger.info("Test info message")
    logger.debug("Test debug message")
    logger.warning("Test warning message")
    logger.error("Test error message")
    logger.log_metrics("client_1", 1, 0.95, 0.12)
    print(f"\nLogs saved to: {LOGS_DIR}")
