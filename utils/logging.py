'''
Logging utilities for Order Learning experiments.

Provides simple logging to console and file.
'''

import os
import sys
import logging
from datetime import datetime
from typing import Optional


def setup_logging(
    name: str = 'order_learning',
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    log_to_file: bool = True
) -> logging.Logger:
    '''
    Set up logging configuration.

    Args:
        name: Logger name.
        log_dir: Directory for log files.
        level: Logging level.
        log_to_file: Whether to log to file.

    Returns:
        Configured logger.
    '''
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers = []

    # Formatter
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_to_file and log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.info(f"Logging to {log_file}")

    return logger


def get_logger(
    name: str = 'order_learning',
    log_dir: Optional[str] = None
) -> logging.Logger:
    '''
    Get or create a logger.

    Args:
        name: Logger name.
        log_dir: Directory for log files.

    Returns:
        Logger instance.
    '''
    logger = logging.getLogger(name)

    # If logger already has handlers, return it
    if logger.handlers:
        return logger

    # Otherwise set up logging
    return setup_logging(name, log_dir)


class MetricLogger:
    '''
    Simple metric logger for tracking training metrics.
    '''

    def __init__(self, name: str = 'metrics'):
        self.name = name
        self.metrics = {}
        self.step = 0

    def log(self, metrics: dict, step: Optional[int] = None):
        '''
        Log metrics at a given step.

        Args:
            metrics: Dictionary of metric name -> value.
            step: Step number (auto-incremented if not provided).
        '''
        if step is None:
            step = self.step
            self.step += 1

        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append((step, value))

    def get_metric(self, name: str):
        '''Get all values for a metric.'''
        return self.metrics.get(name, [])

    def get_latest(self, name: str):
        '''Get latest value for a metric.'''
        values = self.metrics.get(name, [])
        return values[-1][1] if values else None

    def summary(self) -> dict:
        '''Get summary of all metrics (latest values).'''
        return {k: self.get_latest(k) for k in self.metrics}

    def reset(self):
        '''Reset all metrics.'''
        self.metrics = {}
        self.step = 0


if __name__ == '__main__':
    # Test logging
    logger = get_logger('test', log_dir='outputs')

    logger.info("This is an info message")
    logger.warning("This is a warning")
    logger.error("This is an error")

    # Test metric logger
    metric_logger = MetricLogger()

    for i in range(10):
        metric_logger.log({'loss': 1.0 / (i + 1), 'acc': i * 0.1})

    print(f"Summary: {metric_logger.summary()}")
    print(f"Loss history: {metric_logger.get_metric('loss')}")
