"""
Logging utilities for skdim-gpu.

Provides centralized logging configuration following the user's preference
for utils.logging instead of print statements.
"""

import logging
import sys
from typing import Optional


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance with consistent formatting.
    
    Parameters
    ----------
    name : str, optional
        Logger name. If None, uses the caller's module name.
        
    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    if name is None:
        # Get caller's module name
        frame = sys._getframe(1)
        name = frame.f_globals.get('__name__', 'skdim_gpu')
    
    logger = logging.getLogger(name)
    
    # Configure handler if not already configured
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger


def set_log_level(level: str) -> None:
    """
    Set the logging level for all skdim-gpu loggers.
    
    Parameters
    ----------
    level : str
        Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL').
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger('skdim_gpu').setLevel(numeric_level)


# Module-level logger
logger = get_logger(__name__)
