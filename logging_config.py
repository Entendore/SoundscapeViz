"""
Centralized logging configuration for Acoustic Manifold Explorer.
Provides terminal output with color coding and optional file logging.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path


class ColorFormatter(logging.Formatter):
    """Custom formatter with ANSI color codes for terminal output."""
    
    COLORS = {
        logging.DEBUG: "\033[90m",      # Gray
        logging.INFO: "\033[94m",       # Blue
        logging.WARNING: "\033[93m",    # Yellow
        logging.ERROR: "\033[91m",      # Red
        logging.CRITICAL: "\033[95m",   # Magenta
    }
    RESET = "\033[0m"
    
    def format(self, record):
        color = self.COLORS.get(record.levelno, self.RESET)
        record.levelname = f"{color}{record.levelname:<8}{self.RESET}"
        return super().format(record)


class FileFormatter(logging.Formatter):
    """Plain formatter for file output (no ANSI codes)."""
    pass


def setup_logging(log_to_file: bool = False, log_dir: str = None) -> logging.Logger:
    """Set up application logging."""
    logger = logging.getLogger("AcousticManifold")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    # Terminal handler (colored)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_formatter = ColorFormatter(
        fmt="%(asctime)s │ %(levelname)s │ %(name)s │ %(message)s",
        datefmt="%H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_to_file:
        log_path = Path(log_dir or "./logs")
        log_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_path / f"manifold_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(FileFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(file_handler)
        logger.info(f"Log file: {log_file}")
    
    return logger


def get_logger(name: str = None) -> logging.Logger:
    """Get a logger instance for a specific module."""
    if name is None:
        return logging.getLogger("AcousticManifold")
    return logging.getLogger(f"AcousticManifold.{name}")