#!/usr/bin/env python3
"""
Acoustic Manifold Explorer v2.0
Entry point for the application.
"""

import sys
from PySide6.QtWidgets import QApplication
from logging_config import setup_logging, get_logger
from ui import MainWindow

def main():
    # Setup logging
    logger = setup_logging(log_to_file=False)
    logger.info("Starting Acoustic Manifold Explorer")
    
    # Create application
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Launch main window
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()