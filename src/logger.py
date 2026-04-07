"""
Configuration du logging pour le projet.

Configure un FileHandler (logs/train.log) et un StreamHandler.
"""

import logging
import os


def setup_logger(
    name: str = "mlops",
    log_dir: str = "logs",
    log_file: str = "train.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure et retourne un logger avec handlers fichier et console.

    Args:
        name: Nom du logger.
        log_dir: Repertoire du fichier de log.
        log_file: Nom du fichier de log.
        level: Niveau de logging.

    Returns:
        Logger configure avec FileHandler et StreamHandler.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(os.path.join(log_dir, log_file))
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger
