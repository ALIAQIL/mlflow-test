import logging
import os
import sys

sys.path.insert(0, os.path.abspath("."))

from src.logger import setup_logger


class TestLogger:
    def test_logger_creates_file_handler(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        logger = setup_logger(name="test1", log_dir=log_dir, log_file="test.log")
        assert any(isinstance(h, logging.FileHandler) for h in logger.handlers)

    def test_logger_creates_stream_handler(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        logger = setup_logger(name="test2", log_dir=log_dir, log_file="test.log")
        assert any(isinstance(h, logging.StreamHandler) for h in logger.handlers)

    def test_logger_writes_to_file(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        logger = setup_logger(name="test3", log_dir=log_dir, log_file="test.log")
        logger.info("Test message")
        log_file = os.path.join(log_dir, "test.log")
        assert os.path.exists(log_file)
        with open(log_file) as f:
            content = f.read()
        assert "Test message" in content

    def test_logger_idempotent(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        logger = setup_logger(name="test4", log_dir=log_dir, log_file="test.log")
        n_handlers = len(logger.handlers)
        logger = setup_logger(name="test4", log_dir=log_dir, log_file="test.log")
        assert len(logger.handlers) == n_handlers
