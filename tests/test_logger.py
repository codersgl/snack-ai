"""Tests for training logger module."""

import os
import tempfile
import shutil
from datetime import datetime

import pytest

from snack_ai.logger import TrainingLogger, TrainingMetrics


class TestTrainingMetrics:
    """Tests for TrainingMetrics dataclass."""

    def test_metrics_creation(self):
        """Test creating TrainingMetrics instance."""
        metrics = TrainingMetrics(
            game_number=1,
            score=10,
            record=10,
            mean_score=5.0,
            epsilon=0.5,
            steps=100,
            total_steps=1000,
            food_distance_limit=5,
            timestamp="2024-01-01T00:00:00",
        )

        assert metrics.game_number == 1
        assert metrics.score == 10
        assert metrics.record == 10
        assert metrics.mean_score == 5.0
        assert metrics.epsilon == 0.5
        assert metrics.steps == 100
        assert metrics.total_steps == 1000
        assert metrics.food_distance_limit == 5
        assert metrics.timestamp == "2024-01-01T00:00:00"

    def test_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = TrainingMetrics(
            game_number=1,
            score=10,
            record=10,
            mean_score=5.0,
            epsilon=0.5,
            steps=100,
            total_steps=1000,
            food_distance_limit=5,
            timestamp="2024-01-01T00:00:00",
        )

        data = metrics.to_dict()
        assert isinstance(data, dict)
        assert data["game_number"] == 1
        assert data["score"] == 10


class TestTrainingLogger:
    """Tests for TrainingLogger class."""

    @pytest.fixture
    def temp_log_dir(self):
        """Create temporary directory for log files."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    def test_logger_init(self, temp_log_dir):
        """Test logger initialization."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=True,
            csv_enabled=True,
            console_interval=10,
        )

        assert logger.log_dir.exists()
        assert logger.csv_file.exists()  # CSV initialized with header
        assert logger.metrics == []

    def test_logger_without_csv(self, temp_log_dir):
        """Test logger without CSV export."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=True,
            csv_enabled=False,
        )

        assert logger.csv_enabled is False

    def test_log_metrics(self, temp_log_dir):
        """Test logging metrics."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=True,
            csv_enabled=True,
        )

        metrics = TrainingMetrics(
            game_number=1,
            score=10,
            record=10,
            mean_score=5.0,
            epsilon=0.5,
            steps=100,
            total_steps=100,
            food_distance_limit=5,
            timestamp=datetime.now().isoformat(),
        )

        logger.log(metrics)

        assert len(logger.metrics) == 1
        assert logger.metrics[0].game_number == 1

    def test_should_print_detailed(self, temp_log_dir):
        """Test detailed output decision."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            console_interval=10,
        )

        assert logger.should_print_detailed(10) is True
        assert logger.should_print_detailed(5) is False
        assert logger.should_print_detailed(0) is False

    def test_print_summary(self, temp_log_dir, capsys):
        """Test summary printing."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
        )

        metrics = TrainingMetrics(
            game_number=10,
            score=15,
            record=20,
            mean_score=10.5,
            epsilon=0.3,
            steps=200,
            total_steps=2000,
            food_distance_limit=10,
            timestamp="2024-01-01T00:00:00",
        )

        logger.print_summary(metrics)
        captured = capsys.readouterr()

        assert "Game #10 Summary" in captured.out
        assert "Score: 15" in captured.out
        assert "Record: 20" in captured.out
        assert "Mean Score: 10.50" in captured.out

    def test_json_file_updated(self, temp_log_dir):
        """Test that JSON file is updated after logging."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=True,
            csv_enabled=False,
        )

        metrics = TrainingMetrics(
            game_number=1,
            score=10,
            record=10,
            mean_score=5.0,
            epsilon=0.5,
            steps=100,
            total_steps=100,
            food_distance_limit=5,
            timestamp=datetime.now().isoformat(),
        )

        logger.log(metrics)

        # Check JSON file content
        import json
        with open(logger.json_file) as f:
            data = json.load(f)

        assert "start_time" in data
        assert data["total_games"] == 1
        assert len(data["metrics"]) == 1

    def test_csv_file_updated(self, temp_log_dir):
        """Test that CSV file is updated after logging."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=False,
            csv_enabled=True,
        )

        metrics = TrainingMetrics(
            game_number=1,
            score=10,
            record=10,
            mean_score=5.0,
            epsilon=0.5,
            steps=100,
            total_steps=100,
            food_distance_limit=5,
            timestamp=datetime.now().isoformat(),
        )

        logger.log(metrics)

        # Check CSV file content
        import csv
        with open(logger.csv_file) as f:
            reader = csv.reader(f)
            rows = list(reader)

        assert len(rows) == 2  # Header + 1 data row
        assert rows[0] == ["game_number", "score", "record", "mean_score",
                          "epsilon", "steps", "total_steps", "food_distance_limit", "timestamp"]

    def test_multiple_games_logging(self, temp_log_dir):
        """Test logging multiple games."""
        logger = TrainingLogger(
            log_dir=temp_log_dir,
            json_enabled=True,
            csv_enabled=True,
        )

        for i in range(5):
            metrics = TrainingMetrics(
                game_number=i + 1,
                score=10 + i,
                record=max(10 + i, 10),
                mean_score=10.0 + i,
                epsilon=0.5 - i * 0.1,
                steps=100 + i * 10,
                total_steps=(100 + i * 10) * (i + 1),
                food_distance_limit=5,
                timestamp=datetime.now().isoformat(),
            )
            logger.log(metrics)

        assert len(logger.metrics) == 5

        # Check JSON
        import json
        with open(logger.json_file) as f:
            data = json.load(f)
        assert data["total_games"] == 5
