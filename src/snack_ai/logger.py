"""Training logger for recording and exporting training metrics."""

import json
import csv
import os
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


@dataclass
class TrainingMetrics:
    """Metrics for a single training game."""
    game_number: int
    score: int
    record: int
    mean_score: float
    epsilon: float
    steps: int
    total_steps: int
    food_distance_limit: int
    timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)


class TrainingLogger:
    """Logger for recording training metrics to files."""

    def __init__(
        self,
        log_dir: str = "./logs",
        json_enabled: bool = True,
        csv_enabled: bool = True,
        console_interval: int = 10,
    ):
        """Initialize training logger.

        Args:
            log_dir: Directory to save log files.
            json_enabled: Enable JSON export.
            csv_enabled: Enable CSV export.
            console_interval: Interval for detailed console output.
        """
        self.log_dir = Path(log_dir)
        self.json_enabled = json_enabled
        self.csv_enabled = csv_enabled
        self.console_interval = console_interval

        self.metrics: list[TrainingMetrics] = []
        self.start_time = datetime.now()

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize file paths
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"training_{timestamp}.log"
        self.json_file = self.log_dir / "training_history.json"
        self.csv_file = self.log_dir / "training_metrics.csv"

        # Initialize files
        self._init_log_file()
        if self.csv_enabled:
            self._init_csv_file()

    def _init_log_file(self):
        """Initialize text log file with header."""
        with open(self.log_file, "w") as f:
            f.write(f"Snake AI Training Log\n")
            f.write(f"Started: {self.start_time.isoformat()}\n")
            f.write("=" * 50 + "\n\n")

    def _init_csv_file(self):
        """Initialize CSV file with header."""
        headers = [
            "game_number", "score", "record", "mean_score",
            "epsilon", "steps", "total_steps", "food_distance_limit", "timestamp"
        ]
        with open(self.csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log(self, metrics: TrainingMetrics) -> None:
        """Log metrics for a single game.

        Args:
            metrics: TrainingMetrics instance for this game.
        """
        self.metrics.append(metrics)

        # Write to text log
        self._write_to_log(metrics)

        # Write to JSON
        if self.json_enabled:
            self._write_json()

        # Write to CSV
        if self.csv_enabled:
            self._write_csv()

    def _write_to_log(self, metrics: TrainingMetrics) -> None:
        """Write metrics to text log file."""
        with open(self.log_file, "a") as f:
            f.write(
                f"Game {metrics.game_number}: score={metrics.score}, "
                f"record={metrics.record}, mean={metrics.mean_score:.2f}, "
                f"epsilon={metrics.epsilon:.2f}, steps={metrics.steps}, "
                f"food_dist_limit={metrics.food_distance_limit}\n"
            )

    def _write_json(self) -> None:
        """Write all metrics to JSON file."""
        data = {
            "start_time": self.start_time.isoformat(),
            "total_games": len(self.metrics),
            "metrics": [m.to_dict() for m in self.metrics]
        }
        with open(self.json_file, "w") as f:
            json.dump(data, f, indent=2)

    def _write_csv(self) -> None:
        """Append metrics to CSV file."""
        if not self.metrics:
            return
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            for m in self.metrics[-1:]:  # Only write latest
                writer.writerow([
                    m.game_number, m.score, m.record, m.mean_score,
                    m.epsilon, m.steps, m.total_steps, m.food_distance_limit,
                    m.timestamp
                ])

    def should_print_detailed(self, game_number: int) -> bool:
        """Check if detailed output should be printed for this game.

        Args:
            game_number: Current game number.

        Returns:
            True if detailed output should be printed.
        """
        return game_number % self.console_interval == 0 and game_number > 0

    def print_summary(self, metrics: TrainingMetrics) -> None:
        """Print detailed summary to console.

        Args:
            metrics: TrainingMetrics for current game.
        """
        print(f"\n{'='*50}")
        print(f"Game #{metrics.game_number} Summary")
        print(f"{'='*50}")
        print(f"  Score: {metrics.score}")
        print(f"  Record: {metrics.record}")
        print(f"  Mean Score: {metrics.mean_score:.2f}")
        print(f"  Epsilon: {metrics.epsilon:.4f}")
        print(f"  Steps: {metrics.steps}")
        print(f"  Total Steps: {metrics.total_steps}")
        print(f"  Food Distance Limit: {metrics.food_distance_limit}")
        print(f"  Timestamp: {metrics.timestamp}")
        print(f"{'='*50}\n")
