"""Configuration system for Snake AI.

Provides dataclasses for configuring game, model, and agent parameters.
Supports loading from YAML files with fallback to defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class GameConfig:
    """Configuration for the Snake game environment."""

    width: int = 640
    height: int = 480
    block_size: int = 20
    speed: int = 40

    # Colors (RGB tuples)
    white: tuple[int, int, int] = (255, 255, 255)
    red: tuple[int, int, int] = (200, 0, 0)  # Food
    blue1: tuple[int, int, int] = (0, 0, 255)  # Snake head
    blue2: tuple[int, int, int] = (0, 100, 255)  # Snake body
    black: tuple[int, int, int] = (0, 0, 0)  # Background

    # Rewards
    food_reward: float = 10.0
    collision_reward: float = -10.0
    timeout_reward: float = -1.0
    early_game_reward: float = -1.0
    later_game_reward: float = 1.0

    # Game logic
    score_threshold: int = 20  # Threshold for early/later game reward
    timeout_multiplier: int = 100  # Frames before timeout = timeout_multiplier * snake_length

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "block_size": self.block_size,
            "speed": self.speed,
            "white": self.white,
            "red": self.red,
            "blue1": self.blue1,
            "blue2": self.blue2,
            "black": self.black,
            "food_reward": self.food_reward,
            "collision_reward": self.collision_reward,
            "timeout_reward": self.timeout_reward,
            "early_game_reward": self.early_game_reward,
            "later_game_reward": self.later_game_reward,
            "score_threshold": self.score_threshold,
            "timeout_multiplier": self.timeout_multiplier,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GameConfig:
        return cls(
            width=data.get("width", 640),
            height=data.get("height", 480),
            block_size=data.get("block_size", 20),
            speed=data.get("speed", 40),
            white=tuple(data.get("white", (255, 255, 255))),
            red=tuple(data.get("red", (200, 0, 0))),
            blue1=tuple(data.get("blue1", (0, 0, 255))),
            blue2=tuple(data.get("blue2", (0, 100, 255))),
            black=tuple(data.get("black", (0, 0, 0))),
            food_reward=data.get("food_reward", 10.0),
            collision_reward=data.get("collision_reward", -10.0),
            timeout_reward=data.get("timeout_reward", -1.0),
            early_game_reward=data.get("early_game_reward", -1.0),
            later_game_reward=data.get("later_game_reward", 1.0),
            score_threshold=data.get("score_threshold", 20),
            timeout_multiplier=data.get("timeout_multiplier", 100),
        )


@dataclass
class ModelConfig:
    """Configuration for the Q-learning neural network."""

    model_type: str = "mlp"  # "mlp" or "cnn"
    input_dim: int = 11
    hidden_dim: int = 256
    output_dim: int = 3
    grid_size: int = 24  # For CNN only

    # Training
    learning_rate: float = 0.0001
    gamma: float = 0.9  # Discount factor

    # Optimization
    activation: str = "relu"
    optimizer: str = "adamw"
    loss_fn: str = "mse"

    # Save/Load
    save_path: str = "./model"
    save_filename: str = "model.pth"

    def to_dict(self) -> dict:
        return {
            "model_type": self.model_type,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "grid_size": self.grid_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "activation": self.activation,
            "optimizer": self.optimizer,
            "loss_fn": self.loss_fn,
            "save_path": self.save_path,
            "save_filename": self.save_filename,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        return cls(
            model_type=data.get("model_type", "mlp"),
            input_dim=data.get("input_dim", 11),
            hidden_dim=data.get("hidden_dim", 256),
            output_dim=data.get("output_dim", 3),
            grid_size=data.get("grid_size", 24),
            learning_rate=data.get("learning_rate", 0.0001),
            gamma=data.get("gamma", 0.9),
            activation=data.get("activation", "relu"),
            optimizer=data.get("optimizer", "adamw"),
            loss_fn=data.get("loss_fn", "mse"),
            save_path=data.get("save_path", "./model"),
            save_filename=data.get("save_filename", "model.pth"),
        )


@dataclass
class AgentConfig:
    """Configuration for the RL agent."""

    max_memory: int = 100_000
    batch_size: int = 1000
    learning_rate: float = 0.0001
    gamma: float = 0.9

    # Epsilon-greedy exploration
    epsilon_start: int = 80
    epsilon_min: int = 0
    epsilon_threshold: int = 200

    def to_dict(self) -> dict:
        return {
            "max_memory": self.max_memory,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_threshold": self.epsilon_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AgentConfig:
        return cls(
            max_memory=data.get("max_memory", 100_000),
            batch_size=data.get("batch_size", 1000),
            learning_rate=data.get("learning_rate", 0.0001),
            gamma=data.get("gamma", 0.9),
            epsilon_start=data.get("epsilon_start", 80),
            epsilon_min=data.get("epsilon_min", 0),
            epsilon_threshold=data.get("epsilon_threshold", 200),
        )


@dataclass
class PlotConfig:
    """Configuration for plotting utilities."""

    title: str = "Training..."
    xlabel: str = "Number of Games"
    ylabel: str = "Score"
    pause_time: float = 0.1
    update_display: bool = True

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "xlabel": self.xlabel,
            "ylabel": self.ylabel,
            "pause_time": self.pause_time,
            "update_display": self.update_display,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PlotConfig:
        return cls(
            title=data.get("title", "Training..."),
            xlabel=data.get("xlabel", "Number of Games"),
            ylabel=data.get("ylabel", "Score"),
            pause_time=data.get("pause_time", 0.1),
            update_display=data.get("update_display", True),
        )


@dataclass
class LoggingConfig:
    """Configuration for training logger."""

    enabled: bool = True
    log_dir: str = "./logs"
    log_level: str = "info"
    console_interval: int = 10
    json_enabled: bool = True
    csv_enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "log_dir": self.log_dir,
            "log_level": self.log_level,
            "console_interval": self.console_interval,
            "json_enabled": self.json_enabled,
            "csv_enabled": self.csv_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LoggingConfig:
        return cls(
            enabled=data.get("enabled", True),
            log_dir=data.get("log_dir", "./logs"),
            log_level=data.get("log_level", "info"),
            console_interval=data.get("console_interval", 10),
            json_enabled=data.get("json_enabled", True),
            csv_enabled=data.get("csv_enabled", True),
        )


@dataclass
class Config:
    """Main configuration container for Snake AI."""

    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> dict:
        return {
            "game": self.game.to_dict(),
            "model": self.model.to_dict(),
            "agent": self.agent.to_dict(),
            "plot": self.plot.to_dict(),
            "logging": self.logging.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        return cls(
            game=GameConfig.from_dict(data.get("game", {})),
            model=ModelConfig.from_dict(data.get("model", {})),
            agent=AgentConfig.from_dict(data.get("agent", {})),
            plot=PlotConfig.from_dict(data.get("plot", {})),
            logging=LoggingConfig.from_dict(data.get("logging", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Config instance with loaded values (fallback to defaults for missing keys).
        """
        path = Path(path)
        if not path.exists():
            # Return default config if file doesn't exist
            return cls()

        with open(path) as f:
            data = yaml.safe_load(f)

        if data is None:
            return cls()

        # Override with environment variables if set
        cls._apply_env_overrides(data)

        return cls.from_dict(data)

    @staticmethod
    def _apply_env_overrides(data: dict) -> None:
        """Apply environment variable overrides to config values."""
        env_mappings = {
            "SNACK_GAME_WIDTH": ("game", "width", int),
            "SNACK_GAME_HEIGHT": ("game", "height", int),
            "SNACK_GAME_SPEED": ("game", "speed", int),
            "SNACK_GAME_BLOCK_SIZE": ("game", "block_size", int),
            "SNACK_MODEL_HIDDEN_DIM": ("model", "hidden_dim", int),
            "SNACK_AGENT_MAX_MEMORY": ("agent", "max_memory", int),
            "SNACK_AGENT_BATCH_SIZE": ("agent", "batch_size", int),
            "SNACK_AGENT_LR": ("agent", "learning_rate", float),
            "SNACK_AGENT_GAMMA": ("agent", "gamma", float),
        }

        for env_key, (section, key, type_fn) in env_mappings.items():
            value = os.environ.get(env_key)
            if value is not None:
                try:
                    if section not in data:
                        data[section] = {}
                    data[section][key] = type_fn(value)
                except ValueError:
                    pass  # Ignore invalid env values
