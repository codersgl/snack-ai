"""Abstract base classes for Snake AI components.

Provides interfaces for Game, Model, Trainer, and Agent to support
different implementations and improve testability.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Game(ABC):
    """Abstract base class for Snake game implementations."""

    @abstractmethod
    def reset(self) -> None:
        """Reset the game to initial state."""
        ...

    @abstractmethod
    def play_step(self, action: list[int]) -> tuple[float, bool, int]:
        """Execute one step of the game.

        Args:
            action: List of 3 integers [straight, right, left] with one being 1.

        Returns:
            Tuple of (reward, game_over, score).
        """
        ...

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Get the current game state.

        Returns:
            Numpy array representing the game state.
        """
        ...

    @property
    @abstractmethod
    def score(self) -> int:
        """Get the current game score."""
        ...

    @property
    @abstractmethod
    def snake(self) -> list:
        """Get the snake body segments."""
        ...

    @property
    @abstractmethod
    def food(self) -> Any:
        """Get the current food position."""
        ...

    @property
    @abstractmethod
    def direction(self) -> Any:
        """Get the current snake direction."""
        ...

    @abstractmethod
    def is_collision(self, pt: Any = None) -> bool:
        """Check if a point collides with boundaries or snake body.

        Args:
            pt: Point to check (defaults to snake head).

        Returns:
            True if collision detected.
        """
        ...


class Model(ABC):
    """Abstract base class for Q-learning neural network models."""

    @abstractmethod
    def forward(self, x: Any) -> Any:
        """Forward pass through the network.

        Args:
            x: Input tensor.

        Returns:
            Output tensor with Q-values for each action.
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model to disk.

        Args:
            path: Path to save the model.
        """
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model from disk.

        Args:
            path: Path to load the model from.
        """
        ...


class Trainer(ABC):
    """Abstract base class for Q-learning trainers."""

    @abstractmethod
    def train_step(
        self,
        state: Any,
        action: Any,
        reward: Any,
        next_state: Any,
        done: Any,
    ) -> None:
        """Perform one training step.

        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        ...


class Agent(ABC):
    """Abstract base class for RL agents."""

    @abstractmethod
    def get_action(self, state: np.ndarray) -> list[int]:
        """Get action based on current state.

        Args:
            state: Current game state.

        Returns:
            List of 3 integers representing [straight, right, left].
        """
        ...

    @abstractmethod
    def train_short_memory(
        self,
        state: np.ndarray,
        action: list[int],
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Train on a single step (short memory).

        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        ...

    @abstractmethod
    def train_long_memory(self) -> None:
        """Train on batch of experiences from memory (long memory)."""
        ...

    @property
    @abstractmethod
    def n_games(self) -> int:
        """Get number of games played."""
        ...

    @property
    @abstractmethod
    def epsilon(self) -> float:
        """Get current epsilon value for exploration."""
        ...
