import random
from collections import namedtuple
from enum import Enum
from typing import TYPE_CHECKING, Optional

import numpy as np
import pygame

if TYPE_CHECKING:
    from snack_ai.config import GameConfig

pygame.init()
font = pygame.font.SysFont("arial", 25)


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x, y")

# Default rgb colors (used when no config provided)
WHITE = (255, 255, 255)
RED = (200, 0, 0)  # Food
BLUE1 = (0, 0, 255)  # Snack head
BLUE2 = (0, 100, 255)  # Snack body
BLACK = (0, 0, 0)  # Background

# Default values (used when no config provided)
BLOCK_SIZE = 20  # Size of grid
SPEED = 40


class SnakeGameAI:
    def __init__(
        self,
        w: int = 640,
        h: int = 480,
        config: Optional["GameConfig"] = None,
    ):
        """Initialize the Snake game.

        Args:
            w: Window width (used if config is None).
            h: Window height (used if config is None).
            config: GameConfig object for configuration.
        """
        self._config = config
        if config is not None:
            self.w = config.width
            self.h = config.height
            self.block_size = config.block_size
            self.speed = config.speed
            self.white = config.white
            self.red = config.red
            self.blue1 = config.blue1
            self.blue2 = config.blue2
            self.black = config.black
            self.food_reward = config.food_reward
            self.collision_reward = config.collision_reward
            self.timeout_reward = config.timeout_reward
            self.early_game_reward = config.early_game_reward
            self.later_game_reward = config.later_game_reward
            self.score_threshold = config.score_threshold
            self.timeout_multiplier = config.timeout_multiplier
        else:
            # Backward compatibility
            self.w = w
            self.h = h
            self.block_size = BLOCK_SIZE
            self.speed = SPEED
            self.white = WHITE
            self.red = RED
            self.blue1 = BLUE1
            self.blue2 = BLUE2
            self.black = BLACK
            self.food_reward = 10.0
            self.collision_reward = -10.0
            self.timeout_reward = -1.0
            self.early_game_reward = -1.0
            self.later_game_reward = 1.0
            self.score_threshold = 20
            self.timeout_multiplier = 100

        # init display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption("Snake")
        self.clock = pygame.time.Clock()
        self.food_distance_limit = 3  # Initial distance limit for curriculum learning
        self.reset()

    def reset(self):
        # init game state
        self.direction = Direction.RIGHT

        self.head = Point(self.w / 2, self.h / 2)
        self.snake = [
            self.head,
            Point(self.head.x - self.block_size, self.head.y),
            Point(self.head.x - (2 * self.block_size), self.head.y),
        ]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        """Place food within distance limit from snake head (curriculum learning)."""
        max_attempts = 100
        for _ in range(max_attempts):
            x = random.randint(0, (self.w - self.block_size) // self.block_size) * self.block_size
            y = random.randint(0, (self.h - self.block_size) // self.block_size) * self.block_size
            self.food = Point(x, y)

            # Avoid place the food on self.
            if self.food in self.snake:
                continue

            # Check distance limit (if set, > 0)
            if self.food_distance_limit > 0:
                dist = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)
                if dist <= self.food_distance_limit * self.block_size:
                    return  # Valid placement within distance limit
            else:
                return  # No limit, accept placement

        # Fallback: just place it anywhere not on snake
        x = random.randint(0, (self.w - self.block_size) // self.block_size) * self.block_size
        y = random.randint(0, (self.h - self.block_size) // self.block_size) * self.block_size
        self.food = Point(x, y)
        if self.food in self.snake:
            self.food = Point(self.block_size, self.block_size)  # Emergency fallback

    def increase_food_distance(self):
        """Increase food distance limit for curriculum learning."""
        if self.food_distance_limit > 0:
            self.food_distance_limit += 1
            # After reaching grid size, remove limit (full random)
            max_grid_dist = (self.w // self.block_size) + (self.h // self.block_size)
            if self.food_distance_limit >= max_grid_dist:
                self.food_distance_limit = 0  # No limit

    def play_step(self, action):
        self.frame_iteration += 1
        # 1. collect user input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # Calculate distance to food before move
        prev_dist = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)

        # 2. move
        self._move(action)  # update the head
        self.snake.insert(0, self.head)

        # Calculate distance reward based on proximity to food
        new_dist = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)
        distance_reward = 0.0
        if new_dist < prev_dist:
            distance_reward = 0.1  # Got closer
        elif new_dist > prev_dist:
            distance_reward = -0.1  # Got farther

        # 3. check if game over
        if self.score < self.score_threshold:
            reward = self.early_game_reward
        else:
            reward = self.later_game_reward

        # Add distance reward (will be overridden if game over or food eaten)
        reward += distance_reward

        # Progressive penalty for wandering/looping
        timeout_threshold = self.timeout_multiplier * len(self.snake)
        if self.frame_iteration > timeout_threshold * 0.5:
            # Gradual penalty: the longer it goes, the bigger the penalty
            progress_penalty = (self.frame_iteration - timeout_threshold * 0.5) / timeout_threshold
            reward -= progress_penalty * 2.0  # Max extra penalty of 2.0

        game_over = False
        # frame_iteration > timeout_multiplier * len(self.snake): avoid the snake circle around
        if self.is_collision() or self.frame_iteration > timeout_threshold:
            game_over = True
            reward = self.collision_reward
            return reward, game_over, self.score

        # 4. place new food or just move
        if self.head == self.food:
            self.score += 1
            reward = self.food_reward
            self._place_food()
        else:
            self.snake.pop()

        # 5. update ui and clock
        self._update_ui()
        self.clock.tick(self.speed)
        # 6. return game over and score
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # hits boundary
        if (
            pt.x > self.w - self.block_size
            or pt.x < 0
            or pt.y > self.h - self.block_size
            or pt.y < 0
        ):
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True

        return False

    def _update_ui(self):
        self.display.fill(self.black)

        for pt in self.snake:
            pygame.draw.rect(
                self.display, self.blue1, pygame.Rect(pt.x, pt.y, self.block_size, self.block_size)
            )
            pygame.draw.rect(
                self.display, self.blue2, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12)
            )

        assert self.food is not None, "Food is None"
        pygame.draw.rect(
            self.display,
            self.red,
            pygame.Rect(self.food.x, self.food.y, self.block_size, self.block_size),
        )

        text = font.render("Score: " + str(self.score), True, self.white)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def _move(self, action):
        # [straight, right, left]

        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]  # no change
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]  # right turn r -> d -> l -> u
        else:  # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]  # left turn r -> u -> l -> d

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += self.block_size
        elif self.direction == Direction.LEFT:
            x -= self.block_size
        elif self.direction == Direction.DOWN:
            y += self.block_size
        elif self.direction == Direction.UP:
            y -= self.block_size

        self.head = Point(x, y)
