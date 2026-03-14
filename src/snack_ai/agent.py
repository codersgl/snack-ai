import random
from collections import deque
from typing import TYPE_CHECKING, Optional, Type

import numpy as np
import torch

from snack_ai.game import BLOCK_SIZE, Direction, Point
from snack_ai.model import Linear_QNet, CNN_QNet, QTrainer

if TYPE_CHECKING:
    from snack_ai.config import AgentConfig, ModelConfig
    from snack_ai.model import Linear_QNet as ModelType
    from snack_ai.model import QTrainer as TrainerType


class Agent:
    def __init__(
        self,
        config: Optional["AgentConfig"] = None,
        model_config: Optional["ModelConfig"] = None,
        model: Optional["ModelType"] = None,
        trainer: Optional["TrainerType"] = None,
        model_class: Type["ModelType"] = Linear_QNet,
    ) -> None:
        """Initialize the RL agent.

        Args:
            config: AgentConfig for agent hyperparameters.
            model_config: ModelConfig for neural network configuration.
            model: Pre-created model instance (injected dependency).
            trainer: Pre-created trainer instance (injected dependency).
            model_class: Model class to instantiate if model is not provided.
        """
        # Use config values or fall back to defaults
        if config is not None:
            self.max_memory = config.max_memory
            self.batch_size = config.batch_size
            self.gamma = config.gamma
            self.epsilon_start = config.epsilon_start
            self.epsilon_min = config.epsilon_min
            self.epsilon_threshold = config.epsilon_threshold
            lr = config.learning_rate
        else:
            # Backward compatibility defaults
            self.max_memory = 100_000
            self.batch_size = 1000
            self.gamma = 0.9
            self.epsilon_start = 80
            self.epsilon_min = 0
            self.epsilon_threshold = 200
            lr = 0.0001

        self.n_games = 0
        self.epsilon = 0
        self.memory = deque(maxlen=self.max_memory)
        self.steps_since_food = 0

        # Determine model type and input shape
        self.use_cnn = False
        if model_config is not None and hasattr(model_config, 'model_type'):
            self.use_cnn = model_config.model_type.lower() == "cnn"

        # Adjust epsilon for CNN (needs more exploration)
        if self.use_cnn:
            self.epsilon_start = max(self.epsilon_start, 500)

        # Dependency injection - use provided or create new
        if model is not None:
            self.model = model
        else:
            if model_config is not None:
                # Select model class based on model_type
                if self.use_cnn:
                    self.model = CNN_QNet(config=model_config)
                else:
                    self.model = Linear_QNet(config=model_config)
            else:
                self.model = model_class()

        if trainer is not None:
            self.trainer = trainer
        else:
            if model_config is not None:
                self.trainer = QTrainer(
                    self.model,
                    lr=model_config.learning_rate if hasattr(model_config, 'learning_rate') else lr,
                    gamma=self.gamma,
                    optimizer=model_config.optimizer if hasattr(model_config, 'optimizer') else 'adamw',
                    loss_fn=model_config.loss_fn if hasattr(model_config, 'loss_fn') else 'mse',
                )
            else:
                self.trainer = QTrainer(self.model, lr=lr, gamma=self.gamma)

    def increment_steps(self):
        """Increment steps since last food. Call this each game step."""
        self.steps_since_food += 1

    def reset_steps_since_food(self):
        """Reset steps counter when food is eaten."""
        self.steps_since_food = 0

    def get_state(self, game):
        # Get block_size from game instance or use default
        block_size = getattr(game, 'block_size', BLOCK_SIZE)

        head = game.snake[0]
        point_l = Point(head.x - block_size, head.y)
        point_r = Point(head.x + block_size, head.y)
        point_u = Point(head.x, head.y - block_size)
        point_d = Point(head.x, head.y + block_size)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r))
            or (dir_l and game.is_collision(point_l))
            or (dir_u and game.is_collision(point_u))
            or (dir_d and game.is_collision(point_d)),
            # Danger right
            (dir_u and game.is_collision(point_r))
            or (dir_d and game.is_collision(point_l))
            or (dir_l and game.is_collision(point_u))
            or (dir_r and game.is_collision(point_d)),
            # Danger left
            (dir_d and game.is_collision(point_r))
            or (dir_u and game.is_collision(point_l))
            or (dir_r and game.is_collision(point_u))
            or (dir_l and game.is_collision(point_d)),
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            # Food location
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down
        ]

        # New features for handling loops and body blocking
        snake_len = len(game.snake)
        max_len = (game.w // block_size) * (game.h // block_size)

        new_features = [
            # Snake body state (3 features)
            snake_len / max_len,  # 11: snake length ratio
            min(self.steps_since_food / 100, 1.0),  # 12: steps since last food
            self._body_density_ahead(game, block_size),  # 13: body density ahead

            # Path danger detection (4 features)
            self._check_n_steps_collision(game, 2, block_size),  # 14: danger 2 steps ahead
            self._check_n_steps_collision(game, 3, block_size),  # 15: danger 3 steps ahead
            self._is_food_path_blocked(game, block_size),  # 16: food path blocked by body
            self._is_enclosed(game, block_size),  # 17: enclosed with no escape

            # Self-trapping detection (3 new features)
            self._free_neighbors(game, block_size),  # 18: number of free directions (0-1)
            self._body_blocking_all_sides(game, block_size),  # 19: 3+ sides blocked
            self._escape_route_exists(game, block_size),  # 20: escape route exists
        ]

        return np.array(state + new_features, dtype=float)

    def _body_density_ahead(self, game, block_size):
        """Calculate how dense the snake body is in front of the head."""
        head = game.snake[0]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # left, right, up, down
        body_count = 0
        for dx, dy in directions:
            check_point = Point(head.x + dx * block_size, head.y + dy * block_size)
            if check_point in game.snake:
                body_count += 1
        return body_count / 4.0

    def _check_n_steps_collision(self, game, n, block_size):
        """Check if there is collision n steps ahead in current direction."""
        head = game.snake[0]
        if game.direction == Direction.LEFT:
            check_point = Point(head.x - n * block_size, head.y)
        elif game.direction == Direction.RIGHT:
            check_point = Point(head.x + n * block_size, head.y)
        elif game.direction == Direction.UP:
            check_point = Point(head.x, head.y - n * block_size)
        else:  # DOWN
            check_point = Point(head.x, head.y + n * block_size)
        return int(game.is_collision(check_point))

    def _is_food_path_blocked(self, game, block_size):
        """Check if the path to food is blocked by snake body."""
        head = game.snake[0]
        food = game.food

        # Determine direction to food
        if food.x < head.x:
            food_dir = Direction.LEFT
        elif food.x > head.x:
            food_dir = Direction.RIGHT
        elif food.y < head.y:
            food_dir = Direction.UP
        else:
            food_dir = Direction.DOWN

        # Check points along the path to food (up to 5 steps)
        for i in range(1, 6):
            if food_dir == Direction.LEFT:
                check_point = Point(head.x - i * block_size, head.y)
            elif food_dir == Direction.RIGHT:
                check_point = Point(head.x + i * block_size, head.y)
            elif food_dir == Direction.UP:
                check_point = Point(head.x, head.y - i * block_size)
            else:  # DOWN
                check_point = Point(head.x, head.y + i * block_size)

            # Stop if we reached the food
            if check_point == food:
                break
            # Check collision with body
            if game.is_collision(check_point):
                return 1  # Path is blocked
        return 0  # Path not blocked

    def _is_enclosed(self, game, block_size):
        """Check if the snake is enclosed with no valid moves."""
        head = game.snake[0]
        # Check all 4 adjacent cells
        moves = [
            Point(head.x - block_size, head.y),  # left
            Point(head.x + block_size, head.y),  # right
            Point(head.x, head.y - block_size),  # up
            Point(head.x, head.y + block_size),  # down
        ]
        valid_moves = sum(1 for m in moves if not game.is_collision(m))
        # If no valid moves, snake is enclosed
        return 1 if valid_moves == 0 else 0

    def _free_neighbors(self, game, block_size):
        """Calculate number of free adjacent cells around head (0-4).

        Returns normalized value (0-1) indicating how many directions are open.
        """
        head = game.snake[0]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # left/right/up/down
        count = 0
        for dx, dy in directions:
            point = Point(head.x + dx * block_size, head.y + dy * block_size)
            if not game.is_collision(point):
                count += 1
        return count / 4.0  # Normalize to 0-1

    def _body_blocking_all_sides(self, game, block_size):
        """Check if 3 or more directions are blocked by body/wall.

        This detects the trap situation where snake is about to be enclosed.
        """
        head = game.snake[0]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        blocked = 0
        for dx, dy in directions:
            point = Point(head.x + dx * block_size, head.y + dy * block_size)
            if game.is_collision(point):
                blocked += 1
        return 1 if blocked >= 3 else 0  # 3+ directions blocked = danger

    def _escape_route_exists(self, game, block_size):
        """Check if there is an escape route using BFS.

        Returns 1 if there is enough free space to escape (>= snake length),
        0 if trapped in a space smaller than snake length.
        """
        head = game.snake[0]

        # Build set of occupied positions (snake body)
        occupied = set()
        for segment in game.snake:
            occupied.add((segment.x, segment.y))

        # BFS to find reachable empty cells
        from collections import deque
        queue = deque([(head.x, head.y)])
        visited = set([(head.x, head.y)])
        reachable_cells = 0
        max_cells = 1000  # Upper limit to prevent infinite loops

        while queue and reachable_cells < max_cells:
            x, y = queue.popleft()
            reachable_cells += 1

            # Check all 4 directions
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx * block_size, y + dy * block_size
                # Check bounds
                if nx < 0 or nx >= game.w or ny < 0 or ny >= game.h:
                    continue
                if (nx, ny) in occupied:
                    continue
                if (nx, ny) in visited:
                    continue

                visited.add((nx, ny))
                queue.append((nx, ny))

        # If reachable space >= snake length, there's an escape route
        min_escape_space = len(game.snake)
        return 1 if reachable_cells >= min_escape_space else 0

    def get_grid_state(self, game, grid_size: int = 16):
        """Convert game state to grid representation for CNN.

        Returns:
            numpy array of shape (3, grid_size, grid_size)
            - Channel 0: snake body (excluding head)
            - Channel 1: food location
            - Channel 2: snake head (helps with orientation)
        """
        block_size = getattr(game, 'block_size', 20)

        # Calculate grid dimensions
        h = game.h // block_size
        w = game.w // block_size

        # Create 3-channel grid (simplified from 3-channel with boundaries)
        grid = np.zeros((3, grid_size, grid_size), dtype=np.float32)

        # Scale factors to fit game grid into grid_size
        scale_h = h / grid_size
        scale_w = w / grid_size

        # Channel 0: snake body (excluding head)
        head = game.snake[0]
        for segment in game.snake[1:]:  # Skip head
            px = int(segment.x // block_size / scale_w)
            py = int(segment.y // block_size / scale_h)
            px = min(px, grid_size - 1)
            py = min(py, grid_size - 1)
            grid[0, py, px] = 1.0

        # Channel 1: food
        fx = int(game.food.x // block_size / scale_w)
        fy = int(game.food.y // block_size / scale_h)
        fx = min(fx, grid_size - 1)
        fy = min(fy, grid_size - 1)
        grid[1, fy, fx] = 1.0

        # Channel 2: snake head (helps with orientation)
        hx = int(head.x // block_size / scale_w)
        hy = int(head.y // block_size / scale_h)
        hx = min(hx, grid_size - 1)
        hy = min(hy, grid_size - 1)
        grid[2, hy, hx] = 1.0

        return grid

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > self.batch_size:
            min_sample = random.sample(self.memory, self.batch_size)  # List of tuples
        else:
            min_sample = list(self.memory)
        states, actions, rewards, next_states, dones = zip(*min_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # Random moves: tradeoff exploration / exploitation
        # Epsilon decay: starts at epsilon_start and decreases by 1 each game
        self.epsilon = max(self.epsilon_min, self.epsilon_start - self.n_games)
        final_move = [0, 0, 0]
        if random.randint(0, self.epsilon_threshold) < self.epsilon:
            move = random.randint(0, 2)
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            # For CNN: add batch dimension if needed (3D -> 4D)
            if len(state0.shape) == 3:
                state0 = state0.unsqueeze(0)
            prediction = self.model(state0)
            move = int(torch.argmax(prediction, dim=-1).item())
        final_move[move] = 1
        return final_move
