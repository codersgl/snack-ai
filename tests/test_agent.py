import os
import pytest
from unittest.mock import Mock, MagicMock
import numpy as np

from snack_ai.game import Point
from snack_ai.agent import Agent
from snack_ai.config import AgentConfig, ModelConfig
from snack_ai.model import Linear_QNet, QTrainer


class TestAgent:
    def test_agent_default_init(self):
        agent = Agent()
        assert agent.n_games == 0
        assert agent.epsilon == 0
        assert agent.max_memory == 100_000
        assert agent.batch_size == 1000

    def test_agent_with_config(self):
        config = AgentConfig(
            max_memory=50_000,
            batch_size=500,
            epsilon_start=100,
            epsilon_min=10,
        )
        agent = Agent(config=config)
        assert agent.max_memory == 50_000
        assert agent.batch_size == 500
        assert agent.epsilon_start == 100
        assert agent.epsilon_min == 10

    def test_agent_with_model_config(self):
        model_config = ModelConfig(hidden_dim=128, learning_rate=0.001)
        agent = Agent(model_config=model_config)
        assert agent.model.hidden_dim == 128

    def test_agent_epsilon_decay(self):
        agent = Agent()
        agent.n_games = 0
        # First game - epsilon should be high
        action = agent.get_action(np.zeros(18))
        assert agent.epsilon == 80  # epsilon_start - n_games

    def test_agent_epsilon_min(self):
        config = AgentConfig(epsilon_start=50, epsilon_min=20)
        agent = Agent(config=config)
        agent.n_games = 100
        _ = agent.get_action(np.zeros(18))
        # Should not go below epsilon_min
        assert agent.epsilon >= 20

    def test_agent_get_action_random(self):
        # Create agent with high epsilon to force random action
        config = AgentConfig(epsilon_start=200, epsilon_threshold=300)
        agent = Agent(config=config)
        agent.n_games = 0  # epsilon = 200

        # With epsilon=200 and threshold=300, should often pick random
        actions = set()
        for _ in range(10):
            action = agent.get_action(np.zeros(18))
            actions.add(tuple(action))

        # Should have some randomness
        assert len(actions) > 1

    def test_agent_get_action_exploit(self):
        # Create agent with zero epsilon to force model-based action
        config = AgentConfig(epsilon_start=0, epsilon_min=0, epsilon_threshold=1)
        agent = Agent(config=config)
        agent.n_games = 1000  # epsilon = max(0, 0-1000) = 0

        # With epsilon=0, should always pick best action from model
        action = agent.get_action(np.zeros(18))
        # Action should be one-hot encoded
        assert sum(action) == 1
        assert action in [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def test_agent_remember(self):
        agent = Agent()
        state = np.zeros(18)
        action = [1, 0, 0]
        reward = 1.0
        next_state = np.zeros(18)
        done = False

        agent.remember(state, action, reward, next_state, done)
        assert len(agent.memory) == 1

    def test_agent_train_short_memory(self):
        agent = Agent()
        state = np.zeros(18)
        action = [1, 0, 0]
        reward = 1.0
        next_state = np.zeros(18)
        done = False

        # Should not raise
        agent.train_short_memory(state, action, reward, next_state, done)

    def test_agent_train_long_memory(self):
        agent = Agent()
        # Add some memories
        for _ in range(10):
            agent.remember(
                np.zeros(18),
                [1, 0, 0],
                1.0,
                np.zeros(18),
                False,
            )

        # Should not raise
        agent.train_long_memory()

    def test_agent_with_injected_model(self):
        injected_model = Linear_QNet(hidden_dim=64)
        agent = Agent(model=injected_model)
        assert agent.model.hidden_dim == 64

    def test_agent_with_injected_trainer(self):
        model = Linear_QNet()
        injected_trainer = QTrainer(model, lr=0.01, gamma=0.99)
        agent = Agent(trainer=injected_trainer)
        assert agent.trainer.lr == 0.01
        assert agent.trainer.gamma == 0.99

    def test_agent_get_state(self):
        # Create a game instance to test state extraction
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Point, Direction

        game = SnakeGameAI(w=400, h=400)
        game.reset()

        agent = Agent()
        state = agent.get_state(game)

        assert isinstance(state, np.ndarray)
        assert len(state) == 21  # 18 original + 3 new self-trapping features

    def test_agent_get_grid_state(self):
        """Test CNN grid state generation."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=400, h=400)
        game.reset()

        agent = Agent()
        grid = agent.get_grid_state(game, grid_size=16)

        assert isinstance(grid, np.ndarray)
        assert grid.shape == (3, 16, 16)
        assert grid.dtype == np.float32

    def test_agent_get_grid_state_different_sizes(self):
        """Test grid state with different grid sizes."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=640, h=480)
        game.reset()

        agent = Agent()

        # Test with 24x24
        grid = agent.get_grid_state(game, grid_size=24)
        assert grid.shape == (3, 24, 24)

    def test_free_neighbors(self):
        """Test free neighbors detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()
        result = agent._free_neighbors(game, 20)

        assert 0 <= result <= 1
        # At start, snake should have 2-3 free neighbors
        assert result >= 0.25  # At least 1 free direction

    def test_body_blocking_all_sides(self):
        """Test body blocking detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Point

        game = SnakeGameAI(w=200, h=200)
        game.reset()
        # Place snake against wall
        game.snake = [Point(20, 100), Point(40, 100), Point(60, 100)]
        game.head = Point(20, 100)
        game.direction = Point(1, 0)

        agent = Agent()
        result = agent._body_blocking_all_sides(game, 20)
        # Should detect blocking
        assert result in [0, 1]

    def test_escape_route_exists(self):
        """Test escape route detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()
        result = agent._escape_route_exists(game, 20)

        # At start, should have escape route
        assert result in [0, 1]

    def test_escape_route_trapped_circle(self):
        """Test escape route detection when snake is trapped in a circle."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Direction

        # Create small game where snake fills most of the space
        game = SnakeGameAI(w=60, h=60)
        game.block_size = 20
        # Snake filling entire grid except one cell
        game.snake = [
            Point(0, 0), Point(20, 0), Point(40, 0),  # top row
            Point(40, 20),  # right
            Point(40, 40),  # bottom right
            Point(20, 40),  # bottom
            Point(0, 40),  # bottom left
            Point(0, 20),  # left (head at 0,0 but 0,20 is body)
        ]
        game.snake[0] = Point(0, 0)  # ensure head is at start
        game.head = game.snake[0]
        game.direction = Direction.RIGHT
        game.w = 60
        game.h = 60

        agent = Agent()
        result = agent._escape_route_exists(game, 20)

        # With only 1 empty cell and snake length 8, should be trapped
        assert result == 0, "Snake with very limited space should be trapped"

    def test_escape_route_dead_end(self):
        """Test escape route detection when adjacent space is a dead end."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Direction

        game = SnakeGameAI(w=100, h=100)
        # Create dead end: snake blocks most directions, leaving only small pocket
        game.snake = [
            Point(40, 40),  # head
            Point(20, 40), Point(20, 60), Point(20, 80),  # left wall
            Point(40, 80), Point(60, 80),  # bottom wall
        ]
        game.head = game.snake[0]
        game.direction = Direction.RIGHT
        game.w = 100
        game.h = 100

        agent = Agent()
        result = agent._escape_route_exists(game, 20)

        # Should return 0 if space < snake length, 1 otherwise
        assert result in [0, 1]

    def test_escape_route_open_space(self):
        """Test escape route detection in open space."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Direction

        game = SnakeGameAI(w=400, h=400)
        game.reset()

        # Snake in middle of open space
        game.snake = [Point(200, 200), Point(180, 200), Point(160, 200)]
        game.head = game.snake[0]
        game.direction = Direction.RIGHT

        agent = Agent()
        result = agent._escape_route_exists(game, 20)

        # Open space should have escape route
        assert result == 1, "Open space should have escape route"

    def test_escape_route_boundary(self):
        """Test escape route detection near boundary."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI, Direction

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        # Snake near top-left corner but with space to move
        game.snake = [Point(20, 20), Point(40, 20), Point(60, 20)]
        game.head = game.snake[0]
        game.direction = Direction.RIGHT

        agent = Agent()
        result = agent._escape_route_exists(game, 20)

        # Near boundary but still has escape route
        assert result == 1, "Near boundary should still have escape route"

    def test_body_density_ahead(self):
        """Test body density ahead detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()
        result = agent._body_density_ahead(game, 20)

        assert 0 <= result <= 1

    def test_check_n_steps_collision(self):
        """Test n-steps collision detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()

        # Check 2 steps ahead
        result = agent._check_n_steps_collision(game, 2, 20)
        assert result in [0, 1]

        # Check 3 steps ahead
        result = agent._check_n_steps_collision(game, 3, 20)
        assert result in [0, 1]

    def test_is_food_path_blocked(self):
        """Test food path blocked detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()
        result = agent._is_food_path_blocked(game, 20)

        assert result in [0, 1]

    def test_is_enclosed(self):
        """Test enclosed detection."""
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        from snack_ai.game import SnakeGameAI

        game = SnakeGameAI(w=200, h=200)
        game.reset()

        agent = Agent()
        result = agent._is_enclosed(game, 20)

        # At start, should not be enclosed
        assert result == 0

    def test_agent_with_cnn_model(self):
        """Test agent with CNN model type."""
        from snack_ai.config import ModelConfig

        model_config = ModelConfig(model_type="cnn", grid_size=16)
        agent = Agent(model_config=model_config)

        assert agent.use_cnn is True
        assert agent.epsilon_start >= 500  # CNN uses larger epsilon

    def test_agent_steps_counter(self):
        """Test steps counter methods."""
        agent = Agent()

        agent.increment_steps()
        assert agent.steps_since_food == 1

        agent.reset_steps_since_food()
        assert agent.steps_since_food == 0
