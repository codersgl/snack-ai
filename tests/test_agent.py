import os
import pytest
from unittest.mock import Mock, MagicMock
import numpy as np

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
        assert len(state) == 18
