import pytest
from snack_ai.config import (
    Config,
    GameConfig,
    ModelConfig,
    AgentConfig,
    PlotConfig,
)


class TestGameConfig:
    def test_default_config(self):
        config = GameConfig()
        assert config.width == 640
        assert config.height == 480
        assert config.block_size == 20
        assert config.speed == 40

    def test_custom_config(self):
        config = GameConfig(width=800, height=600, block_size=30, speed=60)
        assert config.width == 800
        assert config.height == 600
        assert config.block_size == 30
        assert config.speed == 60

    def test_config_to_dict(self):
        config = GameConfig()
        d = config.to_dict()
        assert d["width"] == 640
        assert d["height"] == 480

    def test_config_from_dict(self):
        data = {"width": 800, "height": 600, "block_size": 25}
        config = GameConfig.from_dict(data)
        assert config.width == 800
        assert config.height == 600
        assert config.block_size == 25

    def test_rewards_config(self):
        config = GameConfig(
            food_reward=15.0,
            collision_reward=-20.0,
            timeout_reward=-5.0,
        )
        assert config.food_reward == 15.0
        assert config.collision_reward == -20.0
        assert config.timeout_reward == -5.0


class TestModelConfig:
    def test_default_config(self):
        config = ModelConfig()
        assert config.input_dim == 11
        assert config.hidden_dim == 256
        assert config.output_dim == 3

    def test_custom_config(self):
        config = ModelConfig(input_dim=20, hidden_dim=512, output_dim=4)
        assert config.input_dim == 20
        assert config.hidden_dim == 512
        assert config.output_dim == 4

    def test_config_to_dict(self):
        config = ModelConfig()
        d = config.to_dict()
        assert d["input_dim"] == 11
        assert d["hidden_dim"] == 256

    def test_config_from_dict(self):
        data = {"hidden_dim": 128, "learning_rate": 0.001}
        config = ModelConfig.from_dict(data)
        assert config.hidden_dim == 128
        assert config.learning_rate == 0.001

    def test_model_type_config(self):
        """Test model_type configuration."""
        config = ModelConfig(model_type="mlp")
        assert config.model_type == "mlp"

        config = ModelConfig(model_type="cnn")
        assert config.model_type == "cnn"

    def test_grid_size_config(self):
        """Test grid_size configuration for CNN."""
        config = ModelConfig(grid_size=24)
        assert config.grid_size == 24

        config = ModelConfig(grid_size=16)
        assert config.grid_size == 16

    def test_model_config_to_dict_all(self):
        """Test to_dict includes all fields."""
        config = ModelConfig(
            model_type="cnn",
            input_dim=21,
            hidden_dim=256,
            output_dim=3,
            grid_size=16,
            learning_rate=0.001,
        )
        d = config.to_dict()
        assert d["model_type"] == "cnn"
        assert d["grid_size"] == 16

    def test_model_config_from_dict_all(self):
        """Test from_dict includes all fields."""
        data = {
            "model_type": "cnn",
            "input_dim": 21,
            "hidden_dim": 256,
            "grid_size": 16,
            "learning_rate": 0.001,
        }
        config = ModelConfig.from_dict(data)
        assert config.model_type == "cnn"
        assert config.grid_size == 16
        assert config.input_dim == 21


class TestAgentConfig:
    def test_default_config(self):
        config = AgentConfig()
        assert config.max_memory == 100_000
        assert config.batch_size == 1000
        assert config.learning_rate == 0.0001

    def test_custom_config(self):
        config = AgentConfig(
            max_memory=50_000,
            batch_size=500,
            epsilon_start=100,
        )
        assert config.max_memory == 50_000
        assert config.batch_size == 500
        assert config.epsilon_start == 100

    def test_epsilon_settings(self):
        config = AgentConfig(epsilon_start=100, epsilon_min=10, epsilon_threshold=150)
        assert config.epsilon_start == 100
        assert config.epsilon_min == 10
        assert config.epsilon_threshold == 150


class TestPlotConfig:
    def test_default_config(self):
        config = PlotConfig()
        assert config.title == "Training..."
        assert config.xlabel == "Number of Games"
        assert config.ylabel == "Score"

    def test_custom_config(self):
        config = PlotConfig(title="Custom", pause_time=0.05)
        assert config.title == "Custom"
        assert config.pause_time == 0.05


class TestConfig:
    def test_default_config(self):
        config = Config()
        assert config.game.width == 640
        assert config.model.hidden_dim == 256
        assert config.agent.max_memory == 100_000

    def test_config_to_dict(self):
        config = Config()
        d = config.to_dict()
        assert "game" in d
        assert "model" in d
        assert "agent" in d

    def test_config_from_dict(self):
        data = {
            "game": {"width": 800, "height": 600},
            "model": {"hidden_dim": 128},
            "agent": {"batch_size": 500},
        }
        config = Config.from_dict(data)
        assert config.game.width == 800
        assert config.model.hidden_dim == 128
        assert config.agent.batch_size == 500

    def test_config_from_yaml_not_exists(self):
        # Should return default config when file doesn't exist
        config = Config.from_yaml("nonexistent.yaml")
        assert config.game.width == 640
        assert config.model.hidden_dim == 256
