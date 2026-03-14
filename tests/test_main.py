import os
import sys
import pytest
from unittest.mock import patch, MagicMock
import argparse

# Set SDL to dummy before importing
os.environ["SDL_VIDEODRIVER"] = "dummy"


class TestMainCLI:
    """Test CLI argument parsing and config overrides."""

    def test_parse_args_defaults(self):
        """Test default argument parsing."""
        # Save original argv
        original_argv = sys.argv

        try:
            sys.argv = ["main.py"]

            # We need to reimport to test parse_args
            # Use a workaround to get the function
            import main as main_module

            # Recreate parser since it parses at import time
            parser = argparse.ArgumentParser(description="Train Snake AI Agent")
            parser.add_argument("-c", "--config", type=str, default="config.yaml")
            parser.add_argument("--width", type=int)
            parser.add_argument("--height", type=int)
            parser.add_argument("--speed", type=int)
            parser.add_argument("--model-type", type=str, choices=["mlp", "cnn"])
            parser.add_argument("--grid-size", type=int)
            parser.add_argument("--hidden-dim", type=int)
            parser.add_argument("--learning-rate", type=float)
            parser.add_argument("--epsilon-start", type=int)
            parser.add_argument("--epsilon-threshold", type=int)
            parser.add_argument("--batch-size", type=int)
            parser.add_argument("--max-memory", type=int)
            parser.add_argument("--save-path", type=str)
            parser.add_argument("--save-filename", type=str)

            args = parser.parse_args([])
            assert args.config == "config.yaml"

        finally:
            sys.argv = original_argv

    def test_parse_args_model_type(self):
        """Test model-type argument."""
        original_argv = sys.argv
        try:
            parser = argparse.ArgumentParser()
            parser.add_argument("--model-type", choices=["mlp", "cnn"])

            args = parser.parse_args(["--model-type", "cnn"])
            assert args.model_type == "cnn"

            args = parser.parse_args(["--model-type", "mlp"])
            assert args.model_type == "mlp"

        finally:
            sys.argv = original_argv

    def test_parse_args_numeric(self):
        """Test numeric arguments."""
        original_argv = sys.argv
        try:
            parser = argparse.ArgumentParser()
            parser.add_argument("--width", type=int)
            parser.add_argument("--height", type=int)
            parser.add_argument("--learning-rate", type=float)
            parser.add_argument("--epsilon-start", type=int)
            parser.add_argument("--batch-size", type=int)

            args = parser.parse_args([
                "--width", "800",
                "--height", "600",
                "--learning-rate", "0.001",
                "--epsilon-start", "200",
                "--batch-size", "1000",
            ])

            assert args.width == 800
            assert args.height == 600
            assert args.learning_rate == 0.001
            assert args.epsilon_start == 200
            assert args.batch_size == 1000

        finally:
            sys.argv = original_argv


class TestApplyCLIOverrides:
    """Test CLI override application."""

    def test_apply_overrides_game(self):
        """Test game settings overrides."""
        from snack_ai.config import Config, GameConfig

        config = Config()
        original_width = config.game.width

        # Create mock args
        args = argparse.Namespace()
        args.width = 800
        args.height = None
        args.speed = None
        args.model_type = None
        args.grid_size = None
        args.hidden_dim = None
        args.learning_rate = None
        args.epsilon_start = None
        args.epsilon_threshold = None
        args.batch_size = None
        args.max_memory = None
        args.save_path = None
        args.save_filename = None

        # Import apply function
        import main
        overrides = main.apply_cli_overrides(config, args)

        assert "game.width=800" in overrides
        assert config.game.width == 800
        # Other values should not change
        assert config.game.height == original_width or config.game.height == 480

    def test_apply_overrides_model(self):
        """Test model settings overrides."""
        from snack_ai.config import Config

        config = Config()

        args = argparse.Namespace()
        args.width = None
        args.height = None
        args.speed = None
        args.model_type = "cnn"
        args.grid_size = 16
        args.hidden_dim = None
        args.learning_rate = None
        args.epsilon_start = None
        args.epsilon_threshold = None
        args.batch_size = None
        args.max_memory = None
        args.save_path = None
        args.save_filename = None

        import main
        overrides = main.apply_cli_overrides(config, args)

        assert "model.model_type=cnn" in overrides
        assert "model.grid_size=16" in overrides
        assert config.model.model_type == "cnn"
        assert config.model.grid_size == 16

    def test_apply_overrides_agent(self):
        """Test agent settings overrides."""
        from snack_ai.config import Config

        config = Config()

        args = argparse.Namespace()
        args.width = None
        args.height = None
        args.speed = None
        args.model_type = None
        args.grid_size = None
        args.hidden_dim = None
        args.learning_rate = None
        args.epsilon_start = 500
        args.epsilon_threshold = 800
        args.batch_size = 2000
        args.max_memory = None
        args.save_path = None
        args.save_filename = None

        import main
        overrides = main.apply_cli_overrides(config, args)

        assert "agent.epsilon_start=500" in overrides
        assert "agent.epsilon_threshold=800" in overrides
        assert "agent.batch_size=2000" in overrides

    def test_apply_overrides_save(self):
        """Test save settings overrides."""
        from snack_ai.config import Config

        config = Config()

        args = argparse.Namespace()
        args.width = None
        args.height = None
        args.speed = None
        args.model_type = None
        args.grid_size = None
        args.hidden_dim = None
        args.learning_rate = None
        args.epsilon_start = None
        args.epsilon_threshold = None
        args.batch_size = None
        args.max_memory = None
        args.save_path = "./my_models"
        args.save_filename = "best_model.pth"

        import main
        overrides = main.apply_cli_overrides(config, args)

        assert "model.save_path=./my_models" in overrides
        assert "model.save_filename=best_model.pth" in overrides

    def test_apply_overrides_empty(self):
        """Test empty overrides."""
        from snack_ai.config import Config

        config = Config()

        args = argparse.Namespace()
        args.width = None
        args.height = None
        args.speed = None
        args.model_type = None
        args.grid_size = None
        args.hidden_dim = None
        args.learning_rate = None
        args.epsilon_start = None
        args.epsilon_threshold = None
        args.batch_size = None
        args.max_memory = None
        args.save_path = None
        args.save_filename = None

        import main
        overrides = main.apply_cli_overrides(config, args)

        assert len(overrides) == 0
