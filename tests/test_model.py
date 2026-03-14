import os
import tempfile
import pytest
import torch
import torch.nn as nn

from snack_ai.model import Linear_QNet, CNN_QNet, QTrainer
from snack_ai.config import ModelConfig


class TestLinearQNet:
    def test_model_default_init(self):
        model = Linear_QNet()
        assert model.input_dim == 18
        assert model.hidden_dim == 256
        assert model.output_dim == 3

    def test_model_custom_init(self):
        model = Linear_QNet(input_dim=20, hidden_dim=128, output_dim=4)
        assert model.input_dim == 20
        assert model.hidden_dim == 128
        assert model.output_dim == 4

    def test_model_forward(self):
        model = Linear_QNet()
        x = torch.randn(1, 18)
        output = model(x)
        assert output.shape == (1, 3)

    def test_model_forward_batch(self):
        model = Linear_QNet()
        x = torch.randn(32, 18)
        output = model(x)
        assert output.shape == (32, 3)

    def test_model_with_config(self):
        config = ModelConfig(input_dim=15, hidden_dim=256, output_dim=3)
        model = Linear_QNet(config=config)
        assert model.input_dim == 15

    def test_model_save_load(self):
        model = Linear_QNet(hidden_dim=64)
        # Get some initial state
        x = torch.randn(1, 18)
        _ = model(x)
        original_output = model(x).clone()

        # Save model
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_model.pth")
            model.save(save_path)

            # Create new model and load
            new_model = Linear_QNet(hidden_dim=64)
            new_model.load_state_dict(torch.load(save_path))

            # Outputs should match
            new_output = new_model(x)
            assert torch.allclose(original_output, new_output)

    def test_activation_functions(self):
        # Test ReLU
        model = Linear_QNet(activation="relu")
        assert isinstance(model.net[1], nn.ReLU)

        # Test Tanh
        model = Linear_QNet(activation="tanh")
        assert isinstance(model.net[1], nn.Tanh)


class TestQTrainer:
    def test_trainer_default_init(self):
        model = Linear_QNet()
        trainer = QTrainer(model)
        assert trainer.lr == 0.0001
        assert trainer.gamma == 0.9

    def test_trainer_custom_init(self):
        model = Linear_QNet()
        trainer = QTrainer(model, lr=0.001, gamma=0.95)
        assert trainer.lr == 0.001
        assert trainer.gamma == 0.95

    def test_trainer_train_step(self):
        model = Linear_QNet()
        trainer = QTrainer(model, lr=0.001, gamma=0.9)

        # Single step training
        state = torch.randn(1, 18)
        action = torch.tensor([[1, 0, 0]])
        reward = torch.tensor([[1.0]])
        next_state = torch.randn(1, 18)
        done = (False,)

        trainer.train_step(state, action, reward, next_state, done)

    def test_trainer_train_step_batch(self):
        model = Linear_QNet()
        trainer = QTrainer(model, lr=0.001, gamma=0.9)

        # Batch training
        states = torch.randn(32, 18)
        actions = torch.randint(0, 3, (32, 1))
        rewards = torch.randn(32, 1)
        next_states = torch.randn(32, 18)
        dones = [False] * 32

        trainer.train_step(states, actions, rewards, next_states, dones)

    def test_different_optimizers(self):
        model = Linear_QNet()

        # AdamW
        trainer = QTrainer(model, optimizer="adamw")
        assert isinstance(trainer.optimizer, torch.optim.AdamW)

        # Adam
        trainer = QTrainer(model, optimizer="adam")
        assert isinstance(trainer.optimizer, torch.optim.Adam)

        # SGD
        trainer = QTrainer(model, optimizer="sgd")
        assert isinstance(trainer.optimizer, torch.optim.SGD)

    def test_different_loss_functions(self):
        model = Linear_QNet()

        # MSE
        trainer = QTrainer(model, loss_fn="mse")
        assert isinstance(trainer.criterion, nn.MSELoss)

        # Huber
        trainer = QTrainer(model, loss_fn="huber")
        assert isinstance(trainer.criterion, nn.HuberLoss)

    def test_trainer_auto_lr_mlp(self):
        """Test auto learning rate for MLP."""
        model = Linear_QNet()
        trainer = QTrainer(model)  # No lr specified
        assert trainer.lr == 0.0001

    def test_trainer_auto_lr_cnn(self):
        """Test auto learning rate for CNN."""
        model = CNN_QNet()
        trainer = QTrainer(model)  # No lr specified
        assert trainer.lr == 0.001

    def test_trainer_explicit_lr_overrides_auto(self):
        """Test explicit lr overrides auto detection."""
        model = CNN_QNet()
        trainer = QTrainer(model, lr=0.005)
        assert trainer.lr == 0.005


class TestCNNQNet:
    def test_cnn_default_init(self):
        model = CNN_QNet()
        assert model.grid_size == 16  # Default is 16
        assert model.output_dim == 3

    def test_cnn_custom_init(self):
        model = CNN_QNet(grid_size=24, output_dim=3)
        assert model.grid_size == 24
        assert model.output_dim == 3

    def test_cnn_with_config(self):
        config = ModelConfig(grid_size=32, output_dim=3)
        model = CNN_QNet(config=config)
        assert model.grid_size == 32

    def test_cnn_forward_single(self):
        """Test forward pass with single input."""
        model = CNN_QNet(grid_size=16)
        x = torch.randn(1, 3, 16, 16)
        output = model(x)
        assert output.shape == (1, 3)

    def test_cnn_forward_batch(self):
        """Test forward pass with batch input."""
        model = CNN_QNet(grid_size=16)
        x = torch.randn(8, 3, 16, 16)
        output = model(x)
        assert output.shape == (8, 3)

    def test_cnn_forward_different_sizes(self):
        """Test forward with different grid sizes."""
        model = CNN_QNet(grid_size=24)
        x = torch.randn(1, 3, 24, 24)
        output = model(x)
        assert output.shape == (1, 3)

    def test_cnn_save_load(self):
        """Test CNN model save and load."""
        model = CNN_QNet(grid_size=16)
        x = torch.randn(1, 3, 16, 16)
        original_output = model(x).clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "cnn_model.pth")
            model.save(save_path)

            new_model = CNN_QNet(grid_size=16)
            new_model.load_state_dict(torch.load(save_path))

            new_output = new_model(x)
            assert torch.allclose(original_output, new_output)

    def test_cnn_train_step_single(self):
        """Test CNN training with single sample."""
        model = CNN_QNet(grid_size=16)
        trainer = QTrainer(model, lr=0.001)

        state = torch.randn(1, 3, 16, 16)
        action = torch.tensor([[1, 0, 0]])
        reward = torch.tensor([[1.0]])
        next_state = torch.randn(1, 3, 16, 16)
        done = (False,)

        # Should not raise
        trainer.train_step(state, action, reward, next_state, done)

    def test_cnn_train_step_batch(self):
        """Test CNN training with batch."""
        model = CNN_QNet(grid_size=16)
        trainer = QTrainer(model, lr=0.001)

        states = torch.randn(4, 3, 16, 16)
        actions = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
        rewards = torch.tensor([[1.0], [0.0], [-1.0], [1.0]])
        next_states = torch.randn(4, 3, 16, 16)
        dones = [False, False, True, False]

        # Should not raise
        trainer.train_step(states, actions, rewards, next_states, dones)
