import os
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.optim as optim

if TYPE_CHECKING:
    from snack_ai.config import ModelConfig


class Linear_QNet(nn.Module):
    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 256,
        output_dim: int = 3,
        config: Optional["ModelConfig"] = None,
        activation: str = "relu",
    ) -> None:
        """Initialize the Q-network.

        Args:
            input_dim: Input dimension (used if config is None).
            hidden_dim: Hidden layer dimension (used if config is None).
            output_dim: Output dimension (used if config is None).
            config: ModelConfig object for configuration.
            activation: Activation function name (used if config is None).
        """
        super().__init__()

        if config is not None:
            self.input_dim = config.input_dim
            self.hidden_dim = config.hidden_dim
            self.output_dim = config.output_dim
            self.save_path = config.save_path
            self.save_filename = config.save_filename
            activation = self._get_activation(config.activation)
        else:
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.output_dim = output_dim
            self.save_path = "./model"
            self.save_filename = "model.pth"
            activation = self._get_activation(activation)

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            activation,
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    @staticmethod
    def _get_activation(name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "leaky_relu": nn.LeakyReLU(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(name.lower(), nn.ReLU())

    def forward(self, x: torch.Tensor):
        return self.net(x)

    def save(self, file_name: Optional[str] = None):
        file_name = file_name or self.save_filename
        model_folder_path = self.save_path
        if not os.path.exists(model_folder_path):
            os.mkdir(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)

    def load(self, file_name: Optional[str] = None):
        """Load model from disk.

        Args:
            file_name: Path to load the model from (relative to save_path).
        """
        file_name = file_name or self.save_filename
        file_path = os.path.join(self.save_path, file_name)
        if os.path.exists(file_path):
            self.load_state_dict(torch.load(file_path))


class CNN_QNet(nn.Module):
    """CNN-based Q-Network for Snake with grid-based input."""

    # Default grid size for CNN
    DEFAULT_GRID_SIZE = 16

    def __init__(
        self,
        grid_size: int = 16,
        output_dim: int = 3,
        config: Optional["ModelConfig"] = None,
    ) -> None:
        """Initialize the CNN Q-network.

        Args:
            grid_size: Size of the square grid input (default 16 for faster training).
            output_dim: Output dimension (number of actions).
            config: ModelConfig object for configuration.
        """
        super().__init__()

        if config is not None:
            self.grid_size = config.grid_size if hasattr(config, 'grid_size') else self.DEFAULT_GRID_SIZE
            self.output_dim = config.output_dim
            self.save_path = config.save_path
            self.save_filename = config.save_filename
        else:
            self.grid_size = grid_size
            self.output_dim = output_dim
            self.save_path = "./model"
            self.save_filename = "model_cnn.pth"

        # Simplified CNN: 2 conv layers with fewer channels
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # grid_size / 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # grid_size / 4
        )

        # Calculate flattened size
        flat_size = 32 * (self.grid_size // 4) * (self.grid_size // 4)

        # Smaller FC layer
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 64),
            nn.ReLU(),
            nn.Linear(64, self.output_dim),
        )

    def forward(self, x: torch.Tensor):
        # x expected: (batch, channels, height, width)
        x = self.conv(x)
        return self.fc(x)

    def save(self, file_name: Optional[str] = None):
        file_name = file_name or self.save_filename
        model_folder_path = self.save_path
        if not os.path.exists(model_folder_path):
            os.mkdir(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)

    def load(self, file_name: Optional[str] = None):
        """Load model from disk."""
        file_name = file_name or self.save_filename
        file_path = os.path.join(self.save_path, file_name)
        if os.path.exists(file_path):
            self.load_state_dict(torch.load(file_path))


class QTrainer:
    # Default learning rates for different model types
    DEFAULT_LR = {
        "mlp": 0.0001,
        "cnn": 0.001,  # CNN needs higher learning rate
    }

    def __init__(
        self,
        model: nn.Module,
        lr: float = None,
        gamma: float = 0.9,
        optimizer: str = "adamw",
        loss_fn: str = "mse",
    ) -> None:
        """Initialize the Q-trainer.

        Args:
            model: The Q-network to train.
            lr: Learning rate. If None, auto-select based on model type.
            gamma: Discount factor.
            optimizer: Optimizer name ('adamw', 'adam', 'sgd').
            loss_fn: Loss function name ('mse', 'huber').
        """
        # Auto-select learning rate based on model type
        if lr is None:
            if isinstance(model, CNN_QNet):
                lr = self.DEFAULT_LR["cnn"]
            else:
                lr = self.DEFAULT_LR["mlp"]

        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.optimizer = self._get_optimizer(optimizer, model.parameters(), lr)
        self.criterion = self._get_loss_fn(loss_fn)

    @staticmethod
    def _get_optimizer(name: str, params, lr: float):
        """Get optimizer by name."""
        name_lower = name.lower()
        if name_lower == "adamw":
            return optim.AdamW(params, lr=lr)
        elif name_lower == "adam":
            return optim.Adam(params, lr=lr)
        elif name_lower == "sgd":
            return optim.SGD(params, lr=lr)
        else:
            return optim.AdamW(params, lr=lr)

    @staticmethod
    def _get_loss_fn(name: str):
        """Get loss function by name."""
        name_lower = name.lower()
        if name_lower == "mse":
            return nn.MSELoss()
        elif name_lower == "huber":
            return nn.HuberLoss()
        elif name_lower == "smooth_l1":
            return nn.SmoothL1Loss()
        else:
            return nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)

        # Handle both MLP and CNN inputs:
        # MLP: 1D (single) or 2D (batch)
        # CNN: 3D (single) or 4D (batch)
        state_dim = len(state.size())
        # Detect CNN: 3D single or 4D batch
        is_cnn = state_dim == 3 or state_dim == 4
        is_single = state_dim == 1 or state_dim == 3

        if is_single:
            state = state.unsqueeze(0)
            next_state = next_state.unsqueeze(0)
            action = action.unsqueeze(0)
            reward = reward.unsqueeze(0)
            done = (done,)
        # 1. predict Q values with current state
        pred = self.model(state)
        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                ns = next_state[idx]
                # Add batch dim if needed (for both MLP and CNN single samples)
                if len(ns.shape) == 1 or len(ns.shape) == 3:
                    ns = ns.unsqueeze(0)
                Q_new = reward[idx] + self.gamma * torch.max(
                    self.model(ns)
                )
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # 2. Q_new = r + gamma * max(next_predict Q values) -> only do this if not done
        # pred.clone()
        # preds[argmax(acction)] = Q_new
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()

        self.optimizer.step()
