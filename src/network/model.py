"""
Neural network architecture for chess.
ResNet backbone with policy and value heads (AlphaZero style).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual block with 2 conv layers and skip connection."""

    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class ChessNet(nn.Module):
    """
    Chess neural network with policy and value heads.

    Args:
        num_blocks: Number of residual blocks
        num_channels: Number of channels in conv layers
        input_channels: Number of input planes (default 20)
    """

    def __init__(self, num_blocks=10, num_channels=128, input_channels=20):
        super().__init__()

        # Initial conv block
        self.conv_input = nn.Conv2d(input_channels, num_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_channels)

        # Residual tower
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, 4096)  # 64*64 possible moves

        # Value head
        self.value_conv = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (batch, 20, 8, 8) board tensor

        Returns:
            policy_logits: (batch, 4096) move logits
            value: (batch, 1) position value in [-1, 1]
        """
        # Initial conv
        out = F.relu(self.bn_input(self.conv_input(x)))

        # Residual blocks
        for block in self.res_blocks:
            out = block(out)

        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        policy = policy.view(policy.size(0), -1)  # Flatten
        policy_logits = self.policy_fc(policy)

        # Value head
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1)  # Flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))  # Output in [-1, 1]

        return policy_logits, value

    def predict(self, board_tensor, legal_move_mask=None):
        """
        Get policy probabilities and value for a single position.

        Args:
            board_tensor: (20, 8, 8) board tensor
            legal_move_mask: (4096,) binary mask of legal moves

        Returns:
            policy_probs: (4096,) probability distribution over moves
            value: scalar value in [-1, 1]
        """
        with torch.no_grad():
            # Add batch dimension
            x = board_tensor.unsqueeze(0).to(next(self.parameters()).device)

            policy_logits, value = self.forward(x)

            # Apply legal move mask
            if legal_move_mask is not None:
                legal_move_mask = legal_move_mask.to(policy_logits.device)
                policy_logits = policy_logits.squeeze(0)
                # Set illegal moves to very negative value
                policy_logits = policy_logits + (legal_move_mask - 1.0) * 1e9
            else:
                policy_logits = policy_logits.squeeze(0)

            policy_probs = F.softmax(policy_logits, dim=0)
            value = value.item()

        return policy_probs, value

    def get_move_probabilities(self, board_tensor, legal_move_mask):
        """Convenience method for getting move probabilities."""
        policy_probs, _ = self.predict(board_tensor, legal_move_mask)
        return policy_probs


def create_model(config):
    """Create model from config dict."""
    return ChessNet(
        num_blocks=config.get('num_blocks', 10),
        num_channels=config.get('num_channels', 128),
        input_channels=20
    )
