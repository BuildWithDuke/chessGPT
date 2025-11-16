"""
Self-play training with MCTS.
"""
import chess
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import yaml
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from src.network import create_model
from src.mcts import MCTS
from src.board import BoardEncoder


class SelfPlayGame:
    """Generate self-play game data."""

    def __init__(self, model, num_simulations=400, device='cuda'):
        self.model = model
        self.mcts = MCTS(model, num_simulations=num_simulations, device=device)
        self.device = device

    def play_game(self, temperature_threshold=15):
        """
        Play one self-play game.

        Args:
            temperature_threshold: Move number after which temperature becomes 0

        Returns:
            List of (board_tensor, policy_target, result) tuples
        """
        board = chess.Board()
        game_data = []

        move_count = 0

        while not board.is_game_over():
            # Temperature schedule: explore early, exploit late
            if move_count < temperature_threshold:
                temperature = 1.0
                add_noise = True
            else:
                temperature = 0.0
                add_noise = False

            # Run MCTS
            move, policy_target, _ = self.mcts.search(
                board,
                temperature=temperature,
                add_noise=add_noise
            )

            # Store training data (board, improved policy, result=unknown for now)
            board_tensor = BoardEncoder.board_to_tensor(board)

            # Convert policy_target (move -> prob) to tensor
            policy_tensor = torch.zeros(4096)
            for m, prob in policy_target.items():
                idx = BoardEncoder.move_to_index(m)
                policy_tensor[idx] = prob

            game_data.append({
                'board': board_tensor,
                'policy': policy_tensor,
                'player': board.turn  # Who's playing (for result assignment)
            })

            # Make move
            board.push(move)
            move_count += 1

            # Safety: abort very long games
            if move_count > 500:
                break

        # Get game result
        result = board.result()
        if result == "1-0":
            game_result = 1.0
        elif result == "0-1":
            game_result = -1.0
        else:
            game_result = 0.0

        # Assign results to each position (from that player's perspective)
        for data in game_data:
            if data['player'] == chess.WHITE:
                data['result'] = game_result
            else:
                data['result'] = -game_result

            # Remove player field (don't need it anymore)
            del data['player']

        return game_data, result


class ReplayBuffer:
    """Experience replay buffer for self-play data."""

    def __init__(self, max_size=500000):
        self.buffer = []
        self.max_size = max_size

    def add_game(self, game_data):
        """Add game data to buffer."""
        self.buffer.extend(game_data)

        # Keep only most recent data
        if len(self.buffer) > self.max_size:
            self.buffer = self.buffer[-self.max_size:]

    def sample(self, batch_size):
        """Sample random batch."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        return batch

    def __len__(self):
        return len(self.buffer)


class SelfPlayTrainer:
    """Trainer for self-play reinforcement learning."""

    def __init__(self, model, config, device='cuda'):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Replay buffer
        self.replay_buffer = ReplayBuffer(max_size=500000)

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['rl']['learning_rate'],
            weight_decay=config['supervised'].get('weight_decay', 0.0001)
        )

        # Loss functions
        self.policy_criterion = nn.KLDivLoss(reduction='batchmean')
        self.value_criterion = nn.MSELoss()

        # Tensorboard
        self.writer = SummaryWriter('runs/selfplay')

        self.iteration = 0

    def generate_games(self, num_games):
        """Generate self-play games."""
        print(f"\nGenerating {num_games} self-play games...")

        self.model.eval()  # Eval mode for game generation

        game_generator = SelfPlayGame(
            self.model,
            num_simulations=self.config['selfplay']['mcts_simulations'],
            device=self.device
        )

        results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}

        for _ in tqdm(range(num_games), desc="Self-play games"):
            game_data, result = game_generator.play_game(
                temperature_threshold=self.config['selfplay']['temp_threshold']
            )

            self.replay_buffer.add_game(game_data)
            results[result] += 1

        print(f"Game results: White wins: {results['1-0']}, "
              f"Black wins: {results['0-1']}, Draws: {results['1/2-1/2']}")
        print(f"Replay buffer size: {len(self.replay_buffer)}")

    def train_on_buffer(self, num_epochs=1):
        """Train on replay buffer."""
        if len(self.replay_buffer) < self.config['rl']['batch_size']:
            print("Not enough data in replay buffer")
            return

        self.model.train()
        batch_size = self.config['rl']['batch_size']

        for epoch in range(num_epochs):
            # Sample batches
            num_batches = len(self.replay_buffer) // batch_size

            total_loss = 0.0
            total_policy_loss = 0.0
            total_value_loss = 0.0

            pbar = tqdm(range(num_batches), desc=f"Training epoch {epoch+1}/{num_epochs}")

            for batch_idx in pbar:
                # Sample batch
                batch = self.replay_buffer.sample(batch_size)

                # Prepare tensors
                boards = torch.stack([d['board'] for d in batch]).to(self.device)
                target_policies = torch.stack([d['policy'] for d in batch]).to(self.device)
                target_values = torch.tensor([d['result'] for d in batch],
                                            dtype=torch.float32).unsqueeze(1).to(self.device)

                # Forward pass
                policy_logits, predicted_values = self.model(boards)

                # Policy loss (KL divergence)
                log_policy = torch.log_softmax(policy_logits, dim=1)
                policy_loss = self.policy_criterion(log_policy, target_policies)

                # Value loss (MSE)
                value_loss = self.value_criterion(predicted_values, target_values)

                # Combined loss
                loss = policy_loss + value_loss

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                # Statistics
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'p_loss': f'{policy_loss.item():.4f}',
                    'v_loss': f'{value_loss.item():.4f}'
                })

                # Log to tensorboard
                global_step = self.iteration * num_batches + batch_idx
                if batch_idx % 10 == 0:
                    self.writer.add_scalar('RL/loss', loss.item(), global_step)
                    self.writer.add_scalar('RL/policy_loss', policy_loss.item(), global_step)
                    self.writer.add_scalar('RL/value_loss', value_loss.item(), global_step)

            # Epoch summary
            avg_loss = total_loss / num_batches
            avg_policy_loss = total_policy_loss / num_batches
            avg_value_loss = total_value_loss / num_batches

            print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}, "
                  f"Policy: {avg_policy_loss:.4f}, Value: {avg_value_loss:.4f}")

        self.iteration += 1

    def train(self, num_iterations):
        """
        Full self-play training loop.

        Each iteration:
        1. Generate self-play games
        2. Train on replay buffer
        3. Save checkpoint
        """
        games_per_iteration = self.config['selfplay']['num_games']

        for iteration in range(num_iterations):
            print(f"\n{'='*60}")
            print(f"Self-play iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*60}")

            # Generate games
            self.generate_games(games_per_iteration)

            # Train on buffer
            self.train_on_buffer(num_epochs=1)

            # Save checkpoint
            self.save_checkpoint(f'models/selfplay_iter_{iteration+1}.pt', iteration+1)

        print("\nSelf-play training complete!")

    def save_checkpoint(self, path, iteration):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'iteration': iteration,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'buffer_size': len(self.replay_buffer)
        }, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iteration = checkpoint['iteration']
        print(f"Loaded checkpoint from {path} (iteration {self.iteration})")


def train_selfplay(config_path='configs/config.yaml', checkpoint_path=None):
    """
    Main function to run self-play training.

    Args:
        config_path: Path to config file
        checkpoint_path: Path to model checkpoint to start from
    """
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = create_model(config['model'])

    # Load checkpoint if provided
    if checkpoint_path:
        print(f"Loading model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

    # Train
    trainer = SelfPlayTrainer(model, config, device)
    trainer.train(num_iterations=config['rl']['num_iterations'])


if __name__ == '__main__':
    import sys
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else 'models/supervised_best.pt'
    train_selfplay(checkpoint_path=checkpoint)
