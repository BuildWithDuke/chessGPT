"""
Supervised training on master games.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
from pathlib import Path

from src.network import create_model
from src.training.dataset import ChessDataset, create_dataloader


class SupervisedTrainer:
    """Trainer for supervised learning phase."""

    def __init__(self, model, config, device='cuda'):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Loss functions
        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['supervised']['learning_rate'],
            weight_decay=config['supervised'].get('weight_decay', 0.0001)
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=5,
            gamma=0.5
        )

        # Tensorboard
        self.writer = SummaryWriter('runs/supervised')

    def train_epoch(self, dataloader, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_policy_acc = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            positions = batch['position'].to(self.device)
            target_moves = batch['move'].to(self.device)
            target_values = batch['result'].float().unsqueeze(1).to(self.device)

            # Forward pass
            policy_logits, predicted_values = self.model(positions)

            # Compute losses
            policy_loss = self.policy_criterion(policy_logits, target_moves)
            value_loss = self.value_criterion(predicted_values, target_values)

            # Combined loss (you can adjust weights)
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

            # Policy accuracy
            _, predicted_moves = torch.max(policy_logits, 1)
            accuracy = (predicted_moves == target_moves).float().mean().item()
            total_policy_acc += accuracy

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'policy_acc': f'{accuracy:.3f}',
                'value_loss': f'{value_loss.item():.4f}'
            })

            # Log to tensorboard
            global_step = epoch * len(dataloader) + batch_idx
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Loss/train', loss.item(), global_step)
                self.writer.add_scalar('Loss/policy', policy_loss.item(), global_step)
                self.writer.add_scalar('Loss/value', value_loss.item(), global_step)
                self.writer.add_scalar('Accuracy/policy', accuracy, global_step)

        # Epoch statistics
        num_batches = len(dataloader)
        avg_loss = total_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        avg_value_loss = total_value_loss / num_batches
        avg_policy_acc = total_policy_acc / num_batches

        print(f"\nEpoch {epoch} Summary:")
        print(f"  Avg Loss: {avg_loss:.4f}")
        print(f"  Policy Loss: {avg_policy_loss:.4f}, Accuracy: {avg_policy_acc:.3f}")
        print(f"  Value Loss: {avg_value_loss:.4f}")

        return avg_loss

    def validate(self, dataloader, epoch):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        total_policy_acc = 0.0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validating"):
                positions = batch['position'].to(self.device)
                target_moves = batch['move'].to(self.device)
                target_values = batch['result'].float().unsqueeze(1).to(self.device)

                policy_logits, predicted_values = self.model(positions)

                policy_loss = self.policy_criterion(policy_logits, target_moves)
                value_loss = self.value_criterion(predicted_values, target_values)
                loss = policy_loss + value_loss

                total_loss += loss.item()

                _, predicted_moves = torch.max(policy_logits, 1)
                accuracy = (predicted_moves == target_moves).float().mean().item()
                total_policy_acc += accuracy

        avg_loss = total_loss / len(dataloader)
        avg_acc = total_policy_acc / len(dataloader)

        print(f"Validation - Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.3f}")

        self.writer.add_scalar('Loss/val', avg_loss, epoch)
        self.writer.add_scalar('Accuracy/val', avg_acc, epoch)

        return avg_loss, avg_acc

    def train(self, train_dataset, val_dataset=None):
        """Full training loop."""
        batch_size = self.config['supervised']['batch_size']
        num_epochs = self.config['supervised']['num_epochs']

        train_loader = create_dataloader(train_dataset, batch_size, shuffle=True)

        if val_dataset:
            val_loader = create_dataloader(val_dataset, batch_size, shuffle=False)

        best_val_loss = float('inf')

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(train_loader, epoch)

            # Validate
            if val_dataset:
                val_loss, val_acc = self.validate(val_loader, epoch)

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint('models/supervised_best.pt', epoch)
                    print(f"Saved best model (val_loss: {val_loss:.4f})")

            # Save periodic checkpoint
            if epoch % 5 == 0:
                self.save_checkpoint(f'models/supervised_epoch_{epoch}.pt', epoch)

            # Update learning rate
            self.scheduler.step()

        # Save final model
        self.save_checkpoint('models/supervised_final.pt', num_epochs)
        print("Training complete!")

    def save_checkpoint(self, path, epoch):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }, path)

    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint['epoch']


def train_supervised(config_path='configs/config.yaml', pgn_path=None, dataset_path=None):
    """
    Main function to run supervised training.

    Args:
        config_path: Path to config file
        pgn_path: Path to PGN file (if creating new dataset)
        dataset_path: Path to saved dataset (if loading existing)
    """
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create or load dataset
    if dataset_path and Path(dataset_path).exists():
        print(f"Loading dataset from {dataset_path}")
        dataset = ChessDataset.load(dataset_path)
    elif pgn_path:
        print(f"Creating dataset from {pgn_path}")
        dataset = ChessDataset.from_pgn(pgn_path, max_games=50000, min_elo=2000)
        dataset.save('data/train_dataset.pkl')
    else:
        raise ValueError("Must provide either pgn_path or dataset_path")

    # Split into train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Create model
    model = create_model(config['model'])
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    trainer = SupervisedTrainer(model, config, device)
    trainer.train(train_dataset, val_dataset)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        train_supervised(pgn_path=sys.argv[1])
    else:
        print("Usage: python -m src.training.supervised <path_to_pgn_file>")
