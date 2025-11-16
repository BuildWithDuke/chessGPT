"""
Dataset for supervised learning from PGN files.
"""
import chess
import chess.pgn
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

from src.board import BoardEncoder


class ChessDataset(Dataset):
    """Dataset of (board, move, result) tuples from chess games."""

    def __init__(self, positions, moves, results):
        """
        Args:
            positions: List of board tensors (20, 8, 8)
            moves: List of move indices
            results: List of game results (1.0, 0.0, or -1.0 from white's perspective)
        """
        self.positions = positions
        self.moves = moves
        self.results = results

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return {
            'position': self.positions[idx],
            'move': self.moves[idx],
            'result': self.results[idx]
        }

    @staticmethod
    def from_pgn(pgn_path, max_games=None, min_elo=2000):
        """
        Create dataset from PGN file.

        Args:
            pgn_path: Path to PGN file
            max_games: Maximum number of games to process
            min_elo: Minimum Elo rating to include games

        Returns:
            ChessDataset instance
        """
        positions = []
        moves = []
        results = []

        pgn_file = open(pgn_path)
        game_count = 0

        with tqdm(desc="Processing games") as pbar:
            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                if max_games and game_count >= max_games:
                    break

                # Filter by Elo rating
                try:
                    white_elo = int(game.headers.get("WhiteElo", 0))
                    black_elo = int(game.headers.get("BlackElo", 0))
                    if white_elo < min_elo or black_elo < min_elo:
                        continue
                except (ValueError, TypeError):
                    continue

                # Get game result
                result_str = game.headers.get("Result", "*")
                if result_str == "1-0":
                    game_result = 1.0
                elif result_str == "0-1":
                    game_result = -1.0
                elif result_str == "1/2-1/2":
                    game_result = 0.0
                else:
                    continue  # Skip games without result

                # Extract positions and moves
                board = game.board()
                for move in game.mainline_moves():
                    # Store position before move
                    board_tensor = BoardEncoder.board_to_tensor(board)
                    move_idx = BoardEncoder.move_to_index(move)

                    # Result from current player's perspective
                    if board.turn == chess.WHITE:
                        result = game_result
                    else:
                        result = -game_result

                    positions.append(board_tensor)
                    moves.append(move_idx)
                    results.append(result)

                    # Make the move
                    board.push(move)

                game_count += 1
                pbar.update(1)

        pgn_file.close()

        print(f"Processed {game_count} games, {len(positions)} positions")

        return ChessDataset(positions, moves, results)

    def save(self, path):
        """Save dataset to disk."""
        data = {
            'positions': self.positions,
            'moves': self.moves,
            'results': self.results
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Dataset saved to {path}")

    @staticmethod
    def load(path):
        """Load dataset from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        print(f"Dataset loaded from {path}")
        return ChessDataset(
            data['positions'],
            data['moves'],
            data['results']
        )


def create_dataloader(dataset, batch_size, shuffle=True, num_workers=4):
    """Create DataLoader for training."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


def download_sample_games():
    """
    Download sample games from Lichess for testing.
    For the hackathon, you'll want to download larger databases.
    """
    print("To download training data:")
    print("1. Visit https://database.lichess.org/")
    print("2. Download a PGN file (e.g., 'lichess_db_standard_rated_2024-01.pgn.zst')")
    print("3. Extract with: unzstd filename.pgn.zst")
    print("4. Place in data/ directory")
    print("\nFor quick testing, you can use smaller databases from:")
    print("https://www.pgnmentor.com/files.html")
