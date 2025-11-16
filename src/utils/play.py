"""
Play games and evaluate models.
"""
import chess
import chess.pgn
import torch
from datetime import datetime
from src.mcts import select_move_mcts
from src.board import BoardEncoder


class ChessPlayer:
    """Wrapper for playing with a trained model."""

    def __init__(self, model, device='cuda', num_simulations=400):
        self.model = model.to(device)
        self.device = device
        self.num_simulations = num_simulations
        self.model.eval()

    def select_move(self, board, temperature=0.0):
        """
        Select a move for the current position.

        Args:
            board: chess.Board
            temperature: 0 for best move, higher for exploration

        Returns:
            chess.Move
        """
        return select_move_mcts(
            self.model,
            board,
            num_simulations=self.num_simulations,
            temperature=temperature,
            device=self.device
        )

    def play_game_vs_random(self, as_white=True):
        """
        Play a game against random moves (for testing).

        Args:
            as_white: Whether model plays as white

        Returns:
            result: Game result ("1-0", "0-1", "1/2-1/2")
            pgn: Game in PGN format
        """
        import random

        board = chess.Board()
        game = chess.pgn.Game()
        game.headers["Event"] = "Model vs Random"
        game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        game.headers["White"] = "ChessModel" if as_white else "Random"
        game.headers["Black"] = "Random" if as_white else "ChessModel"

        node = game

        while not board.is_game_over():
            # Determine who plays
            if (board.turn == chess.WHITE and as_white) or \
               (board.turn == chess.BLACK and not as_white):
                # Model's turn
                move = self.select_move(board)
            else:
                # Random move
                move = random.choice(list(board.legal_moves))

            # Make move
            node = node.add_variation(move)
            board.push(move)

            # Safety check
            if board.fullmove_number > 200:
                break

        result = board.result()
        game.headers["Result"] = result

        return result, game


def play_interactive(model, device='cuda', num_simulations=400, model_color='black'):
    """
    Play interactively against the model in the terminal.

    Args:
        model: Trained model
        device: Device to run on
        num_simulations: MCTS simulations per move
        model_color: 'white' or 'black'
    """
    player = ChessPlayer(model, device, num_simulations)
    board = chess.Board()

    model_is_white = (model_color.lower() == 'white')

    print("\n" + "="*60)
    print("Interactive Chess Game")
    print("="*60)
    print(f"You are playing as: {'Black' if model_is_white else 'White'}")
    print(f"Model is playing as: {'White' if model_is_white else 'Black'}")
    print("Enter moves in UCI format (e.g., 'e2e4', 'e7e5')")
    print("Type 'quit' to exit")
    print("="*60 + "\n")

    while not board.is_game_over():
        print(board)
        print(f"\nMove {board.fullmove_number}")
        print(f"Turn: {'White' if board.turn == chess.WHITE else 'Black'}")

        # Determine who plays
        if (board.turn == chess.WHITE and model_is_white) or \
           (board.turn == chess.BLACK and not model_is_white):
            # Model's turn
            print("Model thinking...")
            move = player.select_move(board)
            print(f"Model plays: {move}")
        else:
            # Human's turn
            while True:
                move_str = input("\nYour move: ").strip()

                if move_str.lower() == 'quit':
                    print("Game aborted.")
                    return

                try:
                    move = chess.Move.from_uci(move_str)
                    if move in board.legal_moves:
                        break
                    else:
                        print("Illegal move! Try again.")
                        print(f"Legal moves: {', '.join([m.uci() for m in board.legal_moves])}")
                except ValueError:
                    print("Invalid format! Use UCI notation (e.g., 'e2e4')")

        board.push(move)
        print()

    # Game over
    print(board)
    print("\n" + "="*60)
    print("Game Over!")
    print(f"Result: {board.result()}")
    if board.is_checkmate():
        print("Checkmate!")
    elif board.is_stalemate():
        print("Stalemate!")
    elif board.is_insufficient_material():
        print("Insufficient material!")
    elif board.is_fifty_moves():
        print("Fifty-move rule!")
    elif board.is_repetition():
        print("Threefold repetition!")
    print("="*60)


def evaluate_vs_random(model, num_games=100, device='cuda', num_simulations=400):
    """
    Evaluate model against random play.

    Args:
        model: Trained model
        num_games: Number of games to play
        device: Device to run on
        num_simulations: MCTS simulations per move

    Returns:
        stats: Dictionary with win/loss/draw counts
    """
    from tqdm import tqdm

    player = ChessPlayer(model, device, num_simulations)

    stats = {
        'wins': 0,
        'losses': 0,
        'draws': 0
    }

    print(f"\nEvaluating model vs random play ({num_games} games)...")

    for i in tqdm(range(num_games)):
        as_white = (i % 2 == 0)  # Alternate colors
        result, _ = player.play_game_vs_random(as_white)

        if as_white:
            if result == "1-0":
                stats['wins'] += 1
            elif result == "0-1":
                stats['losses'] += 1
            else:
                stats['draws'] += 1
        else:
            if result == "0-1":
                stats['wins'] += 1
            elif result == "1-0":
                stats['losses'] += 1
            else:
                stats['draws'] += 1

    print(f"\nResults: {stats['wins']} wins, {stats['losses']} losses, {stats['draws']} draws")
    win_rate = stats['wins'] / num_games * 100
    print(f"Win rate: {win_rate:.1f}%")

    return stats


def model_vs_model(model1, model2, num_games=10, device='cuda', num_simulations=400):
    """
    Play two models against each other.

    Args:
        model1: First model
        model2: Second model
        num_games: Number of games
        device: Device to run on
        num_simulations: MCTS simulations per move

    Returns:
        stats: Dictionary with results from model1's perspective
    """
    from tqdm import tqdm

    player1 = ChessPlayer(model1, device, num_simulations)
    player2 = ChessPlayer(model2, device, num_simulations)

    stats = {'wins': 0, 'losses': 0, 'draws': 0}

    print(f"\nModel 1 vs Model 2 ({num_games} games)...")

    for i in tqdm(range(num_games)):
        board = chess.Board()
        model1_is_white = (i % 2 == 0)

        while not board.is_game_over() and board.fullmove_number < 200:
            if (board.turn == chess.WHITE and model1_is_white) or \
               (board.turn == chess.BLACK and not model1_is_white):
                move = player1.select_move(board)
            else:
                move = player2.select_move(board)

            board.push(move)

        result = board.result()

        if model1_is_white:
            if result == "1-0":
                stats['wins'] += 1
            elif result == "0-1":
                stats['losses'] += 1
            else:
                stats['draws'] += 1
        else:
            if result == "0-1":
                stats['wins'] += 1
            elif result == "1-0":
                stats['losses'] += 1
            else:
                stats['draws'] += 1

    print(f"\nModel 1 results: {stats['wins']} wins, {stats['losses']} losses, {stats['draws']} draws")

    return stats
