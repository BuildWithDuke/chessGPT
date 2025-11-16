#!/usr/bin/env python3
"""
Quick test script to verify everything works.
Tests model architecture, board encoding, and MCTS without training.
"""
import torch
import chess
from src.network import create_model
from src.board import BoardEncoder
from src.mcts import select_move_mcts


def test_board_encoding():
    """Test board representation."""
    print("Testing board encoding...")
    board = chess.Board()

    # Encode board
    tensor = BoardEncoder.board_to_tensor(board)
    assert tensor.shape == (20, 8, 8), f"Expected (20,8,8), got {tensor.shape}"

    # Test move encoding
    move = chess.Move.from_uci("e2e4")
    idx = BoardEncoder.move_to_index(move)
    assert 0 <= idx < 4096, f"Move index {idx} out of range"

    # Test legal move mask
    mask = BoardEncoder.get_legal_move_mask(board)
    assert mask.shape == (4096,), f"Expected (4096,), got {mask.shape}"
    assert mask.sum() == len(list(board.legal_moves)), "Legal move count mismatch"

    print("✓ Board encoding works!")


def test_model():
    """Test model forward pass."""
    print("\nTesting model architecture...")

    config = {
        'num_blocks': 5,  # Smaller for quick test
        'num_channels': 64
    }

    model = create_model(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 20, 8, 8)

    policy_logits, value = model(dummy_input)

    assert policy_logits.shape == (batch_size, 4096), f"Policy shape mismatch: {policy_logits.shape}"
    assert value.shape == (batch_size, 1), f"Value shape mismatch: {value.shape}"
    assert -1 <= value.min() <= 1 and -1 <= value.max() <= 1, "Value not in [-1,1]"

    print("✓ Model architecture works!")


def test_mcts():
    """Test MCTS move selection."""
    print("\nTesting MCTS...")

    config = {
        'num_blocks': 3,  # Very small for speed
        'num_channels': 32
    }

    model = create_model(config)
    model.eval()

    board = chess.Board()

    # Select move with very few simulations (for speed)
    print("Running MCTS with 10 simulations (this may take a few seconds)...")
    move = select_move_mcts(
        model,
        board,
        num_simulations=10,
        temperature=0.0,
        device='cpu'
    )

    assert move in board.legal_moves, f"MCTS selected illegal move: {move}"

    print(f"✓ MCTS works! Selected move: {move}")


def test_full_game():
    """Test playing a short game."""
    print("\nTesting full game (model vs random)...")

    import random

    config = {
        'num_blocks': 3,
        'num_channels': 32
    }

    model = create_model(config)
    model.eval()

    board = chess.Board()
    moves_played = 0
    max_moves = 10  # Just play a few moves

    while not board.is_game_over() and moves_played < max_moves:
        if moves_played % 2 == 0:
            # Model's turn (with minimal MCTS)
            move = select_move_mcts(model, board, num_simulations=5, device='cpu')
        else:
            # Random move
            move = random.choice(list(board.legal_moves))

        board.push(move)
        moves_played += 1

    print(f"✓ Played {moves_played} moves successfully!")
    print(f"Final position:\n{board}")


def main():
    print("="*60)
    print("CHESS ML QUICK TEST")
    print("="*60)

    try:
        test_board_encoding()
        test_model()
        test_mcts()
        test_full_game()

        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        print("\nYour setup is working correctly!")
        print("\nNext steps:")
        print("1. Download training data (see README.md)")
        print("2. Run: python train.py --mode supervised --pgn data/your_games.pgn")
        print("3. Then: python train.py --mode selfplay --checkpoint models/supervised_best.pt")

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
