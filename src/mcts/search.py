"""
Monte Carlo Tree Search implementation.
"""
import chess
import torch
import numpy as np
from src.mcts.node import MCTSNode
from src.board import BoardEncoder


class MCTS:
    """Monte Carlo Tree Search with neural network guidance."""

    def __init__(self, model, num_simulations=400, c_puct=1.4, device='cuda'):
        """
        Args:
            model: Neural network (ChessNet)
            num_simulations: Number of MCTS simulations per move
            c_puct: Exploration constant (higher = more exploration)
            device: Device to run model on
        """
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device

    def search(self, board: chess.Board, temperature=1.0, add_noise=False):
        """
        Run MCTS search from current position.

        Args:
            board: Current chess.Board
            temperature: Temperature for move selection (0 = greedy, 1 = stochastic)
            add_noise: Whether to add Dirichlet noise to root (for exploration)

        Returns:
            move: Selected chess.Move
            policy_target: Improved policy from MCTS visits
            root_value: Value estimate of current position
        """
        # Create root node
        root = MCTSNode(prior=1.0, parent=None)

        # Evaluate root position
        board_tensor = BoardEncoder.board_to_tensor(board)
        legal_moves = list(board.legal_moves)
        legal_mask = BoardEncoder.get_legal_move_mask(board)

        policy_probs, root_value = self.model.predict(board_tensor, legal_mask)

        # Add Dirichlet noise for exploration (used during self-play training)
        if add_noise:
            noise = np.random.dirichlet([0.3] * len(legal_moves))
            policy_probs_np = policy_probs.cpu().numpy()

            for i, move in enumerate(legal_moves):
                move_idx = BoardEncoder.move_to_index(move)
                policy_probs_np[move_idx] = 0.75 * policy_probs_np[move_idx] + 0.25 * noise[i]

            policy_probs = torch.from_numpy(policy_probs_np)

        # Expand root
        root.expand(policy_probs, legal_moves)

        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(root, board.copy())

        # Get improved policy from visit counts
        policy_target = root.get_policy_target(temperature)

        # Select move
        if temperature == 0:
            # Pick most visited
            move = max(policy_target.items(), key=lambda x: x[1])[0]
        else:
            # Sample from visit distribution
            moves = list(policy_target.keys())
            probs = list(policy_target.values())
            move = np.random.choice(moves, p=probs)

        return move, policy_target, root_value

    def _simulate(self, root: MCTSNode, board: chess.Board):
        """
        Run one MCTS simulation.

        Steps:
        1. Selection: Traverse tree using UCB until leaf
        2. Expansion: Expand leaf node
        3. Evaluation: Use neural network to get value
        4. Backup: Propagate value up the tree
        """
        node = root
        search_path = [node]

        # Selection: traverse tree
        while node.expanded():
            move, node = node.select_child(self.c_puct)
            board.push(move)
            search_path.append(node)

        # Check if game ended
        if board.is_game_over():
            # Terminal node
            result = board.result()
            if result == "1-0":
                value = 1.0 if board.turn == chess.BLACK else -1.0
            elif result == "0-1":
                value = -1.0 if board.turn == chess.BLACK else 1.0
            else:
                value = 0.0  # Draw
        else:
            # Expansion and Evaluation
            board_tensor = BoardEncoder.board_to_tensor(board)
            legal_moves = list(board.legal_moves)
            legal_mask = BoardEncoder.get_legal_move_mask(board)

            policy_probs, value = self.model.predict(board_tensor, legal_mask)

            # Expand node
            node.expand(policy_probs, legal_moves)

            # Value is from current player's perspective
            # Negate because we'll flip in backup
            value = -value

        # Backup: propagate value up tree
        node.backup(value)


def select_move_mcts(model, board, num_simulations=400, temperature=1.0, add_noise=False, device='cuda'):
    """
    Convenience function to select move using MCTS.

    Args:
        model: Neural network
        board: chess.Board
        num_simulations: Number of MCTS simulations
        temperature: Move selection temperature
        add_noise: Add exploration noise
        device: Device for model

    Returns:
        Selected chess.Move
    """
    mcts = MCTS(model, num_simulations=num_simulations, device=device)
    move, _, _ = mcts.search(board, temperature=temperature, add_noise=add_noise)
    return move
