"""
MCTS Node implementation.
"""
import math
import numpy as np


class MCTSNode:
    """Node in the Monte Carlo Tree Search."""

    def __init__(self, prior, parent=None):
        """
        Args:
            prior: Prior probability from neural network policy
            parent: Parent node (None for root)
        """
        self.prior = prior
        self.parent = parent
        self.children = {}  # move -> MCTSNode

        self.visit_count = 0
        self.value_sum = 0.0

    def expanded(self):
        """Check if node has been expanded."""
        return len(self.children) > 0

    def value(self):
        """Average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def select_child(self, c_puct=1.4):
        """
        Select child with highest UCB score.

        UCB formula: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        where:
        - Q(s,a) = average value of action a from state s
        - P(s,a) = prior probability of action a
        - N(s) = visit count of parent
        - N(s,a) = visit count of child
        """
        best_score = -float('inf')
        best_move = None
        best_child = None

        # Exploration term denominator
        parent_visit_sqrt = math.sqrt(self.visit_count)

        for move, child in self.children.items():
            # Q value (from child's perspective, so negate)
            q_value = -child.value()

            # U value (exploration bonus)
            u_value = c_puct * child.prior * parent_visit_sqrt / (1 + child.visit_count)

            # UCB score
            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        return best_move, best_child

    def expand(self, policy_probs, legal_moves):
        """
        Expand node with children for all legal moves.

        Args:
            policy_probs: (4096,) tensor of move probabilities
            legal_moves: List of legal chess.Move objects
        """
        from src.board import BoardEncoder

        # Normalize policy over legal moves
        legal_probs = {}
        total_prob = 0.0

        for move in legal_moves:
            move_idx = BoardEncoder.move_to_index(move)
            prob = policy_probs[move_idx].item()
            legal_probs[move] = prob
            total_prob += prob

        # Normalize (handle case where all legal moves have ~0 probability)
        if total_prob > 0:
            for move in legal_probs:
                legal_probs[move] /= total_prob
        else:
            # Uniform distribution if network gives no signal
            uniform_prob = 1.0 / len(legal_moves)
            for move in legal_moves:
                legal_probs[move] = uniform_prob

        # Create child nodes
        for move, prob in legal_probs.items():
            self.children[move] = MCTSNode(prior=prob, parent=self)

    def backup(self, value):
        """
        Backup value up the tree.
        Value is from perspective of player who just moved.
        """
        node = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            # Flip value for parent (alternating players)
            value = -value
            node = node.parent

    def get_visit_counts(self):
        """Get visit counts for all children."""
        visits = {}
        for move, child in self.children.items():
            visits[move] = child.visit_count
        return visits

    def get_policy_target(self, temperature=1.0):
        """
        Get improved policy from visit counts.

        Args:
            temperature: Controls exploration (higher = more uniform)
                        temperature=0 -> pick most visited
                        temperature=1 -> proportional to visits

        Returns:
            Dictionary of move -> probability
        """
        visits = self.get_visit_counts()

        if temperature == 0:
            # Deterministic: pick most visited
            max_visits = max(visits.values())
            best_moves = [m for m, v in visits.items() if v == max_visits]
            policy = {move: (1.0 / len(best_moves) if move in best_moves else 0.0)
                     for move in visits.keys()}
        else:
            # Stochastic: visits^(1/T)
            counts = np.array([count for count in visits.values()])
            counts = counts ** (1.0 / temperature)
            counts = counts / counts.sum()

            policy = {}
            for i, (move, _) in enumerate(visits.items()):
                policy[move] = counts[i]

        return policy
