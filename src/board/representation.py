"""
Board representation for neural network input.
Converts chess.Board to tensor format.
"""
import chess
import numpy as np
import torch


class BoardEncoder:
    """Converts chess board to neural network input tensor."""

    # Piece encoding: 6 piece types × 2 colors = 12 planes
    PIECE_TO_PLANE = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }

    @staticmethod
    def board_to_tensor(board: chess.Board) -> torch.Tensor:
        """
        Convert board to (20, 8, 8) tensor:
        - Planes 0-5: White pieces (P,N,B,R,Q,K)
        - Planes 6-11: Black pieces
        - Plane 12: Repetition count (1 or 2)
        - Plane 13: Turn (1 if white, 0 if black)
        - Plane 14: White kingside castling
        - Plane 15: White queenside castling
        - Plane 16: Black kingside castling
        - Plane 17: Black queenside castling
        - Plane 18: En passant square
        - Plane 19: Move count / 100 (for 50-move rule)
        """
        tensor = np.zeros((20, 8, 8), dtype=np.float32)

        # Encode pieces
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                rank, file = divmod(square, 8)
                plane_idx = BoardEncoder.PIECE_TO_PLANE[piece.piece_type]
                if piece.color == chess.BLACK:
                    plane_idx += 6
                tensor[plane_idx, rank, file] = 1.0

        # Repetition count
        if board.is_repetition(2):
            tensor[12, :, :] = 1.0

        # Turn
        tensor[13, :, :] = 1.0 if board.turn == chess.WHITE else 0.0

        # Castling rights
        tensor[14, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        tensor[15, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        tensor[16, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        tensor[17, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

        # En passant
        if board.ep_square is not None:
            rank, file = divmod(board.ep_square, 8)
            tensor[18, rank, file] = 1.0

        # Move count (normalized)
        tensor[19, :, :] = min(board.halfmove_clock / 100.0, 1.0)

        return torch.from_numpy(tensor)

    @staticmethod
    def move_to_index(move: chess.Move) -> int:
        """
        Convert move to policy index.
        We use a simplified policy: from_square (64) × to_square (64) = 4096 moves
        For promotions, we use the base move index (underpromotions rare in practice)
        """
        from_square = move.from_square
        to_square = move.to_square
        return from_square * 64 + to_square

    @staticmethod
    def index_to_move(index: int, board: chess.Board) -> chess.Move:
        """
        Convert policy index back to move.
        Returns the legal move if it exists, otherwise None.
        """
        from_square = index // 64
        to_square = index % 64

        # Try normal move
        move = chess.Move(from_square, to_square)
        if move in board.legal_moves:
            return move

        # Try promotions (queen promotion most common)
        for promotion in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
            move = chess.Move(from_square, to_square, promotion=promotion)
            if move in board.legal_moves:
                return move

        return None

    @staticmethod
    def get_legal_move_mask(board: chess.Board) -> torch.Tensor:
        """Returns binary mask of legal moves (4096,)"""
        mask = torch.zeros(4096, dtype=torch.float32)
        for move in board.legal_moves:
            idx = BoardEncoder.move_to_index(move)
            mask[idx] = 1.0
        return mask
