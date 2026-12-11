"""Text visualization of a reconstructed chessboard."""

from src.reconstruction import board_to_fen


def render_board(board):
    """Render a labeled board with rank 8 at the top and file a on the left."""
    board_to_fen(board)  # Validate shape and symbols before displaying.
    lines = [f"{8 - index}  {' '.join(row)}" for index, row in enumerate(board)]
    return "\n".join(lines + ["   a b c d e f g h"])
